use super::mesh::*;
use super::sprites::*;
use super::*;
use crate::effects::{EffectFadeMode, EffectInstance, EffectKind};
use crate::graph::{SceneMaterial, SceneNode};
use crate::visibility::{DrawPacket, RoomEnvMap, VisibilityCamera, collect_visible};
use openkor_formats::b3d::{B3dFaceVertex, B3dMeshFaces, B3dPolyFace, B3dVertexAttr, B3dVertexKey};
use openkor_formats::scene_res::{MaterialSpec, parse_material_spec};
use openkor_vfs::HostFs;
use std::path::PathBuf;

#[test]
fn mesh_cull_modes_strip_winding_intensity_gate_glare_sky_and_backdrop_parity() {
    let mut g = SceneGraph::new();
    let clu = g.add_empty_cluster("synth");
    g.clusters[clu.0 as usize].materials.push(SceneMaterial {
        name: "m_tex".into(),
        spec: parse_material_spec("tex 1", false),
    });
    let sph = BoundingSphere::new(Vec3::new(0.0, 20.0, 0.0), 10.0);

    let room = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "r0".into(),
        raw_kind: 19,
        parent: None,
        flags: 0,
        sphere: sph,
        slots: vec![Vec::new()],
        kind: SceneNodeKind::Room {
            ways: Vec::new(),
            env_params: None,
            env_mat_table: Vec::new(),
        },
    });
    let vg = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "vg0".into(),
        raw_kind: 7,
        parent: None,
        flags: 0,
        sphere: sph,
        slots: vec![Vec::new()],
        kind: SceneNodeKind::VertexGroup1 {
            hit_ref: String::new(),
            hit_node: None,
            vertex_kind: 2,
            extra_uv_count: 0,
            vertices: vec![
                B3dVertexKey {
                    pos: [-2.0, 20.0, 0.0],
                    uv: [0.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
                },
                B3dVertexKey {
                    pos: [2.0, 20.0, 0.0],
                    uv: [1.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
                },
                B3dVertexKey {
                    pos: [-2.0, 20.0, 4.0],
                    uv: [0.0, 1.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
                },
                B3dVertexKey {
                    pos: [2.0, 20.0, 4.0],
                    uv: [1.0, 1.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
                },
            ],
        },
    });

    // Strip (`flags = 128 | 4 | 1`) -> Ccw cull (NEVER None!) and odd triangle swapped `(0,1,2, 1,3,2)`!
    let fvs: Vec<B3dFaceVertex> = (0..4)
        .map(|i| B3dFaceVertex {
            index: i,
            uvs: Vec::new(),
            normal: Some([0.0, -1.0, 0.0]),
            intensity: None,
        })
        .collect();
    let mesh = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "m_strip".into(),
        raw_kind: 8,
        parent: None,
        flags: 0,
        sphere: sph,
        slots: vec![Vec::new()],
        kind: SceneNodeKind::Mesh {
            mesh_kind: 1,
            mat_idx: 0,
            faces: B3dMeshFaces::Polygons(vec![B3dPolyFace {
                flags: 1 | 4 | 16 | 128, // smooth normal from `vk.attr` (`flags & 32 == 0`), Ccw cull, strip!
                tex_sets: 1,
                intensity: 1.0,
                mat_idx: 32767, // retail detail threshold — MUST use `aux_idx`!
                aux_idx: 0,
                vertices: fvs,
            }]),
        },
    });
    // Add a `FlatFaceChain` (`mat_idx = 32767, aux_idx = 0`, `[vertex][layer]` UVs) to verify #1 & #2!
    let ffc = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "ffc0".into(),
        raw_kind: 28,
        parent: None,
        flags: 0,
        sphere: sph,
        slots: Vec::new(),
        kind: SceneNodeKind::FlatFaceChain {
            pos: Vec3::new(0.0, 18.0, 0.0),
            faces: vec![openkor_formats::b3d::B3dFlatFace {
                flags: 2 | 256,
                tex_sets: 1,
                mat_idx: 32767,
                aux_idx: 0,
                xy: vec![[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]],
                uvs: vec![
                    vec![[0.0, 1.0]],
                    vec![[1.0, 1.0]],
                    vec![[1.0, 0.0]],
                    vec![[0.0, 0.0]],
                ],
            }],
        },
    });
    g.attach_child(vg, 0, mesh);
    g.attach_child(room, 0, vg);
    g.attach_child(room, 0, ffc);

    let cam = VisibilityCamera::default();
    let mut vf = collect_visible(&g, room, &cam);

    // 1. `intensity_enabled = true`: hardware lit, smooth normal from `vk.attr`, `cull_mode == Ccw`.
    let mut pool = EffectPool::new();
    let eh = pool.spawn(EffectInstance {
        kind: EffectKind::Smoke,
        fade_mode: EffectFadeMode::Tinted,
        pos: Vec3::new(0.0, 15.0, 0.0),
        sphere_pos: Vec3::new(0.0, 15.0, 0.0),
        duration: 2.0,
        elapsed: 1.0,
        ..EffectInstance::default()
    });
    let eh_opaque = pool.spawn(EffectInstance {
        kind: EffectKind::Smoke,
        fade_mode: EffectFadeMode::Opaque,
        pos: Vec3::new(0.0, 16.0, 0.0),
        sphere_pos: Vec3::new(0.0, 16.0, 0.0),
        duration: 2.0,
        elapsed: 1.0,
        ..EffectInstance::default()
    });
    let ebind = [
        EffectDrawBinding {
            handle: eh,
            cluster: clu,
            material_idx: 0,
            camera_perpendicular: true,
            mirror_parity: true, // verifies mirror_parity vertex reversal + `Cw` cull!
            view_idx: 0,
            fog_idx: 0,
            tint_palette_idx: Some(1),
            dust_glow: Some(DustGlowParams {
                kind: 1,
                spin_rate: 1.0,
                spin_phase: 0.0,
                radius: 3.0,
                uv_radius_u: 1.0,
                uv_radius_v: 1.0,
            }),
        },
        EffectDrawBinding {
            handle: eh_opaque,
            cluster: clu,
            material_idx: 0,
            camera_perpendicular: false,
            mirror_parity: false,
            view_idx: 0,
            fog_idx: 0,
            tint_palette_idx: None,
            dust_glow: None,
        },
    ];
    let glare = [GlareEmitterDesc {
        kind: 1,
        cluster: clu,
        material_idx: 0,
        view_idx: 0,
        fog_idx: 0,
        mirror_parity: false,
        eval_pos: Vec3::new(0.0, 25.0, 0.0),
        anchor_pos: Vec3::new(0.0, 25.0, 0.0),
        sphere: BoundingSphere::new(Vec3::new(0.0, 25.0, 0.0), 5.0),
        spin_phase: 0.0,
        spin_rate: 1.0,
        dist_sq_far: 10_000.0,
        dist_sq_near: 100.0,
        size_far: 4.0,
        size_near: 1.0,
        offset_near: 0.1,
        offset_far: 0.5,
    }];

    let compiled_lit = compile_scene_draws(
        &g,
        &vf,
        Some(&pool),
        &ebind,
        &glare,
        &DrawCompileOptions::default(),
        |_| Palette256::default_retail(),
        |_, _| TextureSlotMeta::default(),
        |_, _| Some((16, 16)),
    );
    let resolve_batch = |b: &SceneDrawBatch| -> (Vec<SceneVertex3D>, Vec<u32>) {
        match &b.geometry {
            SceneBatchGeometry::Dynamic { vertices, indices } => {
                (vertices.clone(), indices.clone())
            }
            SceneBatchGeometry::Static(key) => {
                let mut v = Vec::new();
                let mut i = Vec::new();
                assert!(
                    compile_static_mesh_into(
                        &g,
                        *key,
                        &Palette256::default_retail(),
                        &mut v,
                        &mut i
                    ),
                    "static key must compile"
                );
                (v, i)
            }
        }
    };
    assert_eq!(compiled_lit.batches.len(), 5); // mesh + flat-face + tinted particle + opaque particle + glare
    let mb = compiled_lit
        .batches
        .iter()
        .find(|b| b.node == Some(mesh))
        .expect("mesh batch");
    assert!(matches!(mb.geometry, SceneBatchGeometry::Static(_)));
    let (mb_verts, mb_indices) = resolve_batch(mb);
    assert_eq!(mb.cull_mode, SceneCullMode::Ccw);
    assert_eq!(mb_indices, vec![0, 1, 2, 1, 3, 2]);
    assert!(mb.material.lighting_enable);
    assert_eq!(mb_verts[0].normal, [0.0, -1.0, 0.0]); // smooth normal from `vk.attr`!
    assert_eq!(mb_verts[0].color, 0xFFFF_FFFF);

    // `FlatFaceChain` `[vertex][layer]` UVs preserved across all 4 vertices!
    let ffb = compiled_lit
        .batches
        .iter()
        .find(|b| b.node == Some(ffc))
        .expect("flat-face batch");
    let (ffb_verts, _) = ffb.dynamic_geometry().expect("flat-face dynamic");
    assert_eq!(ffb.cull_mode, SceneCullMode::Cw);
    assert_eq!(ffb_verts[1].uv0, [1.0, 1.0]);
    assert_eq!(ffb_verts[2].uv0, [1.0, 0.0]);

    // Mirrored tinted `Fx_GlowDraw` (`kind = 1, radius = 3.0`):
    // - keeps `SceneCullMode::Cw` (no double-flip!)
    // - `opacity ~= 1.0 - 0.86 = 0.14` (`alpha_blend_enable == true`)
    // - `GW_HALF_HEIGHT = -2.0` -> `z` spans `[-6.0, +6.0]` around `y = 15.0`!
    let tinted_b = &compiled_lit.batches[2];
    let (tinted_verts, _) = tinted_b
        .dynamic_geometry()
        .expect("tinted particle dynamic");
    assert_eq!(tinted_b.cull_mode, SceneCullMode::Cw);
    assert!(tinted_b.material.alpha_blend_enable);
    assert!((tinted_b.material.diffuse[3] - (1.0 - EFF_FADE_TINTED_ALPHA)).abs() < 1e-4);
    assert!((tinted_verts[0].pos[2] - 6.0).abs() < 1e-4); // reversed index `3`: `+2 * r = +6`
    assert!((tinted_verts[3].pos[2] - (-6.0)).abs() < 1e-4); // reversed index `0`: `-2 * r = -6`

    // `EffectFadeMode::Opaque` leaves opaque `.res` material (`tex 1`) unblended!
    let opaque_b = &compiled_lit.batches[3];
    assert!(!opaque_b.material.alpha_blend_enable);

    // Mirror parity on the mesh flips `Ccw` back to `Cw` (`(true ^ true) == false -> Cw`)!
    for p in &mut vf.packets {
        p.mirror_parity = true;
    }
    let compiled_mir = compile_scene_draws(
        &g,
        &vf,
        None,
        &[],
        &[],
        &DrawCompileOptions {
            intensity_enabled: false, // gates fixed-light baking ON!
            ..DrawCompileOptions::default()
        },
        |_| Palette256::default_retail(),
        |_, _| TextureSlotMeta::default(),
        |_, _| None,
    );
    let mb_mir = compiled_mir
        .batches
        .iter()
        .find(|b| b.node == Some(mesh))
        .expect("mirrored mesh batch");
    assert_eq!(mb_mir.cull_mode, SceneCullMode::Cw);
    assert!(!mb_mir.material.lighting_enable);
    let (mb_mir_verts, _) = resolve_batch(mb_mir);
    assert_ne!(mb_mir_verts[0].color, 0xFFFF_FFFF);

    // Sky placement & Backdrop strips + top/bottom solid fill bands.
    let sky = compute_sky_placement(Vec3::new(10.0, 20.0, 100.0), 0, Some(2), 50.0, 0.5);
    assert_eq!(sky.active_switch_slot, 3);
    assert!(!sky.fog_enabled);
    assert_eq!(sky.far_z, 30_000.0);
    assert!((sky.world_translation.z - 75.0).abs() < 1e-5);

    let strips = compute_backdrop_strips(640, 480, 256, 64, 1.2, 0.9, 0.3, 0.0, 0.0, 0.0, 0, 5);
    assert!(!strips.is_empty());
    assert!(strips[0].top_band.is_some());
    assert!(strips[0].bottom_band.is_some());
}

#[test]
fn retail_rooms_ap_aa_and_trucks_compile_draw_batches_cleanly() {
    let game_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
    if !game_dir.is_dir() {
        return;
    }
    let vfs = HostFs::with_root(&game_dir);
    let mut g = SceneGraph::new();
    g.load_cluster_from_vfs(
        &vfs,
        "common",
        "COMMON/common.b3d",
        Some("COMMON/COMMON.RES"),
        None,
    )
    .expect("common");
    let trucks = g
        .load_cluster_from_vfs(
            &vfs,
            "trucks",
            "COMMON/trucks.b3d",
            Some("COMMON/TRUCKS.RES"),
            Some("COMMON/CABINES.OVL"),
        )
        .expect("trucks");
    let ap = g
        .load_cluster_from_vfs(&vfs, "ap", "ENV/ap.b3d", Some("ENV/ap.res"), None)
        .expect("ap");
    let aa = g
        .load_cluster_from_vfs(&vfs, "aa", "ENV/aa.b3d", Some("ENV/aa.res"), None)
        .expect("aa");

    let mut g_bounds = g.clone();
    let room_ap = g.find_by_name("room_ap_048").expect("room_ap_048");
    let room_aa = g
        .rooms()
        .iter()
        .copied()
        .find(|&r| g.node(r).is_some_and(|n| n.cluster == aa))
        .expect("aa room");
    let truck_root = g
        .cluster(trucks)
        .unwrap()
        .root_nodes
        .iter()
        .copied()
        .find(|&n| g_bounds.compute_child_bounds(n).radius > 0.5)
        .expect("trucks root with geometry");
    let _ = ap;

    for (label, root_id) in [
        ("room_ap_048", room_ap),
        ("aa_first_room", room_aa),
        ("trucks_root", truck_root),
    ] {
        let sph = g_bounds.compute_child_bounds(root_id);
        let cam_pos = Vec3::new(
            sph.center.x,
            sph.center.y - sph.radius.max(10.0) * 1.5,
            sph.center.z + 5.0,
        );
        let cam = VisibilityCamera {
            view_mat: Mat3x4::translation(-cam_pos),
            far_z: 5000.0,
            ..VisibilityCamera::default()
        };
        let vf = collect_visible(&g, root_id, &cam);
        let compiled = compile_scene_draws(
            &g,
            &vf,
            None,
            &[],
            &[],
            &DrawCompileOptions {
                camera_world_pos: cam_pos,
                ..DrawCompileOptions::default()
            },
            |_| Palette256::default_retail(),
            |_, _| TextureSlotMeta::default(),
            |_, _| Some((32, 32)),
        );
        assert!(
            !compiled.batches.is_empty(),
            "expected non-empty compiled batches for {label}"
        );
        if label == "room_ap_048" {
            let has_poly_mesh = compiled.batches.iter().any(|b| {
                b.node.and_then(|nid| g.node(nid)).is_some_and(|n| {
                    matches!(
                        &n.kind,
                        SceneNodeKind::Mesh {
                            faces: B3dMeshFaces::Polygons(_),
                            ..
                        }
                    )
                })
            });
            assert!(
                has_poly_mesh,
                "room_ap_048 must emit B3dMeshFaces::Polygons (`aux_idx`) batches!"
            );
            let has_proc_tree = compiled.batches.iter().any(|b| {
                b.node.and_then(|nid| g.node(nid)).is_some_and(|n| {
                    matches!(
                        &n.kind,
                        SceneNodeKind::Callback { test_fn, .. } if test_fn == "$$TreeGenerator1"
                    )
                })
            });
            assert!(
                has_proc_tree,
                "room_ap_048 must emit $$TreeGenerator1 procedural tree batches!"
            );
        }
        for b in &compiled.batches {
            let is_proc_tree = b.node.and_then(|nid| g.node(nid)).is_some_and(|n| {
                matches!(
                    &n.kind,
                    SceneNodeKind::Callback { test_fn, .. } if test_fn == "$$TreeGenerator1"
                )
            });
            if !is_proc_tree {
                assert_ne!(b.cull_mode, SceneCullMode::None);
            }
            match &b.geometry {
                SceneBatchGeometry::Dynamic { vertices, indices } => {
                    for &idx in indices {
                        assert!((idx as usize) < vertices.len());
                    }
                }
                SceneBatchGeometry::Static(key) => {
                    let mut verts = Vec::new();
                    let mut indices = Vec::new();
                    assert!(compile_static_mesh_into(
                        &g,
                        *key,
                        &Palette256::default_retail(),
                        &mut verts,
                        &mut indices,
                    ));
                    for &idx in &indices {
                        assert!((idx as usize) < verts.len());
                    }
                }
            }
        }
    }
}

#[test]
fn compile_scene_draws_with_lights_injects_and_ranks_external_sun_and_spots() {
    use crate::lighting::SceneLightType;

    let mut g = SceneGraph::new();
    let clu = g.add_empty_cluster("ext_light");
    g.clusters[clu.0 as usize].materials.push(SceneMaterial {
        name: "mat0".to_string(),
        spec: parse_material_spec("col 5", false),
    });
    let sph = BoundingSphere::new(Vec3::new(0.0, 10.0, 0.0), 5.0);
    let vg = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "vg".to_string(),
        raw_kind: 7,
        parent: None,
        flags: 0,
        sphere: sph,
        slots: vec![Vec::new()],
        kind: SceneNodeKind::VertexGroup1 {
            hit_ref: String::new(),
            hit_node: None,
            vertex_kind: 2,
            extra_uv_count: 0,
            vertices: vec![
                B3dVertexKey {
                    pos: [-1.0, 10.0, 0.0],
                    uv: [0.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
                },
                B3dVertexKey {
                    pos: [1.0, 10.0, 0.0],
                    uv: [1.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
                },
                B3dVertexKey {
                    pos: [0.0, 10.0, 2.0],
                    uv: [0.5, 1.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
                },
            ],
        },
    });
    let mesh = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "mesh".to_string(),
        raw_kind: 8,
        parent: Some(vg),
        flags: 0,
        sphere: sph,
        slots: Vec::new(),
        kind: SceneNodeKind::Mesh {
            mesh_kind: 8,
            mat_idx: 0,
            faces: B3dMeshFaces::Polygons(vec![B3dPolyFace {
                flags: 1,
                aux_idx: 0,
                mat_idx: 32767,
                tex_sets: 0,
                intensity: 1.0,
                vertices: (0..3)
                    .map(|index| B3dFaceVertex {
                        index,
                        uvs: Vec::new(),
                        normal: Some([0.0, -1.0, 0.0]),
                        intensity: None,
                    })
                    .collect(),
            }]),
        },
    });
    g.nodes[vg.0 as usize].slots[0].push(mesh);

    let cam = VisibilityCamera {
        view_mat: Mat3x4::IDENTITY,
        far_z: 1000.0,
        ..VisibilityCamera::default()
    };
    let vf = collect_visible(&g, vg, &cam);
    let sun = SceneLightDesc {
        light_type: SceneLightType::Directional,
        diffuse: [0.9, 0.85, 0.75, 1.0],
        specular: [0.9, 0.85, 0.75, 1.0],
        ambient: [0.1, 0.1, 0.1, 1.0],
        position: Vec3::new(0.0, 0.0, 500.0),
        direction: Vec3::new(0.0, 0.5, -0.866),
        range: 10_000.0,
        falloff: 1.0,
        attenuation: [1.0, 0.0, 0.0],
        theta: 0.0,
        phi: 0.0,
        fader_priority: 210,
    };
    let spot_near = SceneLightDesc {
        light_type: SceneLightType::Spot,
        diffuse: [1.0, 1.0, 0.9, 1.0],
        specular: [1.0, 1.0, 0.9, 1.0],
        ambient: [0.0, 0.0, 0.0, 1.0],
        position: Vec3::new(0.0, 4.0, 1.0),
        direction: Vec3::new(0.0, 1.0, 0.0),
        range: 40.0,
        falloff: 1.0,
        attenuation: [1.0, 0.0, 0.01],
        theta: 0.3,
        phi: 0.7,
        fader_priority: 130,
    };
    let spot_far = SceneLightDesc {
        position: Vec3::new(0.0, 500.0, 1.0),
        range: 10.0,
        ..spot_near
    };
    let compiled = compile_scene_draws_with_lights(
        &g,
        &vf,
        None,
        &[],
        &[],
        &[spot_near, spot_far, sun],
        &DrawCompileOptions::default(),
        |_| Palette256::default_retail(),
        |_, _| TextureSlotMeta::default(),
        |_, _| None,
    );
    assert_eq!(compiled.batches.len(), 1);
    let lights = &compiled.batches[0].lights;
    assert_eq!(lights.len(), 2, "out-of-range spot_far must be culled");
    assert_eq!(
        lights[0].light_type,
        SceneLightType::Directional,
        "sun must outrank spot"
    );
    assert_eq!(lights[1].light_type, SceneLightType::Spot);
}

#[test]
fn untextured_smooth_normal_triangles_use_hardware_material_color_not_white() {
    let mut g = SceneGraph::new();
    let clu = g.add_empty_cluster("untextured_black");
    let black_mat = MaterialSpec {
        flags: 0, // untextured `col` material (`_black col 1` -> palette index 0)
        color: 0,
        ..MaterialSpec::default()
    };
    g.clusters[clu.0 as usize].materials.push(SceneMaterial {
        name: "_black".to_string(),
        spec: black_mat,
    });
    let sph = BoundingSphere::new(Vec3::new(0.0, 10.0, 0.0), 4.0);
    let vg = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "vg_black".to_string(),
        raw_kind: 7,
        parent: None,
        flags: 0,
        sphere: sph,
        slots: vec![Vec::new()],
        kind: SceneNodeKind::VertexGroup1 {
            hit_ref: String::new(),
            hit_node: None,
            vertex_kind: 2,
            extra_uv_count: 0,
            vertices: vec![
                B3dVertexKey {
                    pos: [-1.0, 10.0, 0.0],
                    uv: [0.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
                },
                B3dVertexKey {
                    pos: [1.0, 10.0, 0.0],
                    uv: [0.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
                },
                B3dVertexKey {
                    pos: [0.0, 10.0, 1.0],
                    uv: [0.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
                },
            ],
        },
    });
    let mesh = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "mesh_black".to_string(),
        raw_kind: 8,
        parent: Some(vg),
        flags: 0,
        sphere: sph,
        slots: Vec::new(),
        kind: SceneNodeKind::Mesh {
            mesh_kind: 8,
            mat_idx: 0,
            faces: B3dMeshFaces::Triangles(vec![openkor_formats::b3d::B3dTriFace {
                flags: 0,
                tex_scale: 1.0,
                aux_idx: 0,
                mat_idx: 32767,
                vert_count: 3,
                indices: [0, 1, 2],
            }]),
        },
    });
    g.nodes[vg.0 as usize].slots[0].push(mesh);

    let cam = VisibilityCamera {
        view_mat: Mat3x4::IDENTITY,
        far_z: 1000.0,
        ..VisibilityCamera::default()
    };
    let vf = collect_visible(&g, vg, &cam);
    let mut pal = Palette256::default_retail();
    pal.rgb[0] = [0, 0, 0];
    let compiled = compile_scene_draws(
        &g,
        &vf,
        None,
        &[],
        &[],
        &DrawCompileOptions::default(),
        |_| pal,
        |_, _| TextureSlotMeta::default(),
        |_, _| None,
    );
    assert_eq!(compiled.batches.len(), 1);
    let b = &compiled.batches[0];
    assert!(
        b.material.lighting_enable,
        "smooth-normal untextured Triangles mesh must stay hardware-lit"
    );
    assert_eq!(b.material.diffuse, [0.0, 0.0, 0.0, 1.0]);
    assert_eq!(b.material.ambient, [0.0, 0.0, 0.0, 1.0]);
}

#[test]
fn still_procedural_tree_emits_four_fixed_planes_without_end_on_collapse() {
    let mats = [SceneMaterial {
        name: "tree01".to_string(),
        spec: MaterialSpec::default(),
    }];
    let pal = Palette256::default_retail();
    let fog = CompiledFogAmbient {
        fog_enable: false,
        fog_mode: 3,
        fog_start: 100.0,
        fog_end: 500.0,
        fog_color_argb: 0x0080_8080,
        ambient_color_argb: 0xFF80_8080,
    };
    let cam = VisibilityCamera {
        view_mat: Mat3x4::IDENTITY,
        ..VisibilityCamera::default()
    };
    let view = PortalViewState::from_camera(&cam);
    let opts = DrawCompileOptions {
        frame_time: 1.23,
        ..DrawCompileOptions::default()
    };
    // Fallen fir tree tilted 86 deg away from camera (+Y): local +Z aligns nearly parallel
    // with camera forward, which collapses upright single-ribbon `d.cross(cam_back)` by >10x.
    let fallen_world =
        Mat3x4::rotation_x(-1.50).mul_mat(&Mat3x4::translation(Vec3::new(0.0, 15.0, 0.0)));

    let upright = compile_procedural_tree_batch(
        ClusterId(0),
        NodeId(1),
        0,
        fallen_world,
        Vec3::ZERO,
        12.0,
        0x03, // shape 0 (fir), lv 0
        false,
        255,
        false,
        &mats,
        &view,
        &pal,
        &fog,
        &[],
        &opts,
        |_| TextureSlotMeta::default(),
    )
    .expect("upright batch");
    let still = compile_procedural_tree_batch(
        ClusterId(0),
        NodeId(1),
        0,
        fallen_world,
        Vec3::ZERO,
        12.0,
        0x03, // shape 0 (fir), lv 0
        true,
        255,
        false,
        &mats,
        &view,
        &pal,
        &fog,
        &[],
        &opts,
        |_| TextureSlotMeta::default(),
    )
    .expect("still batch");

    let (upright_v, _) = upright.dynamic_geometry().expect("upright dynamic");
    let (still_v, still_i) = still.dynamic_geometry().expect("still dynamic");
    assert_eq!(upright_v.len(), 12);
    assert_eq!(
        still_v.len(),
        48,
        "TreeGen_DrawStill must emit 4 crown planes"
    );
    assert_eq!(still_i.len(), 96, "4 planes * 8 tris * 3 indices");

    let max_xy_radius = |b: &SceneDrawBatch| -> f32 {
        b.dynamic_geometry()
            .expect("tree dynamic")
            .0
            .iter()
            .map(|v| (v.pos[0] * v.pos[0] + v.pos[1] * v.pos[1]).sqrt())
            .fold(0.0_f32, f32::max)
    };
    let upright_r = max_xy_radius(&upright);
    let still_r = max_xy_radius(&still);
    assert!(
        upright_r < 0.40,
        "upright single-ribbon collapses end-on (got r={upright_r})"
    );
    // Retail `Marker_DrawRays` cardinal rays: half-width = 0.5 * (0.75 * height / 2.0) = 2.25m.
    assert!(
        (still_r - 2.25).abs() < 1e-3,
        "still 4-plane fir tree must preserve full 2.25m radius end-on (got r={still_r})"
    );
    // Zero wind sway on crown tip (`still == true`).
    assert_eq!(still_v[6].pos, [0.0, 0.0, 12.0]);
}

#[test]
fn sound_source_welding_people_and_lamp_glow_callbacks_collect_and_compile() {
    let mut g = SceneGraph::new();
    let clu = g.add_empty_cluster("cb_test");
    g.clusters[clu.0 as usize].materials.push(SceneMaterial {
        name: "people3".into(),
        spec: parse_material_spec("tex 1", false),
    });
    g.clusters[clu.0 as usize].materials.push(SceneMaterial {
        name: "glow01".into(),
        spec: parse_material_spec("tex 2", false),
    });

    let sph = BoundingSphere::new(Vec3::new(0.0, 20.0, 0.0), 5.0);
    let mut people_vals = vec![0i32; 22];
    let corners: [[f32; 5]; 4] = [
        [-0.5, 0.0, 0.0, 0.0, 1.0],
        [0.5, 0.0, 0.0, 1.0, 1.0],
        [0.5, 0.0, 1.8, 1.0, 0.0],
        [-0.5, 0.0, 1.8, 0.0, 0.0],
    ];
    for (k, c) in corners.iter().enumerate() {
        for (j, &f) in c.iter().enumerate() {
            people_vals[k * 5 + j] = f.to_bits() as i32;
        }
    }
    people_vals[20] = 3; // people3
    let people_id = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "p3".into(),
        raw_kind: 40,
        flags: 0,
        sphere: sph,
        parent: None,
        slots: Vec::new(),
        kind: SceneNodeKind::Callback {
            event_fn: None,
            target_ref: None,
            target_node: None,
            test_fn: "$$People".into(),
            info: openkor_formats::b3d::B3dInts3 {
                a: 0,
                b: 0,
                values: people_vals,
            },
        },
    });

    // `$$StaticGlow` type 1 (expected 9 dwords): p[0..6] + "glow01\0".
    let mut glow_bytes = [0u8; 36];
    for (i, f) in [5.0f32, 80.0, 1.0, 3.0, 0.5, 0.0].iter().enumerate() {
        glow_bytes[i * 4..i * 4 + 4].copy_from_slice(&f.to_le_bytes());
    }
    glow_bytes[24..30].copy_from_slice(b"glow01");
    let glow_vals: Vec<i32> = glow_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let glow_id = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "g1".into(),
        raw_kind: 40,
        flags: 0,
        sphere: sph,
        parent: None,
        slots: Vec::new(),
        kind: SceneNodeKind::Callback {
            event_fn: None,
            target_ref: None,
            target_node: None,
            test_fn: "$$StaticGlow".into(),
            info: openkor_formats::b3d::B3dInts3 {
                a: 1,
                b: 0,
                values: glow_vals,
            },
        },
    });

    let weld_vals = vec![
        0.0f32.to_bits() as i32,
        20.0f32.to_bits() as i32,
        1.0f32.to_bits() as i32,
        0.0f32.to_bits() as i32,
        0.0f32.to_bits() as i32,
        1.0f32.to_bits() as i32,
    ];
    let weld_id = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "weld".into(),
        raw_kind: 40,
        flags: 0,
        sphere: sph,
        parent: None,
        slots: Vec::new(),
        kind: SceneNodeKind::Callback {
            event_fn: None,
            target_ref: None,
            target_node: None,
            test_fn: "$$WeldingSparkles".into(),
            info: openkor_formats::b3d::B3dInts3 {
                a: 0,
                b: 0,
                values: weld_vals,
            },
        },
    });

    let snd_id = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "wf".into(),
        raw_kind: 25,
        flags: 0,
        sphere: sph,
        parent: None,
        slots: Vec::new(),
        kind: SceneNodeKind::SoundSource {
            pitch_bits: 0,
            sound_kind: 0,
            i56: 0,
            sound_name: "wa_fallSound".into(),
            pos: Vec3::new(0.0, 20.0, 2.0),
            axis: Vec3::new(0.0, 0.0, 1.0),
            angle_lo: 0.0,
            angle_hi: 0.0,
            dist_lo: 50.0,
            dist_hi: 200.0,
            volume: 1.0,
        },
    });

    let room = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "room_cb".into(),
        raw_kind: 19,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::new(0.0, 20.0, 0.0), 50.0),
        parent: None,
        slots: vec![vec![people_id, glow_id, weld_id, snd_id]],
        kind: SceneNodeKind::Room {
            ways: Vec::new(),
            env_params: None,
            env_mat_table: Vec::new(),
        },
    });

    let cam = VisibilityCamera::default();
    let vis = collect_visible(&g, room, &cam);
    assert_eq!(vis.sound_sources.len(), 1);
    assert_eq!(vis.sound_sources[0].sound_name, "wa_fallSound");
    assert_eq!(vis.welding_emitters.len(), 1);
    assert!(
        vis.packets
            .iter()
            .any(|p| p.kind == DrawPacketKind::PeopleBillboard)
    );
    assert!(
        vis.packets
            .iter()
            .any(|p| p.kind == DrawPacketKind::LampGlow)
    );

    let compiled = compile_scene_draws(
        &g,
        &vis,
        None,
        &[],
        &[],
        &DrawCompileOptions::default(),
        |_| Palette256::default_retail(),
        |_, _| TextureSlotMeta::default(),
        |_, _| Some((16, 16)),
    );
    assert!(
        compiled.batches.len() >= 2,
        "expected both PeopleBillboard and LampGlow compiled batches, got {}",
        compiled.batches.len()
    );

    // NaN `$$WeldingSparkles` payload must be rejected at the visibility trust boundary.
    let nan_weld = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "weld_nan".into(),
        raw_kind: 18,
        flags: 0,
        sphere: sph,
        parent: None,
        slots: Vec::new(),
        kind: SceneNodeKind::Callback {
            test_fn: "$$WeldingSparkles".into(),
            event_fn: None,
            target_ref: None,
            target_node: None,
            info: openkor_formats::b3d::B3dInts3 {
                a: 0,
                b: 0,
                values: vec![
                    f32::NAN.to_bits() as i32,
                    20.0f32.to_bits() as i32,
                    1.0f32.to_bits() as i32,
                    0.0f32.to_bits() as i32,
                    0.0f32.to_bits() as i32,
                    1.0f32.to_bits() as i32,
                ],
            },
        },
    });
    let nan_room = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: clu,
        alive: true,
        name: "room_nan".into(),
        raw_kind: 19,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::new(0.0, 20.0, 0.0), 50.0),
        parent: None,
        slots: vec![vec![nan_weld]],
        kind: SceneNodeKind::Room {
            ways: Vec::new(),
            env_params: None,
            env_mat_table: Vec::new(),
        },
    });
    assert!(
        collect_visible(&g, nan_room, &cam)
            .welding_emitters
            .is_empty(),
        "non-finite welding payload must be rejected"
    );
}

#[test]
fn sky_light_colours_and_sign_swing_sway_affect_procedural_trees() {
    let rgb = compute_sky_light_rgb([0.2, 0.3, 0.6], [0.8, 0.6, 0.2], [0.2, 0.2, 0.2]);
    assert!((rgb[0] - 0.7).abs() < 1e-5);
    assert!((rgb[1] - 0.7).abs() < 1e-5);
    assert!((rgb[2] - 0.8).abs() < 1e-5);
    // Clamp above 1.0 and below 0.0.
    let clamped = compute_sky_light_rgb([0.9, -0.5, 0.5], [0.8, 0.0, 0.8], [0.6, 0.0, 0.6]);
    assert_eq!(clamped, [1.0, 0.0, 1.0]);

    let pal = Palette256::default_retail();
    let mats = vec![SceneMaterial {
        name: "tree01".into(),
        spec: MaterialSpec::default(),
    }];
    let cam = VisibilityCamera {
        view_mat: Mat3x4::IDENTITY,
        proj_mat: Mat3x4::IDENTITY,
        viewport_width: 640,
        viewport_height: 480,
        near_z: 1.0,
        far_z: 1000.0,
        has_d3d_device: true,
        ..VisibilityCamera::default()
    };
    let view = PortalViewState::from_camera(&cam);
    let fog = CompiledFogAmbient {
        fog_enable: false,
        fog_mode: 3,
        fog_color_argb: 0,
        fog_start: 100.0,
        fog_end: 500.0,
        ambient_color_argb: 0xFF33_3333,
    };
    let opts_warm = DrawCompileOptions {
        sky_rgb: Some([0.6, 0.1, 0.05]),
        tree_wind_sway: 0.0,
        ..DrawCompileOptions::default()
    };
    let opts_cool = DrawCompileOptions {
        sky_rgb: Some([0.05, 0.1, 0.6]),
        tree_wind_sway: 0.0,
        ..DrawCompileOptions::default()
    };
    let b_warm = compile_procedural_tree_batch_with_sway(
        ClusterId(0),
        NodeId(1),
        0,
        Mat3x4::translation(Vec3::new(0.0, 20.0, 0.0)),
        Vec3::ZERO,
        10.0,
        0x03,
        false,
        255,
        false,
        [0.0, 0.0],
        &mats,
        &view,
        &pal,
        &fog,
        &[],
        &opts_warm,
        |_| TextureSlotMeta::default(),
    )
    .expect("warm tree batch");
    let b_cool = compile_procedural_tree_batch_with_sway(
        ClusterId(0),
        NodeId(1),
        0,
        Mat3x4::translation(Vec3::new(0.0, 20.0, 0.0)),
        Vec3::ZERO,
        10.0,
        0x03,
        false,
        255,
        false,
        [1.5, 0.0],
        &mats,
        &view,
        &pal,
        &fog,
        &[],
        &opts_cool,
        |_| TextureSlotMeta::default(),
    )
    .expect("cool swayed tree batch");
    let (warm_v, _) = b_warm.dynamic_geometry().expect("warm tree dynamic");
    let (cool_v, _) = b_cool.dynamic_geometry().expect("cool tree dynamic");
    let warm_r = (warm_v[0].color >> 16) & 0xFF;
    let warm_b = warm_v[0].color & 0xFF;
    let cool_r = (cool_v[0].color >> 16) & 0xFF;
    let cool_b = cool_v[0].color & 0xFF;
    assert!(warm_r > warm_b && cool_b > cool_r);

    let max_x_0 = warm_v
        .iter()
        .map(|v| v.pos[0])
        .fold(f32::NEG_INFINITY, f32::max);
    let max_x_sway = cool_v
        .iter()
        .map(|v| v.pos[0])
        .fold(f32::NEG_INFINITY, f32::max);
    assert!(
        max_x_sway > max_x_0 + 1.0,
        "Sign_Swing extra_sway must lean crown toward +X ({max_x_sway} vs {max_x_0})"
    );
}

#[test]
fn high_poly_mesh_exceeding_u16_max_and_dense_glows_compile_cleanly() {
    use openkor_formats::b3d::{B3dFaceVertex, B3dInts3, B3dPolyFace, B3dTriFace};

    let pal = Palette256::default_retail();
    let mats = vec![SceneMaterial {
        name: "mat0".into(),
        spec: parse_material_spec("col 1", false),
    }];
    let fog = CompiledFogAmbient {
        fog_enable: false,
        fog_mode: 3,
        fog_color_argb: 0,
        fog_start: 100.0,
        fog_end: 500.0,
        ambient_color_argb: 0xFF33_3333,
    };
    let opts = DrawCompileOptions::default();

    // Build > 65535 vertices and reference vertices at 65536..=65538 via both Triangles and Polygons.
    let n_verts = 65_540usize;
    let mut vg_verts = Vec::with_capacity(n_verts);
    for i in 0..n_verts {
        vg_verts.push(B3dVertexKey {
            pos: [i as f32 * 0.001, (i % 3) as f32, 0.0],
            uv: [0.0, 0.0],
            extra_uvs: Vec::new(),
            attr: B3dVertexAttr::None,
        });
    }
    let pkt = DrawPacket {
        cluster: ClusterId(0),
        node: NodeId(1),
        kind: DrawPacketKind::Mesh,
        world_mat: Mat3x4::IDENTITY,
        clip_flags: 0,
        alpha: 255,
        mirror_parity: false,
        active_vertex_group: Some(NodeId(0)),
        view_idx: 0,
        fog_idx: 0,
        noz_override: false,
        room_env_idx: None,
        local_light_indices: [0; crate::visibility::MAX_SCOPED_PACKET_LIGHTS],
        local_light_count: 0,
    };

    // 1. Indexed triangle mesh > 65535 vertices emits a static key that compiles to u32 indices > 65535.
    let tri_faces = B3dMeshFaces::Triangles(vec![B3dTriFace {
        flags: 0,
        tex_scale: 1.0,
        mat_idx: 0,
        aux_idx: 0,
        vert_count: 3,
        indices: [65_536, 65_537, 65_538],
    }]);
    let mut g_big = SceneGraph::new();
    let big_cid = g_big.add_empty_cluster("big_mod");
    assert!(g_big.push_cluster_material(big_cid, mats[0].clone()));
    let vg_nid = g_big.insert_node(SceneNode {
        id: NodeId(0),
        name: "vg".into(),
        raw_kind: 7,
        cluster: big_cid,
        parent: None,
        slots: vec![Vec::new()],
        sphere: BoundingSphere::new(Vec3::ZERO, 100.0),
        flags: 0,
        alive: true,
        kind: SceneNodeKind::VertexGroup1 {
            hit_ref: String::new(),
            hit_node: None,
            vertex_kind: 0,
            extra_uv_count: 0,
            vertices: vg_verts.clone(),
        },
    });
    let tri_nid = g_big.insert_node(SceneNode {
        id: NodeId(0),
        name: "tri".into(),
        raw_kind: 35,
        cluster: big_cid,
        parent: Some(vg_nid),
        slots: Vec::new(),
        sphere: BoundingSphere::new(Vec3::ZERO, 100.0),
        flags: 0,
        alive: true,
        kind: SceneNodeKind::Mesh {
            mesh_kind: 35,
            mat_idx: 0,
            faces: tri_faces.clone(),
        },
    });
    let poly_faces = B3dMeshFaces::Polygons(vec![B3dPolyFace {
        flags: 0,
        tex_sets: 0,
        intensity: 1.0,
        mat_idx: 0,
        aux_idx: 0,
        vertices: vec![65_536u32, 65_537, 65_538]
            .into_iter()
            .map(|index| B3dFaceVertex {
                index,
                uvs: Vec::new(),
                normal: None,
                intensity: None,
            })
            .collect(),
    }]);
    let poly_nid = g_big.insert_node(SceneNode {
        id: NodeId(0),
        name: "poly".into(),
        raw_kind: 8,
        cluster: big_cid,
        parent: Some(vg_nid),
        slots: Vec::new(),
        sphere: BoundingSphere::new(Vec3::ZERO, 100.0),
        flags: 0,
        alive: true,
        kind: SceneNodeKind::Mesh {
            mesh_kind: 8,
            mat_idx: 0,
            faces: poly_faces.clone(),
        },
    });

    let mut tri_pkt = pkt;
    tri_pkt.cluster = big_cid;
    tri_pkt.node = tri_nid;
    tri_pkt.active_vertex_group = Some(vg_nid);
    let mut batches = Vec::new();
    compile_mesh_packet(
        &tri_pkt,
        vg_nid,
        &mats,
        LayeredOverrides::empty(),
        0,
        &tri_faces,
        0,
        &vg_verts,
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::ZERO,
        &Mat3x4::IDENTITY,
        None,
        &pal,
        &fog,
        &[],
        &opts,
        |_| TextureSlotMeta::default(),
        &mut batches,
    );
    assert_eq!(batches.len(), 1);
    let SceneBatchGeometry::Static(tri_key) = batches[0].geometry else {
        panic!("static >65535 triangle mesh must emit Static key");
    };
    let mut compiled_verts = Vec::new();
    let mut compiled_indices = Vec::new();
    assert!(compile_static_mesh_into(
        &g_big,
        tri_key,
        &pal,
        &mut compiled_verts,
        &mut compiled_indices
    ));
    assert_eq!(compiled_verts.len(), n_verts);
    assert_eq!(compiled_indices, vec![65_536u32, 65_537, 65_538]);

    // 2. Negative mesh_mat_idx is rejected cleanly without usize wrap.
    let mut neg_batches = Vec::new();
    compile_mesh_packet(
        &tri_pkt,
        vg_nid,
        &mats,
        LayeredOverrides::empty(),
        -1,
        &tri_faces,
        0,
        &vg_verts,
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::ZERO,
        &Mat3x4::IDENTITY,
        None,
        &pal,
        &fog,
        &[],
        &opts,
        |_| TextureSlotMeta::default(),
        &mut neg_batches,
    );
    assert!(neg_batches.is_empty());

    // 3. Polygon face referencing > 65535 indices compiles cleanly via static key.
    let mut poly_pkt = tri_pkt;
    poly_pkt.node = poly_nid;
    let mut poly_batches = Vec::new();
    compile_mesh_packet(
        &poly_pkt,
        vg_nid,
        &mats,
        LayeredOverrides::empty(),
        0,
        &poly_faces,
        0,
        &vg_verts,
        Vec3::new(0.0, 0.0, 1.0),
        Vec3::ZERO,
        &Mat3x4::IDENTITY,
        None,
        &pal,
        &fog,
        &[],
        &opts,
        |_| TextureSlotMeta::default(),
        &mut poly_batches,
    );
    assert_eq!(poly_batches.len(), 1);
    let SceneBatchGeometry::Static(poly_key) = poly_batches[0].geometry else {
        panic!("static >65535 polygon face must emit Static key");
    };
    assert!(compile_static_mesh_into(
        &g_big,
        poly_key,
        &pal,
        &mut compiled_verts,
        &mut compiled_indices
    ));
    assert_eq!(compiled_indices, vec![0u32, 1, 2]);

    // 4. Dense glow callbacks (> 100 emitters) compile all entries up to raised cap.
    let mut graph = SceneGraph::new();
    let cid = graph.add_empty_cluster("glow_mod");
    assert!(graph.push_cluster_material(
        cid,
        SceneMaterial {
            name: "lampglow".into(),
            spec: parse_material_spec("col 1", false),
        },
    ));
    let mut glow_pkt = pkt;
    glow_pkt.cluster = cid;
    // Type 3 (`small = true`, 7 words: 4 floats + 12 bytes name `"lampglow\0..."`).
    let mut raw = [0u8; 28];
    raw[0..4].copy_from_slice(&1.0f32.to_le_bytes()); // radius
    raw[4..8].copy_from_slice(&0.5f32.to_le_bytes());
    raw[8..12].copy_from_slice(&0.0f32.to_le_bytes());
    raw[12..16].copy_from_slice(&1000.0f32.to_le_bytes()); // max_dist
    raw[16..24].copy_from_slice(b"lampglow");
    let values: Vec<i32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect();
    let info = B3dInts3 { a: 3, b: 0, values };
    let mut glows = Vec::new();
    for _ in 0..150 {
        collect_lamp_glow_emitters(
            &graph,
            &glow_pkt,
            Vec3::new(0.0, 20.0, 2.0),
            &info,
            Vec3::ZERO,
            &mut glows,
        );
    }
    assert_eq!(glows.len(), 150);
}

#[test]
fn static_mesh_classification_keys_planar_refl_and_dynamic_fallback() {
    use openkor_formats::b3d::B3dTriFace;
    use openkor_formats::scene_res::parse_material_spec;

    let mut g = SceneGraph::new();
    let cid = g.add_empty_cluster("static_cls");
    // 0: textured static material (stage 0 = ClusterTexture coord 0, stage 1 = None)
    assert!(g.push_cluster_material(
        cid,
        SceneMaterial {
            name: "tex_static".into(),
            spec: parse_material_spec("tex 1", false),
        },
    ));
    // 1: untextured color material (stage 0 = None, stage 1 = None, reads palette[5])
    assert!(g.push_cluster_material(
        cid,
        SceneMaterial {
            name: "col_untex".into(),
            spec: parse_material_spec("col 5", false),
        },
    ));
    // 2: scrolling UV material (flag 4 -> MUST remain Dynamic)
    assert!(g.push_cluster_material(
        cid,
        SceneMaterial {
            name: "tex_scroll".into(),
            spec: parse_material_spec("tex 1 move 0.5 0.0", false),
        },
    ));
    // 3: planar road reflection stage-1 target (`mat_refl_road` with `0x2000` active)
    let mut refl_spec = parse_material_spec("tex 2 env 0.07 0.07", false);
    refl_spec.flags |= 0x2000;
    refl_spec.reflect = 0.5;
    assert!(g.push_cluster_material(
        cid,
        SceneMaterial {
            name: "mat_refl_road".into(),
            spec: refl_spec,
        },
    ));
    // 4: road material attaching `mat_refl_road` (stage 0 = coord 0, stage 1 = planar_refl_active)
    assert!(g.push_cluster_material(
        cid,
        SceneMaterial {
            name: "mat_road".into(),
            spec: parse_material_spec("tex 1 att 4", false),
        },
    ));

    let vg_verts = vec![
        B3dVertexKey {
            pos: [0.0, 0.0, 0.0],
            uv: [0.25, 0.75],
            attr: B3dVertexAttr::Normal([0.0, 0.0, 1.0]),
            extra_uvs: Vec::new(),
        },
        B3dVertexKey {
            pos: [1.0, 0.0, 0.0],
            uv: [0.5, 0.75],
            attr: B3dVertexAttr::Normal([0.0, 0.0, 1.0]),
            extra_uvs: Vec::new(),
        },
        B3dVertexKey {
            pos: [0.0, 1.0, 0.0],
            uv: [0.25, 0.5],
            attr: B3dVertexAttr::Normal([0.0, 0.0, 1.0]),
            extra_uvs: Vec::new(),
        },
    ];
    let vg_parent = g.insert_node(SceneNode {
        id: NodeId(0),
        name: "vg_parent".into(),
        raw_kind: 7,
        cluster: cid,
        parent: None,
        slots: vec![Vec::new()],
        sphere: BoundingSphere::new(Vec3::ZERO, 10.0),
        flags: 0,
        alive: true,
        kind: SceneNodeKind::VertexGroup1 {
            hit_ref: String::new(),
            hit_node: None,
            vertex_kind: 2,
            extra_uv_count: 0,
            vertices: vg_verts.clone(),
        },
    });
    let vg_alt = g.insert_node(SceneNode {
        id: NodeId(0),
        name: "vg_alt".into(),
        raw_kind: 7,
        cluster: cid,
        parent: None,
        slots: vec![Vec::new()],
        sphere: BoundingSphere::new(Vec3::ZERO, 10.0),
        flags: 0,
        alive: true,
        kind: SceneNodeKind::VertexGroup1 {
            hit_ref: String::new(),
            hit_node: None,
            vertex_kind: 0,
            extra_uv_count: 0,
            vertices: vg_verts.clone(),
        },
    });
    let tri = B3dMeshFaces::Triangles(vec![B3dTriFace {
        flags: 0,
        tex_scale: 1.0,
        mat_idx: 0,
        aux_idx: 0,
        vert_count: 3,
        indices: [0, 1, 2],
    }]);
    let make_mesh = |idx: u32, mat_idx: i32, faces: B3dMeshFaces| SceneNode {
        id: NodeId(0),
        name: format!("m{idx}"),
        raw_kind: 35,
        cluster: cid,
        parent: Some(vg_parent),
        slots: Vec::new(),
        sphere: BoundingSphere::new(Vec3::ZERO, 10.0),
        flags: 0,
        alive: true,
        kind: SceneNodeKind::Mesh {
            mesh_kind: 35,
            mat_idx,
            faces,
        },
    };
    let n_tex = g.insert_node(make_mesh(2, 0, tri.clone()));
    let n_col = g.insert_node(make_mesh(3, 1, tri.clone()));
    let n_scroll = g.insert_node(make_mesh(4, 2, tri.clone()));
    let n_road = g.insert_node(make_mesh(5, 4, tri));

    let mut pal = Palette256::default_retail();
    pal.rgb[4] = [10, 20, 30];

    let mut vf = VisibilityFrame::default();
    vf.views.push(PortalViewState::from_camera(
        &crate::visibility::VisibilityCamera::default(),
    ));
    vf.fog_scopes.push(crate::visibility::ScopedFogAmbient {
        fog_start: 100.0,
        fog_end: 500.0,
        fog_palette_idx: -1,
        ambient: [0.5, 0.5, 0.5],
    });
    vf.room_envs.push(RoomEnvMap {
        bounds: [0.0, 0.0, 10.0, 10.0],
        cluster: cid,
        material_idx: 0,
    });
    let mk_pkt = |node: NodeId, vg: NodeId, room_env_idx: Option<usize>| DrawPacket {
        cluster: cid,
        node,
        kind: DrawPacketKind::Mesh,
        world_mat: Mat3x4::IDENTITY,
        clip_flags: 0,
        alpha: 255,
        mirror_parity: false,
        active_vertex_group: Some(vg),
        view_idx: 0,
        fog_idx: 0,
        noz_override: false,
        room_env_idx,
        local_light_indices: [0; crate::visibility::MAX_SCOPED_PACKET_LIGHTS],
        local_light_count: 0,
    };
    vf.packets.push(mk_pkt(n_tex, vg_parent, None));
    vf.packets.push(mk_pkt(n_col, vg_alt, None)); // instanced under non-parent unlit vg_alt!
    vf.packets.push(mk_pkt(n_scroll, vg_parent, None));
    vf.packets.push(mk_pkt(n_road, vg_parent, None));
    vf.packets.push(mk_pkt(n_tex, vg_parent, Some(0))); // RoomEnvLightmap -> Dynamic!

    let compiled = compile_scene_draws(
        &g,
        &vf,
        None,
        &[],
        &[],
        &DrawCompileOptions::default(),
        |_| pal,
        |_, _| TextureSlotMeta::default(),
        |_, _| None,
    );
    assert_eq!(compiled.batches.len(), 5);

    // 0: textured static lit -> Static with stage0 = Some(0), stage1 = None, not palette-decoupled
    let SceneBatchGeometry::Static(k_tex) = compiled.batches[0].geometry else {
        panic!("textured static mesh must emit Static");
    };
    assert_eq!(k_tex.vertex_group, vg_parent);
    assert_eq!(k_tex.stage0_coord_idx, Some(0));
    assert_eq!(k_tex.stage1_coord_idx, None);
    assert!(!k_tex.palette_decoupled_unlit);
    assert_eq!(compiled.batches[0].unlit_tint_rgba, None);

    // 1: untextured col 5 under vg_alt -> Static with stage0 = None (NOT Some(0)!), palette-decoupled
    let SceneBatchGeometry::Static(k_col) = compiled.batches[1].geometry else {
        panic!("untextured static mesh must emit Static");
    };
    assert_eq!(k_col.vertex_group, vg_alt);
    assert_eq!(k_col.stage0_coord_idx, None);
    assert_eq!(k_col.stage1_coord_idx, None);
    assert!(k_col.palette_decoupled_unlit);
    let tint_before = compiled.batches[1]
        .unlit_tint_rgba
        .expect("unlit col must emit unlit_tint_rgba");
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    assert!(compile_static_mesh_into(
        &g,
        k_col,
        &pal,
        &mut verts,
        &mut indices
    ));
    assert_eq!(
        verts[0].uv0,
        [0.0, 0.0],
        "StageTextureSource::None must yield [0,0] UV"
    );
    assert_eq!(
        verts[0].color >> 24,
        255,
        "palette-decoupled unlit slab must bake neutral alpha = 255"
    );
    assert!(compile_static_mesh_into(
        &g,
        k_tex,
        &pal,
        &mut verts,
        &mut indices
    ));
    assert_eq!(
        verts[0].uv0,
        [0.25, 0.75],
        "ClusterTexture coord 0 must yield vk.uv"
    );

    // Palette mutation on slot 4 keeps `StaticMeshKey` INVARIANT while updating `unlit_tint_rgba`!
    let mut pal2 = pal;
    pal2.rgb[4] = [200, 150, 100];
    let compiled2 = compile_scene_draws(
        &g,
        &vf,
        None,
        &[],
        &[],
        &DrawCompileOptions::default(),
        |_| pal2,
        |_, _| TextureSlotMeta::default(),
        |_, _| None,
    );
    let SceneBatchGeometry::Static(k_col2) = compiled2.batches[1].geometry else {
        panic!("untextured static mesh must emit Static after palette change");
    };
    assert_eq!(
        k_col2, k_col,
        "palette mutation on slot 4 must keep StaticMeshKey stable"
    );
    assert_ne!(
        compiled2.batches[1].unlit_tint_rgba.unwrap(),
        tint_before,
        "unlit_tint_rgba must reflect updated palette"
    );

    // 2: scrolling UV -> Dynamic
    assert!(matches!(
        compiled.batches[2].geometry,
        SceneBatchGeometry::Dynamic { .. }
    ));

    // 3: planar_refl_active road -> Static with stage0 = Some(0), stage1 = None
    let SceneBatchGeometry::Static(k_road) = compiled.batches[3].geometry else {
        panic!("planar_refl_active road mesh must emit Static");
    };
    assert_eq!(k_road.stage0_coord_idx, Some(0));
    assert_eq!(k_road.stage1_coord_idx, None);

    // 4: RoomEnvLightmap -> Dynamic
    assert!(matches!(
        compiled.batches[4].geometry,
        SceneBatchGeometry::Dynamic { .. }
    ));

    // Cluster key enumerator includes tex, col, road and skips scroll!
    let baked_keys =
        collect_cluster_static_mesh_keys(&g, cid, true, MaterialCaps::default(), &pal, |_| {
            TextureSlotMeta::default()
        });
    let baked_nodes: Vec<NodeId> = baked_keys.iter().map(|k| k.node).collect();
    assert_eq!(baked_nodes, vec![n_tex, n_col, n_road]);
    assert!(
        baked_keys
            .iter()
            .any(|k| k.node == n_road && k.stage1_coord_idx.is_none())
    );
}

#[test]
fn compile_static_mesh_matches_dynamic_with_intensity_disabled_non_z_normal() {
    use openkor_formats::b3d::B3dTriFace;
    use openkor_formats::scene_res::parse_material_spec;

    let mut g = SceneGraph::new();
    let cid = g.add_empty_cluster("fixed_light");
    assert!(g.push_cluster_material(
        cid,
        SceneMaterial {
            name: "col_mat".into(),
            spec: parse_material_spec("col 5", false),
        },
    ));
    // Horizontal +Y and +X normals expose any mismatch in `fixed_vertex_light_dir()`.
    let vg_verts = vec![
        B3dVertexKey {
            pos: [0.0, 0.0, 0.0],
            uv: [0.0, 0.0],
            extra_uvs: Vec::new(),
            attr: B3dVertexAttr::Normal([0.0, 1.0, 0.0]),
        },
        B3dVertexKey {
            pos: [1.0, 0.0, 0.0],
            uv: [1.0, 0.0],
            extra_uvs: Vec::new(),
            attr: B3dVertexAttr::Normal([1.0, 0.0, 0.0]),
        },
        B3dVertexKey {
            pos: [0.0, 0.0, 1.0],
            uv: [0.0, 1.0],
            extra_uvs: Vec::new(),
            attr: B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
        },
    ];
    let vg_id = g.insert_node(SceneNode {
        id: NodeId(0),
        name: "vg".into(),
        raw_kind: 7,
        cluster: cid,
        parent: None,
        slots: vec![Vec::new()],
        sphere: BoundingSphere::new(Vec3::ZERO, 10.0),
        flags: 0,
        alive: true,
        kind: SceneNodeKind::VertexGroup1 {
            hit_ref: String::new(),
            hit_node: None,
            vertex_kind: 2,
            extra_uv_count: 0,
            vertices: vg_verts.clone(),
        },
    });
    let n_tri = g.insert_node(SceneNode {
        id: NodeId(0),
        name: "tri".into(),
        raw_kind: 35,
        cluster: cid,
        parent: Some(vg_id),
        slots: Vec::new(),
        sphere: BoundingSphere::new(Vec3::ZERO, 10.0),
        flags: 0,
        alive: true,
        kind: SceneNodeKind::Mesh {
            mesh_kind: 35,
            mat_idx: 0,
            faces: B3dMeshFaces::Triangles(vec![B3dTriFace {
                flags: 0,
                tex_scale: 1.0,
                mat_idx: 0,
                aux_idx: 0,
                vert_count: 3,
                indices: [0, 1, 2],
            }]),
        },
    });
    let n_poly = g.insert_node(SceneNode {
        id: NodeId(0),
        name: "poly".into(),
        raw_kind: 8,
        cluster: cid,
        parent: Some(vg_id),
        slots: Vec::new(),
        sphere: BoundingSphere::new(Vec3::ZERO, 10.0),
        flags: 0,
        alive: true,
        kind: SceneNodeKind::Mesh {
            mesh_kind: 8,
            mat_idx: 32767,
            faces: B3dMeshFaces::Polygons(vec![B3dPolyFace {
                flags: 1 | 16,
                tex_sets: 0,
                mat_idx: 0,
                aux_idx: 0,
                intensity: 1.0,
                vertices: (0..3)
                    .map(|i| B3dFaceVertex {
                        index: i,
                        uvs: Vec::new(),
                        normal: None,
                        intensity: None,
                    })
                    .collect(),
            }]),
        },
    });

    let mut pal = Palette256::default_retail();
    pal.rgb[4] = [200, 160, 120];
    let fixed_dir = fixed_vertex_light_dir();
    let base_col = mesh_build_base_color(&g.cluster(cid).unwrap().materials[0].spec, &pal);
    let expected_grayscale_colors: Vec<u32> = vg_verts
        .iter()
        .map(|vk| {
            let B3dVertexAttr::Normal(n) = vk.attr else {
                unreachable!();
            };
            mp_color([1.0, 1.0, 1.0], bake_fixed_light(n, fixed_dir), 1.0)
        })
        .collect();
    let expected_baked_colors: Vec<u32> = vg_verts
        .iter()
        .map(|vk| {
            let B3dVertexAttr::Normal(n) = vk.attr else {
                unreachable!();
            };
            mp_color(base_col, bake_fixed_light(n, fixed_dir), 1.0)
        })
        .collect();
    // Verify that +Y and -Y normals actually receive distinct baked intensities under `fixed_vertex_light_dir()`.
    assert_ne!(expected_grayscale_colors[0], expected_grayscale_colors[2]);

    for (node, sub_face) in [(n_tri, None), (n_poly, Some(0))] {
        let decoupled_key = StaticMeshKey {
            cluster: cid,
            node,
            vertex_group: vg_id,
            sub_face,
            intensity_enabled: false,
            palette_decoupled_unlit: true,
            stage0_coord_idx: None,
            stage1_coord_idx: None,
        };
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        assert!(compile_static_mesh_into(
            &g,
            decoupled_key,
            &pal,
            &mut verts,
            &mut indices
        ));
        let actual_colors: Vec<u32> = verts.iter().map(|v| v.color).collect();
        assert_eq!(
            actual_colors, expected_grayscale_colors,
            "palette-decoupled unlit static mesh must bake grayscale intensity k with neutral alpha 255"
        );

        let coupled_key = StaticMeshKey {
            palette_decoupled_unlit: false,
            ..decoupled_key
        };
        assert!(compile_static_mesh_into(
            &g,
            coupled_key,
            &pal,
            &mut verts,
            &mut indices
        ));
        let actual_coupled: Vec<u32> = verts.iter().map(|v| v.color).collect();
        assert_eq!(
            actual_coupled, expected_baked_colors,
            "non-decoupled static mesh baked fixed-light colors must match dynamic fixed_vertex_light_dir"
        );
    }
}

#[test]
fn palette_decoupled_unlit_preserves_alpha_slots_4_and_8_and_mixed_vertex_kind1() {
    let mut g = SceneGraph::new();
    let cid = g.add_empty_cluster("weather_slab");
    let mat_s4 = MaterialSpec {
        flags: 32,   // untextured + explicit alpha
        color: 4,    // palette[4]
        alpha: 0.25, // base_alpha = 0.75
        ..MaterialSpec::default()
    };
    let mat_s8 = MaterialSpec {
        flags: 0,
        color: 8, // palette[8]
        ..MaterialSpec::default()
    };
    g.cluster_mut(cid).unwrap().materials = vec![
        SceneMaterial {
            name: "road_s4".into(),
            spec: mat_s4,
        },
        SceneMaterial {
            name: "sky_s8".into(),
            spec: mat_s8,
        },
    ];

    let vg_intensity = g.insert_node(SceneNode {
        id: NodeId(0),
        name: "vg_int".into(),
        raw_kind: 7,
        cluster: cid,
        parent: None,
        slots: vec![Vec::new()],
        sphere: BoundingSphere::new(Vec3::ZERO, 10.0),
        flags: 0,
        alive: true,
        kind: SceneNodeKind::VertexGroup1 {
            hit_ref: String::new(),
            hit_node: None,
            vertex_kind: 0,
            extra_uv_count: 0,
            vertices: vec![
                B3dVertexKey {
                    pos: [0.0, 0.0, 0.0],
                    uv: [0.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Intensity(0.5),
                },
                B3dVertexKey {
                    pos: [1.0, 0.0, 0.0],
                    uv: [1.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Intensity(1.0),
                },
                B3dVertexKey {
                    pos: [0.0, 1.0, 0.0],
                    uv: [0.0, 1.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Intensity(0.25),
                },
            ],
        },
    });
    let vg_mixed_vk1 = g.insert_node(SceneNode {
        id: NodeId(0),
        name: "vg_vk1".into(),
        raw_kind: 7,
        cluster: cid,
        parent: None,
        slots: vec![Vec::new()],
        sphere: BoundingSphere::new(Vec3::ZERO, 10.0),
        flags: 0,
        alive: true,
        kind: SceneNodeKind::VertexGroup1 {
            hit_ref: String::new(),
            hit_node: None,
            vertex_kind: 1,
            extra_uv_count: 0,
            vertices: vec![
                B3dVertexKey {
                    pos: [0.0, 0.0, 0.0],
                    uv: [0.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.2, 0.4, 0.6]),
                },
                B3dVertexKey {
                    pos: [1.0, 0.0, 0.0],
                    uv: [1.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Intensity(0.5),
                },
                B3dVertexKey {
                    pos: [0.0, 1.0, 0.0],
                    uv: [0.0, 1.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([0.8, 0.2, 0.1]),
                },
            ],
        },
    });
    let mk_tri = |g: &mut SceneGraph, name: &str, parent: NodeId, mat_idx: i32| {
        g.insert_node(SceneNode {
            id: NodeId(0),
            name: name.into(),
            raw_kind: 35,
            cluster: cid,
            parent: Some(parent),
            slots: Vec::new(),
            sphere: BoundingSphere::new(Vec3::ZERO, 5.0),
            flags: 0,
            alive: true,
            kind: SceneNodeKind::Mesh {
                mesh_kind: 35,
                mat_idx,
                faces: B3dMeshFaces::Triangles(vec![openkor_formats::b3d::B3dTriFace {
                    flags: 0,
                    tex_scale: 1.0,
                    mat_idx: 0,
                    aux_idx: 0,
                    vert_count: 3,
                    indices: [0, 1, 2],
                }]),
            },
        })
    };
    let n_s4 = mk_tri(&mut g, "n_s4", vg_intensity, 0);
    let n_s8 = mk_tri(&mut g, "n_s8", vg_intensity, 1);
    let n_vk1 = mk_tri(&mut g, "n_vk1", vg_mixed_vk1, 0);

    let mut vf = VisibilityFrame::default();
    vf.views.push(PortalViewState::from_camera(
        &crate::visibility::VisibilityCamera::default(),
    ));
    vf.fog_scopes.push(crate::visibility::ScopedFogAmbient {
        fog_start: 100.0,
        fog_end: 500.0,
        fog_palette_idx: -1,
        ambient: [0.5, 0.5, 0.5],
    });
    let mk_pkt = |node: NodeId, vg: NodeId| DrawPacket {
        cluster: cid,
        node,
        kind: DrawPacketKind::Mesh,
        world_mat: Mat3x4::IDENTITY,
        clip_flags: 0,
        alpha: 255,
        mirror_parity: false,
        active_vertex_group: Some(vg),
        view_idx: 0,
        fog_idx: 0,
        noz_override: false,
        room_env_idx: None,
        local_light_indices: [0; crate::visibility::MAX_SCOPED_PACKET_LIGHTS],
        local_light_count: 0,
    };
    vf.packets.push(mk_pkt(n_s4, vg_intensity));
    vf.packets.push(mk_pkt(n_s8, vg_intensity));
    vf.packets.push(mk_pkt(n_vk1, vg_mixed_vk1));

    let mut pal_a = Palette256::default_retail();
    pal_a.rgb[4] = [100, 120, 140];
    pal_a.rgb[8] = [40, 80, 160];
    let mut pal_b = pal_a;
    pal_b.rgb[4] = [220, 200, 180];
    pal_b.rgb[8] = [10, 20, 30];

    let comp_a = compile_scene_draws(
        &g,
        &vf,
        None,
        &[],
        &[],
        &DrawCompileOptions::default(),
        |_| pal_a,
        |_, _| TextureSlotMeta::default(),
        |_, _| None,
    );
    let comp_b = compile_scene_draws(
        &g,
        &vf,
        None,
        &[],
        &[],
        &DrawCompileOptions::default(),
        |_| pal_b,
        |_, _| TextureSlotMeta::default(),
        |_, _| None,
    );
    assert_eq!(comp_a.batches.len(), 3);
    assert_eq!(comp_b.batches.len(), 3);

    // Slots 4 and 8 keep identical StaticMeshKey across palette mutations, while unlit_tint_rgba updates
    // and preserves single-factor base_alpha = 0.75 (slab vertex alpha stays 255).
    for idx in [0usize, 1usize] {
        let SceneBatchGeometry::Static(ka) = comp_a.batches[idx].geometry else {
            panic!("expected static key");
        };
        let SceneBatchGeometry::Static(kb) = comp_b.batches[idx].geometry else {
            panic!("expected static key");
        };
        assert_eq!(
            ka, kb,
            "palette mutation on slot 4/8 must not change StaticMeshKey"
        );
        assert!(ka.palette_decoupled_unlit);
        let ta = comp_a.batches[idx].unlit_tint_rgba.unwrap();
        let tb = comp_b.batches[idx].unlit_tint_rgba.unwrap();
        assert_ne!(ta[0..3], tb[0..3]);
        let mut verts = Vec::new();
        let mut indices = Vec::new();
        assert!(compile_static_mesh_into(
            &g,
            ka,
            &pal_a,
            &mut verts,
            &mut indices
        ));
        assert_eq!(verts[0].color >> 24, 255);
        assert_ne!(
            verts[0].color & 0xFF,
            verts[1].color & 0xFF,
            "per-vertex intensity k must be preserved"
        );
    }
    assert!((comp_a.batches[0].unlit_tint_rgba.unwrap()[3] - 0.75).abs() < 1e-6);

    // Mixed vertex_kind == 1 mesh must NOT be palette-decoupled (per-vertex RGB must stay un-tinted).
    let SceneBatchGeometry::Static(k_vk1) = comp_a.batches[2].geometry else {
        panic!("expected static key for vertex_kind 1");
    };
    assert!(!k_vk1.palette_decoupled_unlit);
    assert_eq!(comp_a.batches[2].unlit_tint_rgba, None);
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    assert!(compile_static_mesh_into(
        &g,
        k_vk1,
        &pal_a,
        &mut verts,
        &mut indices
    ));
    assert_eq!(verts[0].color, 0xFF33_6699); // pack_rgb_unit([0.2, 0.4, 0.6]) untouched
}

#[test]
fn antiparallel_wheel_tread_normals_repaired_to_smooth_radial_outward_normals() {
    use openkor_formats::b3d::B3dTriFace;
    let mut g = SceneGraph::new();
    let cid = g.add_empty_cluster("wheel_tread");
    let mat = MaterialSpec {
        flags: 1,
        tex_idx: 0,
        ..MaterialSpec::default()
    };
    g.cluster_mut(cid).unwrap().materials = vec![SceneMaterial {
        name: "wheelPROT".into(),
        spec: mat,
    }];

    // Exact retail `LNKTRK27_0` `part0_1` quarter-tire tread geometry with opposing sidewall normals
    // `(+1, 0, 0)` on x=0 and `(-1, 0, 0)` on x=-0.28.
    let vg_tread = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: cid,
        alive: true,
        name: "part0_1".into(),
        raw_kind: 37,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 1.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::VertexGroup1 {
            hit_ref: String::new(),
            hit_node: None,
            vertex_kind: 2,
            extra_uv_count: 0,
            vertices: vec![
                B3dVertexKey {
                    pos: [0.0, -0.462, 0.267],
                    uv: [0.0, 2.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([1.0, 0.0, 0.0]),
                },
                B3dVertexKey {
                    pos: [-0.280, -0.533, 0.0],
                    uv: [1.0, 3.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([-1.0, 0.0, 0.0]),
                },
                B3dVertexKey {
                    pos: [0.0, -0.533, 0.0],
                    uv: [0.0, 3.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([1.0, 0.0, 0.0]),
                },
                B3dVertexKey {
                    pos: [-0.280, -0.462, 0.267],
                    uv: [1.0, 2.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([-1.0, 0.0, 0.0]),
                },
            ],
        },
    });
    let mesh_tread = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: cid,
        alive: true,
        name: "tread_mesh".into(),
        raw_kind: 35,
        parent: Some(vg_tread),
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 1.0),
        slots: Vec::new(),
        kind: SceneNodeKind::Mesh {
            mesh_kind: 35,
            mat_idx: 0,
            faces: B3dMeshFaces::Triangles(vec![
                B3dTriFace {
                    flags: 0x10,
                    tex_scale: 1.0,
                    mat_idx: 32767,
                    aux_idx: 0,
                    vert_count: 3,
                    indices: [0, 1, 2],
                },
                B3dTriFace {
                    flags: 0x10,
                    tex_scale: 1.0,
                    mat_idx: 32767,
                    aux_idx: 0,
                    vert_count: 3,
                    indices: [0, 3, 1],
                },
            ]),
        },
    });

    // Normal valid quad (same outward normal on all 3 vertices) MUST stay untouched.
    let vg_valid = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: cid,
        alive: true,
        name: "sidewall".into(),
        raw_kind: 37,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 1.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::VertexGroup1 {
            hit_ref: String::new(),
            hit_node: None,
            vertex_kind: 2,
            extra_uv_count: 0,
            vertices: vec![
                B3dVertexKey {
                    pos: [-0.28, 0.0, 0.5],
                    uv: [0.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([-0.9, 0.1, 0.424]),
                },
                B3dVertexKey {
                    pos: [-0.28, -0.5, 0.0],
                    uv: [1.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([-0.9, 0.1, 0.424]),
                },
                B3dVertexKey {
                    pos: [-0.28, 0.0, 0.0],
                    uv: [1.0, 1.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([-0.9, 0.1, 0.424]),
                },
            ],
        },
    });
    let mesh_valid = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: cid,
        alive: true,
        name: "sidewall_mesh".into(),
        raw_kind: 35,
        parent: Some(vg_valid),
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 1.0),
        slots: Vec::new(),
        kind: SceneNodeKind::Mesh {
            mesh_kind: 35,
            mat_idx: 0,
            faces: B3dMeshFaces::Triangles(vec![B3dTriFace {
                flags: 0x10,
                tex_scale: 1.0,
                mat_idx: 32767,
                aux_idx: 0,
                vert_count: 3,
                indices: [0, 1, 2],
            }]),
        },
    });

    let pal = Palette256::default();
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let key_tread = StaticMeshKey {
        cluster: cid,
        node: mesh_tread,
        vertex_group: vg_tread,
        sub_face: None,
        intensity_enabled: true,
        palette_decoupled_unlit: false,
        stage0_coord_idx: Some(0),
        stage1_coord_idx: None,
    };
    assert!(compile_static_mesh_into(
        &g,
        key_tread,
        &pal,
        &mut verts,
        &mut indices
    ));
    assert_eq!(verts.len(), 4);
    for (i, v) in verts.iter().enumerate() {
        // Every vertex on the tread quad must now have outward radial normal `(0, -0.966, +0.259)`.
        assert!(
            v.normal[0].abs() < 1e-3 && v.normal[1] < -0.9 && v.normal[2] > 0.2,
            "tread vertex {i} expected smooth radial outward normal, got {:?}",
            v.normal
        );
    }

    let key_valid = StaticMeshKey {
        cluster: cid,
        node: mesh_valid,
        vertex_group: vg_valid,
        sub_face: None,
        intensity_enabled: true,
        palette_decoupled_unlit: false,
        stage0_coord_idx: Some(0),
        stage1_coord_idx: None,
    };
    assert!(compile_static_mesh_into(
        &g,
        key_valid,
        &pal,
        &mut verts,
        &mut indices
    ));
    assert_eq!(
        verts[0].normal,
        [-0.9, 0.1, 0.424],
        "valid artist-authored smooth normals must not be altered"
    );

    // Exact retail `LNKTRK31_0` right-side wheel `MESH8` (`B3dMeshFaces::Polygons` strip,
    // `flags = 0x91`, `vc = 4`) must ALSO repair opposing `(-1,0,0)`/`(+1,0,0)` normals to outward radial.
    let vg_poly_tread = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: cid,
        alive: true,
        name: "part0_1_poly".into(),
        raw_kind: 37,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 1.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::VertexGroup1 {
            hit_ref: String::new(),
            hit_node: None,
            vertex_kind: 2,
            extra_uv_count: 0,
            vertices: vec![
                B3dVertexKey {
                    pos: [0.0, -0.533, 0.0],
                    uv: [0.0, 3.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([-1.0, 0.0, 0.0]),
                },
                B3dVertexKey {
                    pos: [0.280, -0.533, 0.0],
                    uv: [1.0, 3.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([1.0, 0.0, 0.0]),
                },
                B3dVertexKey {
                    pos: [0.0, -0.462, 0.267],
                    uv: [0.0, 2.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([-1.0, 0.0, 0.0]),
                },
                B3dVertexKey {
                    pos: [0.280, -0.462, 0.267],
                    uv: [1.0, 2.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal([1.0, 0.0, 0.0]),
                },
            ],
        },
    });
    let mesh_poly_tread = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: cid,
        alive: true,
        name: "poly_tread_mesh".into(),
        raw_kind: 8,
        parent: Some(vg_poly_tread),
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 1.0),
        slots: Vec::new(),
        kind: SceneNodeKind::Mesh {
            mesh_kind: 0,
            mat_idx: 0,
            faces: B3dMeshFaces::Polygons(vec![openkor_formats::b3d::B3dPolyFace {
                flags: 0x91, // strip (0x80) | vertex normals (0x10) | lit (0x01)
                tex_sets: 0,
                intensity: 1.0,
                mat_idx: 32767,
                aux_idx: 0,
                vertices: (0..4)
                    .map(|idx| openkor_formats::b3d::B3dFaceVertex {
                        index: idx,
                        uvs: Vec::new(),
                        normal: None,
                        intensity: None,
                    })
                    .collect(),
            }]),
        },
    });
    let key_poly = StaticMeshKey {
        cluster: cid,
        node: mesh_poly_tread,
        vertex_group: vg_poly_tread,
        sub_face: Some(0),
        intensity_enabled: true,
        palette_decoupled_unlit: false,
        stage0_coord_idx: Some(0),
        stage1_coord_idx: None,
    };
    assert!(compile_static_mesh_into(
        &g,
        key_poly,
        &pal,
        &mut verts,
        &mut indices
    ));
    assert_eq!(verts.len(), 4);
    for (i, v) in verts.iter().enumerate() {
        assert!(
            v.normal[0].abs() < 1e-3 && v.normal[1] < -0.9 && v.normal[2] > 0.2,
            "MESH8 right-wheel tread vertex {i} expected outward radial normal, got {:?}",
            v.normal
        );
    }
}

#[test]
fn procedural_tree_emits_spherical_crown_normals_and_switches_baked_vs_lit_mode() {
    use crate::draw_compile::compile_procedural_tree_batch_with_sway;
    use crate::graph::SceneMaterial;
    use crate::visibility::PortalViewState;
    use openkor_formats::scene_res::MaterialSpec;

    let pal = Palette256::default();
    let mats = vec![SceneMaterial {
        name: "tree01".into(),
        spec: MaterialSpec {
            flags: 1,
            tex_idx: 0,
            ..MaterialSpec::default()
        },
    }];
    let cam = VisibilityCamera {
        view_mat: Mat3x4::translation(Vec3::new(0.0, 20.0, 2.0)),
        proj_mat: Mat3x4::IDENTITY,
        near_z: 1.0,
        far_z: 200.0,
        ..VisibilityCamera::default()
    };
    let view = PortalViewState::from_camera(&cam);
    let fog_amb = CompiledFogAmbient {
        fog_enable: false,
        fog_mode: 0,
        fog_start: 100.0,
        fog_end: 500.0,
        fog_color_argb: 0,
        ambient_color_argb: 0xFF40_4040,
    };

    for still in [false, true] {
        // Classic baked mode (`lit_procedural_trees == false`)
        let baked_opts = DrawCompileOptions {
            sky_rgb: Some([0.2, 0.3, 0.5]),
            lit_procedural_trees: false,
            ..DrawCompileOptions::default()
        };
        let baked = compile_procedural_tree_batch_with_sway(
            ClusterId(0),
            NodeId(1),
            0,
            Mat3x4::IDENTITY,
            Vec3::new(0.0, 0.0, 0.0),
            12.0,
            1 << 8, // shape 1 has both trunk prism and crown
            still,
            255,
            false,
            [0.0, 0.0],
            &mats,
            &view,
            &pal,
            &fog_amb,
            &[],
            &baked_opts,
            |_| TextureSlotMeta::default(),
        )
        .expect("baked tree must compile");
        assert!(!baked.material.lighting_enable);

        // Clustered lit mode (`lit_procedural_trees == true`)
        let lit_opts = DrawCompileOptions {
            sky_rgb: Some([0.2, 0.3, 0.5]),
            lit_procedural_trees: true,
            ..DrawCompileOptions::default()
        };
        let lit = compile_procedural_tree_batch_with_sway(
            ClusterId(0),
            NodeId(1),
            0,
            Mat3x4::IDENTITY,
            Vec3::new(0.0, 0.0, 0.0),
            12.0,
            1 << 8,
            still,
            255,
            false,
            [0.0, 0.0],
            &mats,
            &view,
            &pal,
            &fog_amb,
            &[],
            &lit_opts,
            |_| TextureSlotMeta::default(),
        )
        .expect("lit tree must compile");
        assert!(lit.material.lighting_enable);
        assert!(
            lit.material.color_vertex,
            "lit procedural tree must keep color_vertex=true for vertical AO"
        );
        let (verts, _) = lit.dynamic_geometry().expect("dynamic geometry");
        let mut has_non_z_normal = false;
        let mut has_neutral_white_top = false;
        for v in verts {
            let len =
                (v.normal[0] * v.normal[0] + v.normal[1] * v.normal[1] + v.normal[2] * v.normal[2])
                    .sqrt();
            assert!(
                len.is_finite() && (len - 1.0).abs() < 1e-3,
                "tree normal must be finite unit length, got {:?}",
                v.normal
            );
            if v.normal[0].abs() > 0.05 || v.normal[1].abs() > 0.05 {
                has_non_z_normal = true;
            }
            let r = (v.color >> 16) & 0xFF;
            let g = (v.color >> 8) & 0xFF;
            let b = v.color & 0xFF;
            assert_eq!(r, g, "lit tree vertical AO must be neutral grayscale");
            assert_eq!(g, b, "lit tree vertical AO must be neutral grayscale");
            if r == 255 {
                has_neutral_white_top = true;
            }
        }
        assert!(
            has_non_z_normal,
            "tree crown/trunk normals must point outward radially, not flat +Z"
        );
        assert!(
            has_neutral_white_top,
            "lit tree crown top must use neutral 1.0 vertical AO"
        );
    }
}

#[test]
fn road_normal_repair_fixes_embankment_bleed_and_inverted_normals_only_on_road_surfaces() {
    use openkor_formats::b3d::B3dTriFace;

    let pal = Palette256::default();
    let mut g = SceneGraph::new();
    let cid = g.add_empty_cluster("ae_test");
    let mat = MaterialSpec {
        flags: 1,
        tex_idx: 0,
        ..MaterialSpec::default()
    };
    g.cluster_mut(cid).unwrap().materials = vec![
        SceneMaterial {
            name: "mat_road3".into(),
            spec: mat.clone(),
        },
        SceneMaterial {
            name: "mat_grass_1".into(),
            spec: mat,
        },
    ];

    // Flat horizontal quad `(p1 - p0) x (p2 - p0) = +Z`:
    // v0: valid gentle 5° camber (must stay untouched)
    // v1: 80° embankment-smoothed normal like `ae.b3d`/`af.b3d` (must be repaired to +Z)
    // v2, v3: valid +Z normal
    let gentle = [0.087_f32, 0.0, 0.996];
    let bad_side = [0.986_f32, 0.0, 0.164];
    let inverted = [0.0_f32, 0.0, -1.0];
    let up = [0.0_f32, 0.0, 1.0];
    let vg = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: cid,
        alive: true,
        name: "vg_road".into(),
        raw_kind: 37,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 20.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::VertexGroup1 {
            hit_ref: String::new(),
            hit_node: None,
            vertex_kind: 2,
            extra_uv_count: 0,
            vertices: vec![
                B3dVertexKey {
                    pos: [0.0, 0.0, 0.0],
                    uv: [0.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal(gentle),
                },
                B3dVertexKey {
                    pos: [10.0, 0.0, 0.0],
                    uv: [1.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal(bad_side),
                },
                B3dVertexKey {
                    pos: [10.0, 10.0, 0.0],
                    uv: [1.0, 1.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal(up),
                },
                B3dVertexKey {
                    pos: [0.0, 10.0, 0.0],
                    uv: [0.0, 1.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal(up),
                },
            ],
        },
    });
    // Separate road mesh where every vertex is uniformly inverted `(0, 0, -1)` (matching `bd.b3d`
    // `mat_troad2`, where `dot(n_i, n_j) = +1` so antiparallel repair does not trigger).
    let vg_inv = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: cid,
        alive: true,
        name: "vg_road_inv".into(),
        raw_kind: 37,
        parent: None,
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 20.0),
        slots: vec![Vec::new()],
        kind: SceneNodeKind::VertexGroup1 {
            hit_ref: String::new(),
            hit_node: None,
            vertex_kind: 2,
            extra_uv_count: 0,
            vertices: vec![
                B3dVertexKey {
                    pos: [0.0, 0.0, 0.0],
                    uv: [0.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal(inverted),
                },
                B3dVertexKey {
                    pos: [10.0, 0.0, 0.0],
                    uv: [1.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal(inverted),
                },
                B3dVertexKey {
                    pos: [10.0, 10.0, 0.0],
                    uv: [1.0, 1.0],
                    extra_uvs: Vec::new(),
                    attr: B3dVertexAttr::Normal(inverted),
                },
            ],
        },
    });
    let tris = vec![
        B3dTriFace {
            flags: 0x10,
            tex_scale: 1.0,
            mat_idx: 32767,
            aux_idx: 0,
            vert_count: 3,
            indices: [0, 1, 2],
        },
        B3dTriFace {
            flags: 0x10,
            tex_scale: 1.0,
            mat_idx: 32767,
            aux_idx: 0,
            vert_count: 3,
            indices: [0, 2, 3],
        },
    ];
    let mesh_road = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: cid,
        alive: true,
        name: "road_mesh".into(),
        raw_kind: 35,
        parent: Some(vg),
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 20.0),
        slots: Vec::new(),
        kind: SceneNodeKind::Mesh {
            mesh_kind: 35,
            mat_idx: 0,
            faces: B3dMeshFaces::Triangles(tris.clone()),
        },
    });
    let mesh_road_inv = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: cid,
        alive: true,
        name: "road_mesh_inv".into(),
        raw_kind: 35,
        parent: Some(vg_inv),
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 20.0),
        slots: Vec::new(),
        kind: SceneNodeKind::Mesh {
            mesh_kind: 35,
            mat_idx: 0,
            faces: B3dMeshFaces::Triangles(vec![tris[0]]),
        },
    });
    let mesh_grass = g.insert_node(SceneNode {
        id: NodeId(0),
        cluster: cid,
        alive: true,
        name: "grass_mesh".into(),
        raw_kind: 35,
        parent: Some(vg),
        flags: 0,
        sphere: BoundingSphere::new(Vec3::ZERO, 20.0),
        slots: Vec::new(),
        kind: SceneNodeKind::Mesh {
            mesh_kind: 35,
            mat_idx: 1,
            faces: B3dMeshFaces::Triangles(tris),
        },
    });

    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let key_road = StaticMeshKey {
        cluster: cid,
        node: mesh_road,
        vertex_group: vg,
        sub_face: None,
        intensity_enabled: true,
        palette_decoupled_unlit: false,
        stage0_coord_idx: Some(0),
        stage1_coord_idx: None,
    };
    assert!(compile_static_mesh_into(
        &g,
        key_road,
        &pal,
        &mut verts,
        &mut indices
    ));
    assert!(
        (verts[0].normal[0] - gentle[0]).abs() < 1e-4,
        "valid 5 deg road camber must stay untouched: {:?}",
        verts[0].normal
    );
    assert!(
        verts[1].normal[2] > 0.999 && verts[1].normal[0].abs() < 1e-4,
        "80 deg embankment-smoothed road normal must repair to +Z: {:?}",
        verts[1].normal
    );

    let key_road_inv = StaticMeshKey {
        node: mesh_road_inv,
        vertex_group: vg_inv,
        ..key_road
    };
    assert!(compile_static_mesh_into(
        &g,
        key_road_inv,
        &pal,
        &mut verts,
        &mut indices
    ));
    for (i, v) in verts.iter().enumerate() {
        assert!(
            v.normal[2] > 0.999,
            "uniformly inverted bd.b3d road vertex {i} must repair to +Z: {:?}",
            v.normal
        );
    }

    // Non-road material (`mat_grass_1`) must keep its original normals untouched.
    let key_grass = StaticMeshKey {
        node: mesh_grass,
        ..key_road
    };
    assert!(compile_static_mesh_into(
        &g,
        key_grass,
        &pal,
        &mut verts,
        &mut indices
    ));
    assert!(
        (verts[1].normal[0] - bad_side[0]).abs() < 1e-4,
        "non-road material normals must stay untouched: {:?}",
        verts[1].normal
    );
}

#[test]
fn resolve_tree_material_idx_matches_pair_single_and_default_fallbacks() {
    let mk = |name: &str| SceneMaterial {
        name: name.to_owned(),
        spec: MaterialSpec::default(),
    };
    let mats = vec![
        mk("mat_other"),
        mk("tree01"),
        mk("TREE45"),
        mk("tree7"),
        mk("tree1415"),
    ];
    // Pair matches (even/odd both map to pair name)
    assert_eq!(resolve_tree_material_idx(&mats, 0), Some(1));
    assert_eq!(resolve_tree_material_idx(&mats, 1), Some(1));
    assert_eq!(resolve_tree_material_idx(&mats, 4), Some(2));
    assert_eq!(resolve_tree_material_idx(&mats, 5), Some(2));
    assert_eq!(resolve_tree_material_idx(&mats, 14), Some(4));
    assert_eq!(resolve_tree_material_idx(&mats, 15), Some(4));
    // Single-name fallback when pair `tree67` is absent
    assert_eq!(resolve_tree_material_idx(&mats, 7), Some(3));
    // Default `tree01` fallback when neither pair nor single exists
    assert_eq!(resolve_tree_material_idx(&mats, 6), Some(1));
    assert_eq!(resolve_tree_material_idx(&mats, 10), Some(1));
    // Empty/unrelated material list returns None
    assert_eq!(resolve_tree_material_idx(&[mk("mat_road")], 0), None);
}
