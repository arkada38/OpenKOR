use openkor_formats::b3d::{B3dFaceVertex, B3dMeshFaces, B3dVertexAttr, B3dVertexKey};
use openkor_formats::plm::Palette256;
use openkor_formats::scene_res::MaterialSpec;
use openkor_math::{Mat3x4, Plane, Vec3};

use crate::graph::{SceneGraph, SceneMaterial, SceneNodeKind};
use crate::ids::{BoundingSphere, ClusterId, NodeId};
use crate::lighting::{
    CompiledFogAmbient, MAX_ACTIVE_LIGHTS, SceneLightDesc, choose_top_lights, light_reaches_sphere,
};
use crate::material::{
    MaterialCaps, SceneCullMode, StageTextureSource, TextureSlotMeta, compile_material_state,
    eval_layer_uv, project_room_env_uv,
};
use crate::visibility::{DrawPacket, RoomEnvMap};

use super::{
    DrawCompileOptions, SceneBatchGeometry, SceneDrawBatch, ScenePrimitive, SceneVertex3D,
    StaticMeshKey,
};

const INV_255: f64 = f64::from_bits(0x3f70_1010_1010_1010);
// `VertexDesc_Build` (`scene.cpp:2337-2342`) fixed-light angles (`pi/4`, `pi/6`).
const VB_ROT_X: f32 = core::f32::consts::FRAC_PI_4;
const VB_ROT_Z: f32 = core::f32::consts::FRAC_PI_6;

pub(super) fn fixed_vertex_light_dir() -> Vec3 {
    let rx = Mat3x4::rotation_x(VB_ROT_X);
    let t = Vec3::new(rx.m[9] + rx.m[3], rx.m[10] + rx.m[4], rx.m[11] + rx.m[5]);
    let rz = Mat3x4::rotation_z(VB_ROT_Z);
    t.transform_point(&rz)
}

pub(super) fn extract_vertex_group(
    graph: &SceneGraph,
    vg_id: NodeId,
) -> Option<(u8, &[B3dVertexKey])> {
    match &graph.node(vg_id)?.kind {
        SceneNodeKind::VertexGroup1 {
            vertex_kind,
            vertices,
            ..
        }
        | SceneNodeKind::VertexGroup2 {
            vertex_kind,
            vertices,
            ..
        } => Some((*vertex_kind, vertices.as_slice())),
        _ => None,
    }
}

pub(super) fn model_eye(world_mat: &Mat3x4, cam_view_mat: &Mat3x4) -> Vec3 {
    let mv = world_mat.mul_mat(cam_view_mat);
    let inv = mv.inverse();
    Vec3::new(inv.m[9], inv.m[10], inv.m[11])
}

pub(super) fn gather_packet_lights(
    pkt: &DrawPacket,
    world_sphere: BoundingSphere,
    global_lights: &[SceneLightDesc],
    scoped_lights: &[Option<SceneLightDesc>],
    camera_pos: Vec3,
    far_clip: f64,
) -> Vec<SceneLightDesc> {
    let mut candidates = Vec::with_capacity(global_lights.len() + pkt.local_light_count as usize);
    for l in global_lights {
        if light_reaches_sphere(l, world_sphere) {
            candidates.push(*l);
        }
    }
    for &raw_idx in &pkt.local_light_indices[..(pkt.local_light_count as usize)] {
        let idx = raw_idx as usize;
        if let Some(Some(l)) = scoped_lights.get(idx)
            && light_reaches_sphere(l, world_sphere)
        {
            candidates.push(*l);
        }
    }
    choose_top_lights(&candidates, camera_pos, far_clip, MAX_ACTIVE_LIGHTS)
}

/// Classifies whether a compiled texture stage's UVs are static (`Some(coord_opt)`) or require
/// per-frame CPU evaluation (`None`).
///
/// `allow_planar_refl`: `true` for stage 1 (where `SCENE_WGSL` computes planar road reflection UVs
/// per pixel and ignores `in.uv1`), `false` for stage 0. When `bake_assume_planar_refl` is `true`
/// (cluster slab pre-baking before `WeatherVisuals::apply_live` toggles `0x2000`), stage-1 planar
/// reflection candidates (`(flags & 0x800) != 0 && env_kind == 0`) are classified as `Some(None)`.
fn resolve_static_stage_coord(
    materials: &[SceneMaterial],
    stage: &crate::material::CompiledStageState,
    allow_planar_refl: bool,
    bake_assume_planar_refl: bool,
) -> Option<Option<u8>> {
    match stage.source {
        StageTextureSource::None => Some(None),
        StageTextureSource::RoomEnvLightmap { .. } => None,
        StageTextureSource::ClusterTexture { .. } => {
            if let Some(midx) = stage.material_idx
                && let Some(sm) = materials.get(midx)
            {
                let spec = &sm.spec;
                let has_non_env_dyn =
                    (spec.flags & (4 | 8 | 0x10_0000)) != 0 || stage.force_wave_uv;
                if has_non_env_dyn {
                    return None;
                }
                if (spec.flags & 0x800) != 0 {
                    let is_gpu_planar = allow_planar_refl
                        && (stage.planar_refl_active
                            || (bake_assume_planar_refl && spec.env_kind == 0));
                    return is_gpu_planar.then_some(None);
                }
            }
            u8::try_from(stage.coord_index).ok().map(Some)
        }
    }
}

#[inline]
pub(super) fn pack_base_col_alpha(spec: &MaterialSpec, palette: &Palette256) -> u32 {
    let rgb = if (spec.flags & 1) != 0 {
        [255u8, 255, 255]
    } else {
        palette.rgb[(spec.color & 255) as usize]
    };
    let base_alpha = if (spec.flags & 32) != 0 {
        1.0 - f64::from(spec.alpha)
    } else {
        1.0
    };
    let a = (base_alpha * 255.0).clamp(0.0, 255.0) as u32;
    (a << 24) | (u32::from(rgb[0]) << 16) | (u32::from(rgb[1]) << 8) | u32::from(rgb[2])
}

/// Compiles a [`StaticMeshKey`] on demand into reusable scratch `out_verts` and `out_indices`,
/// producing geometry bit-identical to dynamic `compile_mesh_packet` evaluation.
///
/// Returns `false` (leaving outputs cleared) if the cluster, mesh node, vertex group, or face is
/// absent or invalid.
pub fn compile_static_mesh_into(
    graph: &SceneGraph,
    key: StaticMeshKey,
    palette: &Palette256,
    out_verts: &mut Vec<SceneVertex3D>,
    out_indices: &mut Vec<u32>,
) -> bool {
    out_verts.clear();
    out_indices.clear();
    let Some(cluster) = graph.cluster(key.cluster) else {
        return false;
    };
    let Some(node) = graph.node(key.node) else {
        return false;
    };
    let SceneNodeKind::Mesh { mat_idx, faces, .. } = &node.kind else {
        return false;
    };
    let Some((vertex_kind, vg_verts)) = extract_vertex_group(graph, key.vertex_group) else {
        return false;
    };
    let fixed_light_dir = fixed_vertex_light_dir();

    match (faces, key.sub_face) {
        (B3dMeshFaces::Polygons(poly_faces), Some(sub_face)) => {
            let Some(face) = poly_faces.get(sub_face as usize) else {
                return false;
            };
            if face.aux_idx < 0 || face.vertices.len() < 3 {
                return false;
            }
            let Some(scene_mat) = cluster.materials.get(face.aux_idx as usize) else {
                return false;
            };
            let lit = (face.flags & 1) != 0 && key.intensity_enabled;
            let base_col = mesh_build_base_color(&scene_mat.spec, palette);
            let base_alpha = if (scene_mat.spec.flags & 32) != 0 {
                1.0 - f64::from(scene_mat.spec.alpha)
            } else {
                1.0
            };
            let flat_normal = derive_poly_normal(&face.vertices, vg_verts);
            out_verts.reserve(face.vertices.len());
            for fv in &face.vertices {
                let Some(vk) = vg_verts.get(fv.index as usize) else {
                    out_verts.clear();
                    return false;
                };
                let uv0 = key.stage0_coord_idx.map_or([0.0, 0.0], |c| {
                    sample_vertex_uv(Some(fv), vk, face.flags, c as usize)
                });
                let uv1 = key.stage1_coord_idx.map_or([0.0, 0.0], |c| {
                    sample_vertex_uv(Some(fv), vk, face.flags, c as usize)
                });
                let vtx_nrm = if (face.flags & 16) != 0 {
                    if (face.flags & 32) != 0 {
                        fv.normal
                    } else if let B3dVertexAttr::Normal(vn) = vk.attr {
                        Some(vn)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let (normal, color) = if lit {
                    (vtx_nrm.unwrap_or(flat_normal), 0xFFFF_FFFF)
                } else {
                    let k = if (face.flags & 1) != 0 {
                        bake_fixed_light(vtx_nrm.unwrap_or(flat_normal), fixed_light_dir)
                    } else if (face.flags & 16) != 0 && (face.flags & 32) != 0 {
                        fv.intensity.unwrap_or(face.intensity)
                    } else {
                        face.intensity
                    };
                    ([0.0, 0.0, 1.0], mp_color(base_col, k, base_alpha))
                };
                out_verts.push(SceneVertex3D {
                    pos: vk.pos,
                    normal,
                    color,
                    specular: 0,
                    uv0,
                    uv1,
                });
            }
            triangulate_poly_or_strip_into(out_verts.len(), (face.flags & 128) != 0, out_indices);
            if out_indices.is_empty() {
                out_verts.clear();
                return false;
            }
            true
        }
        (B3dMeshFaces::Triangles(tri_faces), None) => {
            if tri_faces.is_empty()
                || vg_verts.is_empty()
                || *mat_idx < 0
                || u32::try_from(vg_verts.len()).is_err()
            {
                return false;
            }
            let Some(scene_mat) = cluster.materials.get(*mat_idx as usize) else {
                return false;
            };
            let base_col = mesh_build_base_color(&scene_mat.spec, palette);
            let base_alpha = if (scene_mat.spec.flags & 32) != 0 {
                1.0 - f64::from(scene_mat.spec.alpha)
            } else {
                1.0
            };
            out_verts.reserve(vg_verts.len());
            for vk in vg_verts {
                let uv0 = key
                    .stage0_coord_idx
                    .map_or([0.0, 0.0], |c| sample_vertex_uv(None, vk, 0, c as usize));
                let uv1 = key
                    .stage1_coord_idx
                    .map_or([0.0, 0.0], |c| sample_vertex_uv(None, vk, 0, c as usize));
                let (normal, color) = match (vertex_kind, vk.attr, key.intensity_enabled) {
                    (2, B3dVertexAttr::Normal(n), true) => (n, 0xFFFF_FFFF),
                    (2, B3dVertexAttr::Normal(n), false) => {
                        let l = bake_fixed_light(n, fixed_light_dir);
                        ([0.0, 0.0, 1.0], mp_color(base_col, l, base_alpha))
                    }
                    (1, B3dVertexAttr::Normal(rgb), _) => ([0.0, 0.0, 1.0], pack_rgb_unit(rgb)),
                    (_, B3dVertexAttr::Intensity(i), _) => {
                        ([0.0, 0.0, 1.0], mp_color(base_col, i, base_alpha))
                    }
                    _ => ([0.0, 0.0, 1.0], mp_color(base_col, 1.0, base_alpha)),
                };
                out_verts.push(SceneVertex3D {
                    pos: vk.pos,
                    normal,
                    color,
                    specular: 0,
                    uv0,
                    uv1,
                });
            }
            let vlen = out_verts.len();
            out_indices.reserve(tri_faces.len() * 3);
            for tri in tri_faces {
                let [i0, i1, i2] = tri.indices;
                if i0 < 0 || i1 < 0 || i2 < 0 {
                    continue;
                }
                let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
                if u0 < vlen && u1 < vlen && u2 < vlen {
                    out_indices.push(u0 as u32);
                    out_indices.push(u1 as u32);
                    out_indices.push(u2 as u32);
                }
            }
            if out_indices.is_empty() {
                out_verts.clear();
                return false;
            }
            true
        }
        _ => false,
    }
}

/// Enumerates all statically bakeable `.b3d` mesh keys belonging to `cluster` in deterministic
/// `NodeId` ascending order, skipping dynamic-UV meshes.
///
/// Used by `openkor-render::SceneAssetBank` to pre-bake per-cluster GPU static slabs.
pub fn collect_cluster_static_mesh_keys<T>(
    graph: &SceneGraph,
    cluster_id: ClusterId,
    intensity_enabled: bool,
    material_caps: MaterialCaps,
    palette: &Palette256,
    mut tex_meta: T,
) -> Vec<StaticMeshKey>
where
    T: FnMut(usize) -> TextureSlotMeta,
{
    let Some(cluster) = graph.cluster(cluster_id) else {
        return Vec::new();
    };
    let materials = &cluster.materials;
    let mut keys = Vec::new();
    for &nid in &cluster.node_ids {
        let Some(node) = graph.node(nid) else {
            continue;
        };
        if !node.alive || node.cluster != cluster_id {
            continue;
        }
        let SceneNodeKind::Mesh { mat_idx, faces, .. } = &node.kind else {
            continue;
        };
        // Walk up `node.parent` to find the lexical `VertexGroup` owning this mesh.
        let mut cur_parent = node.parent;
        let mut vg_id = None;
        for _ in 0..64 {
            let Some(pid) = cur_parent else {
                break;
            };
            let Some(pnode) = graph.node(pid) else {
                break;
            };
            if extract_vertex_group(graph, pid).is_some() {
                vg_id = Some(pid);
                break;
            }
            cur_parent = pnode.parent;
        }
        let Some(vg_id) = vg_id else {
            continue;
        };
        let Some((vertex_kind, vg_verts)) = extract_vertex_group(graph, vg_id) else {
            continue;
        };
        match faces {
            B3dMeshFaces::Polygons(poly_faces) => {
                for (face_i, face) in poly_faces.iter().enumerate() {
                    if face.aux_idx < 0
                        || face.vertices.len() < 3
                        || u32::try_from(face.vertices.len()).is_err()
                        || u32::try_from(face_i).is_err()
                    {
                        continue;
                    }
                    if !face
                        .vertices
                        .iter()
                        .all(|fv| (fv.index as usize) < vg_verts.len())
                    {
                        continue;
                    }
                    let fmat_idx = face.aux_idx as usize;
                    let Some(scene_mat) = materials.get(fmat_idx) else {
                        continue;
                    };
                    let lit = (face.flags & 1) != 0 && intensity_enabled;
                    let Some(mat_state) = compile_material_state(
                        materials,
                        fmat_idx,
                        lit,
                        0,
                        255,
                        false,
                        false,
                        None,
                        palette,
                        material_caps,
                        &mut tex_meta,
                    ) else {
                        continue;
                    };
                    let (Some(stage0_coord_idx), Some(stage1_coord_idx)) = (
                        resolve_static_stage_coord(materials, &mat_state.stages[0], false, false),
                        resolve_static_stage_coord(materials, &mat_state.stages[1], true, true),
                    ) else {
                        continue;
                    };
                    let unlit_color_rgba =
                        (!lit).then(|| pack_base_col_alpha(&scene_mat.spec, palette));
                    keys.push(StaticMeshKey {
                        cluster: cluster_id,
                        node: nid,
                        vertex_group: vg_id,
                        sub_face: Some(face_i as u32),
                        intensity_enabled,
                        unlit_color_rgba,
                        stage0_coord_idx,
                        stage1_coord_idx,
                    });
                }
            }
            B3dMeshFaces::Triangles(tri_faces) => {
                if tri_faces.is_empty()
                    || vg_verts.is_empty()
                    || *mat_idx < 0
                    || u32::try_from(vg_verts.len()).is_err()
                {
                    continue;
                }
                let vlen = vg_verts.len();
                let has_valid_tri = tri_faces.iter().any(|tri| {
                    let [i0, i1, i2] = tri.indices;
                    i0 >= 0
                        && i1 >= 0
                        && i2 >= 0
                        && (i0 as usize) < vlen
                        && (i1 as usize) < vlen
                        && (i2 as usize) < vlen
                });
                if !has_valid_tri {
                    continue;
                }
                let mesh_mat_idx = *mat_idx as usize;
                let Some(scene_mat) = materials.get(mesh_mat_idx) else {
                    continue;
                };
                let lit = vertex_kind == 2 && intensity_enabled;
                let Some(mat_state) = compile_material_state(
                    materials,
                    mesh_mat_idx,
                    lit,
                    0,
                    255,
                    false,
                    false,
                    None,
                    palette,
                    material_caps,
                    &mut tex_meta,
                ) else {
                    continue;
                };
                let (Some(stage0_coord_idx), Some(stage1_coord_idx)) = (
                    resolve_static_stage_coord(materials, &mat_state.stages[0], false, false),
                    resolve_static_stage_coord(materials, &mat_state.stages[1], true, true),
                ) else {
                    continue;
                };
                let ignores_base_col = (vertex_kind == 1 || lit)
                    && vg_verts
                        .iter()
                        .all(|vk| matches!(vk.attr, B3dVertexAttr::Normal(_)));
                let unlit_color_rgba =
                    (!ignores_base_col).then(|| pack_base_col_alpha(&scene_mat.spec, palette));
                keys.push(StaticMeshKey {
                    cluster: cluster_id,
                    node: nid,
                    vertex_group: vg_id,
                    sub_face: None,
                    intensity_enabled,
                    unlit_color_rgba,
                    stage0_coord_idx,
                    stage1_coord_idx,
                });
            }
        }
    }
    keys
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compile_mesh_packet<T>(
    pkt: &DrawPacket,
    vg_id: NodeId,
    materials: &[SceneMaterial],
    mesh_mat_idx: i32,
    faces: &B3dMeshFaces,
    vertex_kind: u8,
    vg_verts: &[B3dVertexKey],
    fixed_light_dir: Vec3,
    eye_in_model: Vec3,
    mvp_mat: &Mat3x4,
    room_env: Option<RoomEnvMap>,
    palette: &Palette256,
    fog_ambient: &CompiledFogAmbient,
    active_lights: &[SceneLightDesc],
    opts: &DrawCompileOptions,
    mut tex_meta: T,
    out_batches: &mut Vec<SceneDrawBatch>,
) where
    T: FnMut(usize) -> TextureSlotMeta,
{
    match faces {
        B3dMeshFaces::Polygons(poly_faces) => {
            let count = poly_faces.len();
            for step in 0..count {
                // `MeshObject_Draw` (`scene.cpp:5096-5102`) reverses face order on sorted pass (`flags & 1`).
                let face_i = if opts.sorted_pass {
                    count - 1 - step
                } else {
                    step
                };
                let face = &poly_faces[face_i];
                // `WireFaceHeader::auxIdx` (`CluMeshBuild::nodeIdx`, `framework.cpp:5351-5352`) holds the
                // cluster material index; `mat_idx` is the detail threshold (`32767`).
                if face.aux_idx < 0 || face.vertices.len() < 3 {
                    continue;
                }
                let fmat_idx = face.aux_idx as usize;
                let Some(scene_mat) = materials.get(fmat_idx) else {
                    continue;
                };
                let lit = (face.flags & 1) != 0 && opts.intensity_enabled;
                let Some(mat_state) = compile_material_state(
                    materials,
                    fmat_idx,
                    lit,
                    0,
                    pkt.alpha,
                    pkt.noz_override,
                    fog_ambient.fog_enable,
                    room_env,
                    palette,
                    opts.material_caps,
                    &mut tex_meta,
                ) else {
                    continue;
                };

                // `Ren_Mesh_Draw` (`renderer.cpp:5888-5895`) + `clusters.cpp:416`:
                // `face.flags & 4` flips `Cw (2)` <-> `Ccw (3)` (NEVER `None (1)`!).
                let cull_mode = if ((face.flags & 4) != 0) ^ pkt.mirror_parity {
                    SceneCullMode::Ccw
                } else {
                    SceneCullMode::Cw
                };

                if let (Some(stage0_coord_idx), Some(stage1_coord_idx), Ok(sub_face)) = (
                    resolve_static_stage_coord(materials, &mat_state.stages[0], false, false),
                    resolve_static_stage_coord(materials, &mat_state.stages[1], true, false),
                    u32::try_from(face_i),
                ) && u32::try_from(face.vertices.len()).is_ok()
                {
                    if !face
                        .vertices
                        .iter()
                        .all(|fv| (fv.index as usize) < vg_verts.len())
                    {
                        continue;
                    }
                    let unlit_color_rgba =
                        (!lit).then(|| pack_base_col_alpha(&scene_mat.spec, palette));
                    out_batches.push(SceneDrawBatch {
                        cluster: pkt.cluster,
                        node: Some(pkt.node),
                        view_idx: pkt.view_idx,
                        world_mat: pkt.world_mat,
                        primitive: ScenePrimitive::TriangleList,
                        cull_mode,
                        material: mat_state,
                        fog_ambient: *fog_ambient,
                        lights: if lit {
                            active_lights.to_vec()
                        } else {
                            Vec::new()
                        },
                        geometry: SceneBatchGeometry::Static(StaticMeshKey {
                            cluster: pkt.cluster,
                            node: pkt.node,
                            vertex_group: vg_id,
                            sub_face: Some(sub_face),
                            intensity_enabled: opts.intensity_enabled,
                            unlit_color_rgba,
                            stage0_coord_idx,
                            stage1_coord_idx,
                        }),
                    });
                    continue;
                }

                let base_col = mesh_build_base_color(&scene_mat.spec, palette);
                let base_alpha = if (scene_mat.spec.flags & 32) != 0 {
                    1.0 - f64::from(scene_mat.spec.alpha)
                } else {
                    1.0
                };
                let flat_normal = derive_poly_normal(&face.vertices, vg_verts);

                let mut verts = Vec::with_capacity(face.vertices.len());
                let mut valid = true;
                for fv in &face.vertices {
                    let Some(vk) = vg_verts.get(fv.index as usize) else {
                        valid = false;
                        break;
                    };
                    let pos = Vec3::new(vk.pos[0], vk.pos[1], vk.pos[2]);
                    let uv0 = resolve_stage_uv(
                        materials,
                        &mat_state.stages[0],
                        Some(fv),
                        vk,
                        face.flags,
                        pos,
                        &pkt.world_mat,
                        eye_in_model,
                        mvp_mat,
                        room_env,
                        opts.frame_time,
                    );
                    let uv1 = resolve_stage_uv(
                        materials,
                        &mat_state.stages[1],
                        Some(fv),
                        vk,
                        face.flags,
                        pos,
                        &pkt.world_mat,
                        eye_in_model,
                        mvp_mat,
                        room_env,
                        opts.frame_time,
                    );
                    // `Face_Read` (`framework.cpp:5383-5395`): when `flags & 16` is set on a lit face (`flags & 1`),
                    // per-vertex normal comes from `fv.normal` if `flags & 32` else from the `VertexGroup` (`vk.attr`).
                    let vtx_nrm = if (face.flags & 16) != 0 {
                        if (face.flags & 32) != 0 {
                            fv.normal
                        } else if let B3dVertexAttr::Normal(vn) = vk.attr {
                            Some(vn)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let (normal, color) = if lit {
                        (vtx_nrm.unwrap_or(flat_normal), 0xFFFF_FFFF)
                    } else {
                        let k = if (face.flags & 1) != 0 {
                            // `!opts.intensity_enabled`: `Face_Read:5391-5392` bakes fixed light from smooth or flat normal.
                            bake_fixed_light(vtx_nrm.unwrap_or(flat_normal), fixed_light_dir)
                        } else if (face.flags & 16) != 0 && (face.flags & 32) != 0 {
                            fv.intensity.unwrap_or(face.intensity)
                        } else {
                            face.intensity
                        };
                        ([0.0, 0.0, 1.0], mp_color(base_col, k, base_alpha))
                    };

                    verts.push(SceneVertex3D {
                        pos: vk.pos,
                        normal,
                        color,
                        specular: 0,
                        uv0,
                        uv1,
                    });
                }
                if !valid {
                    continue;
                }

                let indices = triangulate_poly_or_strip(verts.len(), (face.flags & 128) != 0);
                if indices.is_empty() {
                    continue;
                }

                out_batches.push(SceneDrawBatch {
                    cluster: pkt.cluster,
                    node: Some(pkt.node),
                    view_idx: pkt.view_idx,
                    world_mat: pkt.world_mat,
                    primitive: ScenePrimitive::TriangleList,
                    cull_mode,
                    material: mat_state,
                    fog_ambient: *fog_ambient,
                    lights: if lit {
                        active_lights.to_vec()
                    } else {
                        Vec::new()
                    },
                    geometry: SceneBatchGeometry::Dynamic {
                        vertices: verts,
                        indices,
                    },
                });
            }
        }
        B3dMeshFaces::Triangles(tri_faces) => {
            if tri_faces.is_empty()
                || vg_verts.is_empty()
                || mesh_mat_idx < 0
                || u32::try_from(vg_verts.len()).is_err()
            {
                return;
            }
            let mesh_mat_idx = mesh_mat_idx as usize;
            let Some(scene_mat) = materials.get(mesh_mat_idx) else {
                return;
            };
            // `VertexDesc_Build` (`scene.cpp:2366-2407`) + `Mesh_Draw` (`scene.cpp:668`):
            // hardware normals (`D3DFVF_NORMAL`) enable D3D7 material lighting regardless of
            // whether the material is textured (`flags & 1`), so untextured `col` materials
            // (e.g. `_black col 1`, `_darkgrey col 2`) use `mat.diffuse` instead of white!
            let lit = vertex_kind == 2 && opts.intensity_enabled;
            let Some(mat_state) = compile_material_state(
                materials,
                mesh_mat_idx,
                lit,
                0,
                pkt.alpha,
                pkt.noz_override,
                fog_ambient.fog_enable,
                room_env,
                palette,
                opts.material_caps,
                &mut tex_meta,
            ) else {
                return;
            };

            let any_flipped = tri_faces.first().is_some_and(|t| (t.flags & 4) != 0);
            let cull_mode = if any_flipped ^ pkt.mirror_parity {
                SceneCullMode::Ccw
            } else {
                SceneCullMode::Cw
            };

            if let (Some(stage0_coord_idx), Some(stage1_coord_idx)) = (
                resolve_static_stage_coord(materials, &mat_state.stages[0], false, false),
                resolve_static_stage_coord(materials, &mat_state.stages[1], true, false),
            ) {
                let vlen = vg_verts.len();
                let has_valid_tri = tri_faces.iter().any(|tri| {
                    let [i0, i1, i2] = tri.indices;
                    i0 >= 0
                        && i1 >= 0
                        && i2 >= 0
                        && (i0 as usize) < vlen
                        && (i1 as usize) < vlen
                        && (i2 as usize) < vlen
                });
                if !has_valid_tri {
                    return;
                }
                let ignores_base_col = (vertex_kind == 1 || lit)
                    && vg_verts
                        .iter()
                        .all(|vk| matches!(vk.attr, B3dVertexAttr::Normal(_)));
                let unlit_color_rgba =
                    (!ignores_base_col).then(|| pack_base_col_alpha(&scene_mat.spec, palette));
                out_batches.push(SceneDrawBatch {
                    cluster: pkt.cluster,
                    node: Some(pkt.node),
                    view_idx: pkt.view_idx,
                    world_mat: pkt.world_mat,
                    primitive: ScenePrimitive::TriangleList,
                    cull_mode,
                    material: mat_state,
                    fog_ambient: *fog_ambient,
                    lights: if lit {
                        active_lights.to_vec()
                    } else {
                        Vec::new()
                    },
                    geometry: SceneBatchGeometry::Static(StaticMeshKey {
                        cluster: pkt.cluster,
                        node: pkt.node,
                        vertex_group: vg_id,
                        sub_face: None,
                        intensity_enabled: opts.intensity_enabled,
                        unlit_color_rgba,
                        stage0_coord_idx,
                        stage1_coord_idx,
                    }),
                });
                return;
            }

            let base_col = mesh_build_base_color(&scene_mat.spec, palette);
            let base_alpha = if (scene_mat.spec.flags & 32) != 0 {
                1.0 - f64::from(scene_mat.spec.alpha)
            } else {
                1.0
            };
            let mut verts = Vec::with_capacity(vg_verts.len());
            for vk in vg_verts {
                let pos = Vec3::new(vk.pos[0], vk.pos[1], vk.pos[2]);
                let uv0 = resolve_stage_uv(
                    materials,
                    &mat_state.stages[0],
                    None,
                    vk,
                    0,
                    pos,
                    &pkt.world_mat,
                    eye_in_model,
                    mvp_mat,
                    room_env,
                    opts.frame_time,
                );
                let uv1 = resolve_stage_uv(
                    materials,
                    &mat_state.stages[1],
                    None,
                    vk,
                    0,
                    pos,
                    &pkt.world_mat,
                    eye_in_model,
                    mvp_mat,
                    room_env,
                    opts.frame_time,
                );
                // `VertexDesc_Build` (`scene.cpp:2366-2378`) + `Mesh_PrepareDraw` (`framework.cpp:6890-6925`).
                let (normal, color) = match (vertex_kind, vk.attr, opts.intensity_enabled) {
                    (2, B3dVertexAttr::Normal(n), true) => (n, 0xFFFF_FFFF),
                    (2, B3dVertexAttr::Normal(n), false) => {
                        let l = bake_fixed_light(n, fixed_light_dir);
                        ([0.0, 0.0, 1.0], mp_color(base_col, l, base_alpha))
                    }
                    (1, B3dVertexAttr::Normal(rgb), _) => ([0.0, 0.0, 1.0], pack_rgb_unit(rgb)),
                    (_, B3dVertexAttr::Intensity(i), _) => {
                        ([0.0, 0.0, 1.0], mp_color(base_col, i, base_alpha))
                    }
                    _ => ([0.0, 0.0, 1.0], mp_color(base_col, 1.0, base_alpha)),
                };
                verts.push(SceneVertex3D {
                    pos: vk.pos,
                    normal,
                    color,
                    specular: 0,
                    uv0,
                    uv1,
                });
            }

            let mut indices = Vec::with_capacity(tri_faces.len() * 3);
            let vlen = verts.len();
            for tri in tri_faces {
                let [i0, i1, i2] = tri.indices;
                if i0 < 0 || i1 < 0 || i2 < 0 {
                    continue;
                }
                let (u0, u1, u2) = (i0 as usize, i1 as usize, i2 as usize);
                if u0 < vlen && u1 < vlen && u2 < vlen {
                    indices.push(u0 as u32);
                    indices.push(u1 as u32);
                    indices.push(u2 as u32);
                }
            }
            if indices.is_empty() {
                return;
            }

            out_batches.push(SceneDrawBatch {
                cluster: pkt.cluster,
                node: Some(pkt.node),
                view_idx: pkt.view_idx,
                world_mat: pkt.world_mat,
                primitive: ScenePrimitive::TriangleList,
                cull_mode,
                material: mat_state,
                fog_ambient: *fog_ambient,
                lights: if lit {
                    active_lights.to_vec()
                } else {
                    Vec::new()
                },
                geometry: SceneBatchGeometry::Dynamic {
                    vertices: verts,
                    indices,
                },
            });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn resolve_stage_uv(
    materials: &[SceneMaterial],
    stage: &crate::material::CompiledStageState,
    fv: Option<&B3dFaceVertex>,
    vk: &B3dVertexKey,
    face_flags: u32,
    pos: Vec3,
    world_mat: &Mat3x4,
    eye_in_model: Vec3,
    mvp_mat: &Mat3x4,
    room_env: Option<RoomEnvMap>,
    frame_time: f64,
) -> [f32; 2] {
    match stage.source {
        StageTextureSource::None => [0.0, 0.0],
        StageTextureSource::RoomEnvLightmap { .. } => {
            if let Some(env) = room_env {
                project_room_env_uv(pos, world_mat, env.bounds)
            } else {
                [0.0, 0.0]
            }
        }
        StageTextureSource::ClusterTexture { .. } => {
            let base_uv = sample_vertex_uv(fv, vk, face_flags, stage.coord_index);
            if let Some(midx) = stage.material_idx
                && let Some(sm) = materials.get(midx)
            {
                eval_layer_uv(
                    &sm.spec,
                    stage.force_wave_uv,
                    frame_time,
                    pos,
                    base_uv,
                    eye_in_model,
                    mvp_mat,
                )
            } else {
                base_uv
            }
        }
    }
}

fn sample_vertex_uv(
    fv: Option<&B3dFaceVertex>,
    vk: &B3dVertexKey,
    face_flags: u32,
    coord_index: usize,
) -> [f32; 2] {
    if let Some(face_v) = fv
        && (face_flags & 2) != 0
        && let Some(&uv) = face_v.uvs.get(coord_index).or_else(|| face_v.uvs.first())
    {
        return uv;
    }
    if coord_index == 0 {
        vk.uv
    } else {
        vk.extra_uvs.get(coord_index - 1).copied().unwrap_or(vk.uv)
    }
}

pub(super) fn mesh_build_base_color(spec: &MaterialSpec, palette: &Palette256) -> [f32; 3] {
    if (spec.flags & 1) != 0 {
        [1.0, 1.0, 1.0]
    } else {
        let cb = palette.rgb[(spec.color & 255) as usize];
        [
            (f64::from(cb[0]) * INV_255) as f32,
            (f64::from(cb[1]) * INV_255) as f32,
            (f64::from(cb[2]) * INV_255) as f32,
        ]
    }
}

fn derive_poly_normal(fvs: &[B3dFaceVertex], vg_verts: &[B3dVertexKey]) -> [f32; 3] {
    if fvs.len() >= 3
        && let (Some(a), Some(b), Some(c)) = (
            vg_verts.get(fvs[0].index as usize),
            vg_verts.get(fvs[1].index as usize),
            vg_verts.get(fvs[2].index as usize),
        )
    {
        let n = Plane::from_points(
            Vec3::new(a.pos[0], a.pos[1], a.pos[2]),
            Vec3::new(b.pos[0], b.pos[1], b.pos[2]),
            Vec3::new(c.pos[0], c.pos[1], c.pos[2]),
        )
        .normal;
        return [n.x, n.y, n.z];
    }
    [0.0, 0.0, 1.0]
}

#[inline]
pub(super) fn bake_fixed_light(normal: [f32; 3], light_dir: Vec3) -> f32 {
    let dot = f64::from(normal[1]) * f64::from(light_dir.y)
        + f64::from(normal[2]) * f64::from(light_dir.z)
        + f64::from(light_dir.x) * f64::from(normal[0]);
    ((dot + 1.0) * 0.5) as f32
}

#[inline]
pub(super) fn mp_color(col: [f32; 3], k: f32, alpha: f64) -> u32 {
    let r = (f64::from(col[0]) * f64::from(k) * 255.0).clamp(0.0, 255.0) as u32;
    let g = (f64::from(col[1]) * f64::from(k) * 255.0).clamp(0.0, 255.0) as u32;
    let b = (f64::from(col[2]) * f64::from(k) * 255.0).clamp(0.0, 255.0) as u32;
    let a = (alpha * 255.0).clamp(0.0, 255.0) as u32;
    (a << 24) | (r << 16) | (g << 8) | b
}

#[inline]
fn pack_rgb_unit(rgb: [f32; 3]) -> u32 {
    let r = (f64::from(rgb[0]) * 255.0).clamp(0.0, 255.0) as u32;
    let g = (f64::from(rgb[1]) * 255.0).clamp(0.0, 255.0) as u32;
    let b = (f64::from(rgb[2]) * 255.0).clamp(0.0, 255.0) as u32;
    0xFF00_0000 | (r << 16) | (g << 8) | b
}

fn triangulate_poly_or_strip_into(vert_count: usize, is_strip: bool, out: &mut Vec<u32>) {
    out.clear();
    if vert_count < 3 || u32::try_from(vert_count).is_err() {
        return;
    }
    let tri_count = vert_count - 2;
    out.reserve(tri_count * 3);
    if is_strip {
        for i in 0..tri_count {
            let a = i as u32;
            let b = (i + 1) as u32;
            let c = (i + 2) as u32;
            if i % 2 == 0 {
                out.extend_from_slice(&[a, b, c]);
            } else {
                out.extend_from_slice(&[a, c, b]);
            }
        }
    } else {
        for i in 0..tri_count {
            out.extend_from_slice(&[0, (i + 1) as u32, (i + 2) as u32]);
        }
    }
}

/// Triangulates a convex polygon fan (`!is_strip`: `(0, i+1, i+2)`) or D3D7 triangle strip
/// (`is_strip`: even `(i, i+1, i+2)`, odd `(i, i+2, i+1)` preserving winding!).
pub(super) fn triangulate_poly_or_strip(vert_count: usize, is_strip: bool) -> Vec<u32> {
    let mut out = Vec::new();
    triangulate_poly_or_strip_into(vert_count, is_strip, &mut out);
    out
}
