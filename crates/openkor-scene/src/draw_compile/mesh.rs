use std::borrow::Cow;

use openkor_formats::b3d::{B3dFaceVertex, B3dMeshFaces, B3dVertexAttr, B3dVertexKey};
use openkor_formats::plm::Palette256;
use openkor_formats::scene_res::MaterialSpec;
use openkor_math::{Mat3x4, Plane, Vec3, safe_sqrt};

use crate::graph::{SceneGraph, SceneMaterial, SceneNodeKind};
use crate::ids::{BoundingSphere, ClusterId, NodeId};
use crate::lighting::{
    CompiledFogAmbient, MAX_ACTIVE_LIGHTS, SceneLightDesc, choose_top_lights, light_reaches_sphere,
};
use crate::material::{
    MaterialCaps, SceneCullMode, StageTextureSource, TextureSlotMeta, compile_material_state,
    compile_material_state_with_overrides, eval_layer_uv, project_room_env_uv,
};
use crate::overrides::LayeredOverrides;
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
    if global_lights.is_empty() && pkt.local_light_count == 0 {
        return Vec::new();
    }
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
fn effective_material_spec<'a>(
    materials: &'a [SceneMaterial],
    cluster_id: Option<ClusterId>,
    midx: usize,
    overrides: LayeredOverrides<'_>,
) -> Option<Cow<'a, MaterialSpec>> {
    let base = &materials.get(midx)?.spec;
    if let Some(cid) = cluster_id
        && let Some(ov) = overrides.material(cid, midx)
    {
        return Some(Cow::Owned(ov.apply_to(base)));
    }
    Some(Cow::Borrowed(base))
}

fn resolve_static_stage_coord(
    materials: &[SceneMaterial],
    cluster_id: Option<ClusterId>,
    overrides: LayeredOverrides<'_>,
    stage: &crate::material::CompiledStageState,
    allow_planar_refl: bool,
    bake_assume_planar_refl: bool,
) -> Option<Option<u8>> {
    match stage.source {
        StageTextureSource::None => Some(None),
        StageTextureSource::RoomEnvLightmap { .. } => None,
        StageTextureSource::ClusterTexture { .. } => {
            if let Some(midx) = stage.material_idx
                && let Some(spec) = effective_material_spec(materials, cluster_id, midx, overrides)
            {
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
fn build_unlit_tint_rgba(spec: &MaterialSpec, palette: &Palette256) -> [f32; 4] {
    let base_col = mesh_build_base_color(spec, palette);
    let base_alpha = if (spec.flags & 32) != 0 {
        (1.0 - f64::from(spec.alpha)) as f32
    } else {
        1.0
    };
    [base_col[0], base_col[1], base_col[2], base_alpha]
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
            let (base_col, base_alpha) = if !lit && key.palette_decoupled_unlit {
                ([1.0, 1.0, 1.0], 1.0)
            } else {
                let base_alpha = if (scene_mat.spec.flags & 32) != 0 {
                    1.0 - f64::from(scene_mat.spec.alpha)
                } else {
                    1.0
                };
                (mesh_build_base_color(&scene_mat.spec, palette), base_alpha)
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
            if lit {
                repair_antiparallel_mesh_normals(out_verts, out_indices, (face.flags & 4) != 0);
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
            let lit = vertex_kind == 2 && key.intensity_enabled;
            let (base_col, base_alpha) = if !lit && vertex_kind != 1 && key.palette_decoupled_unlit
            {
                ([1.0, 1.0, 1.0], 1.0)
            } else {
                let base_alpha = if (scene_mat.spec.flags & 32) != 0 {
                    1.0 - f64::from(scene_mat.spec.alpha)
                } else {
                    1.0
                };
                (mesh_build_base_color(&scene_mat.spec, palette), base_alpha)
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
            if lit {
                let flip = tri_faces.first().is_some_and(|t| (t.flags & 4) != 0);
                repair_antiparallel_mesh_normals(out_verts, out_indices, flip);
                if is_road_surface_material(&scene_mat.name) {
                    repair_road_mesh_normals(out_verts, out_indices, flip);
                }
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
                    if materials.get(fmat_idx).is_none() {
                        continue;
                    }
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
                        resolve_static_stage_coord(
                            materials,
                            None,
                            LayeredOverrides::empty(),
                            &mat_state.stages[0],
                            false,
                            false,
                        ),
                        resolve_static_stage_coord(
                            materials,
                            None,
                            LayeredOverrides::empty(),
                            &mat_state.stages[1],
                            true,
                            true,
                        ),
                    ) else {
                        continue;
                    };
                    let palette_decoupled_unlit = !lit;
                    keys.push(StaticMeshKey {
                        cluster: cluster_id,
                        node: nid,
                        vertex_group: vg_id,
                        sub_face: Some(face_i as u32),
                        intensity_enabled,
                        palette_decoupled_unlit,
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
                if materials.get(mesh_mat_idx).is_none() {
                    continue;
                }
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
                    resolve_static_stage_coord(
                        materials,
                        None,
                        LayeredOverrides::empty(),
                        &mat_state.stages[0],
                        false,
                        false,
                    ),
                    resolve_static_stage_coord(
                        materials,
                        None,
                        LayeredOverrides::empty(),
                        &mat_state.stages[1],
                        true,
                        true,
                    ),
                ) else {
                    continue;
                };
                let palette_decoupled_unlit = !lit && vertex_kind != 1;
                keys.push(StaticMeshKey {
                    cluster: cluster_id,
                    node: nid,
                    vertex_group: vg_id,
                    sub_face: None,
                    intensity_enabled,
                    palette_decoupled_unlit,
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
    overrides: LayeredOverrides<'_>,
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
                let Some(effective_spec) =
                    effective_material_spec(materials, Some(pkt.cluster), fmat_idx, overrides)
                else {
                    continue;
                };
                let lit = (face.flags & 1) != 0 && opts.intensity_enabled;
                let Some(mat_state) = compile_material_state_with_overrides(
                    materials,
                    Some(pkt.cluster),
                    fmat_idx,
                    None,
                    overrides,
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
                    resolve_static_stage_coord(
                        materials,
                        Some(pkt.cluster),
                        overrides,
                        &mat_state.stages[0],
                        false,
                        false,
                    ),
                    resolve_static_stage_coord(
                        materials,
                        Some(pkt.cluster),
                        overrides,
                        &mat_state.stages[1],
                        true,
                        false,
                    ),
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
                    let palette_decoupled_unlit = !lit;
                    let unlit_tint_rgba = palette_decoupled_unlit
                        .then(|| build_unlit_tint_rgba(&effective_spec, palette));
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
                        unlit_tint_rgba,
                        geometry: SceneBatchGeometry::Static(StaticMeshKey {
                            cluster: pkt.cluster,
                            node: pkt.node,
                            vertex_group: vg_id,
                            sub_face: Some(sub_face),
                            intensity_enabled: opts.intensity_enabled,
                            palette_decoupled_unlit,
                            stage0_coord_idx,
                            stage1_coord_idx,
                        }),
                    });
                    continue;
                }

                let base_col = mesh_build_base_color(&effective_spec, palette);
                let base_alpha = if (effective_spec.flags & 32) != 0 {
                    1.0 - f64::from(effective_spec.alpha)
                } else {
                    1.0
                };
                let flat_normal = derive_poly_normal(&face.vertices, vg_verts);

                let stage0_spec = match mat_state.stages[0].source {
                    StageTextureSource::ClusterTexture { .. } => {
                        mat_state.stages[0].material_idx.and_then(|midx| {
                            effective_material_spec(materials, Some(pkt.cluster), midx, overrides)
                        })
                    }
                    _ => None,
                };
                let stage1_spec = match mat_state.stages[1].source {
                    StageTextureSource::ClusterTexture { .. } => {
                        mat_state.stages[1].material_idx.and_then(|midx| {
                            effective_material_spec(materials, Some(pkt.cluster), midx, overrides)
                        })
                    }
                    _ => None,
                };

                let mut verts = Vec::with_capacity(face.vertices.len());
                let mut valid = true;
                for fv in &face.vertices {
                    let Some(vk) = vg_verts.get(fv.index as usize) else {
                        valid = false;
                        break;
                    };
                    let pos = Vec3::new(vk.pos[0], vk.pos[1], vk.pos[2]);
                    let uv0 = resolve_stage_uv(
                        stage0_spec.as_deref(),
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
                        stage1_spec.as_deref(),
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
                if lit {
                    repair_antiparallel_mesh_normals(&mut verts, &indices, (face.flags & 4) != 0);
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
                    unlit_tint_rgba: None,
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
            let Some(effective_spec) =
                effective_material_spec(materials, Some(pkt.cluster), mesh_mat_idx, overrides)
            else {
                return;
            };
            // `VertexDesc_Build` (`scene.cpp:2366-2407`) + `Mesh_Draw` (`scene.cpp:668`):
            // hardware normals (`D3DFVF_NORMAL`) enable D3D7 material lighting regardless of
            // whether the material is textured (`flags & 1`), so untextured `col` materials
            // (e.g. `_black col 1`, `_darkgrey col 2`) use `mat.diffuse` instead of white!
            let lit = vertex_kind == 2 && opts.intensity_enabled;
            let Some(mat_state) = compile_material_state_with_overrides(
                materials,
                Some(pkt.cluster),
                mesh_mat_idx,
                None,
                overrides,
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
                resolve_static_stage_coord(
                    materials,
                    Some(pkt.cluster),
                    overrides,
                    &mat_state.stages[0],
                    false,
                    false,
                ),
                resolve_static_stage_coord(
                    materials,
                    Some(pkt.cluster),
                    overrides,
                    &mat_state.stages[1],
                    true,
                    false,
                ),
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
                let palette_decoupled_unlit = !lit && vertex_kind != 1;
                let unlit_tint_rgba = palette_decoupled_unlit
                    .then(|| build_unlit_tint_rgba(&effective_spec, palette));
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
                    unlit_tint_rgba,
                    geometry: SceneBatchGeometry::Static(StaticMeshKey {
                        cluster: pkt.cluster,
                        node: pkt.node,
                        vertex_group: vg_id,
                        sub_face: None,
                        intensity_enabled: opts.intensity_enabled,
                        palette_decoupled_unlit,
                        stage0_coord_idx,
                        stage1_coord_idx,
                    }),
                });
                return;
            }

            let base_col = mesh_build_base_color(&effective_spec, palette);
            let base_alpha = if (effective_spec.flags & 32) != 0 {
                1.0 - f64::from(effective_spec.alpha)
            } else {
                1.0
            };
            let stage0_spec = match mat_state.stages[0].source {
                StageTextureSource::ClusterTexture { .. } => {
                    mat_state.stages[0].material_idx.and_then(|midx| {
                        effective_material_spec(materials, Some(pkt.cluster), midx, overrides)
                    })
                }
                _ => None,
            };
            let stage1_spec = match mat_state.stages[1].source {
                StageTextureSource::ClusterTexture { .. } => {
                    mat_state.stages[1].material_idx.and_then(|midx| {
                        effective_material_spec(materials, Some(pkt.cluster), midx, overrides)
                    })
                }
                _ => None,
            };
            let mut verts = Vec::with_capacity(vg_verts.len());
            for vk in vg_verts {
                let pos = Vec3::new(vk.pos[0], vk.pos[1], vk.pos[2]);
                let uv0 = resolve_stage_uv(
                    stage0_spec.as_deref(),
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
                    stage1_spec.as_deref(),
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
            if lit {
                repair_antiparallel_mesh_normals(&mut verts, &indices, any_flipped);
                if materials
                    .get(mesh_mat_idx)
                    .is_some_and(|m| is_road_surface_material(&m.name))
                {
                    repair_road_mesh_normals(&mut verts, &indices, any_flipped);
                }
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
                unlit_tint_rgba: None,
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
    stage_spec: Option<&MaterialSpec>,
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
            if let Some(spec) = stage_spec {
                eval_layer_uv(
                    spec,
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

/// Repairs broken antiparallel stored vertex normals on lit `Triangles` (`kind 35`) and
/// `Polygons` (`kind 8` strips/fans) meshes — e.g. retail `TRUCKS.B3D` left (`LNKTRK27_*`) and
/// right (`LNKTRK31_*`/`LNKTRK39_*`) wheel tread strips `part0_1..part3_1`, whose opposing rims
/// carry `(-1, 0, 0)` and `(+1, 0, 0)` sidewall normals. Under per-pixel lighting,
/// `normalize(mix(-X, +X, t))` collapses into a sharp 50/50 step function splitting every tire
/// into a bright half and a black half.
///
/// Triggers only when at least half of valid triangles have opposing vertex normals (`cos < -0.9`),
/// replacing referenced vertices with area-weighted smooth geometric normals oriented by winding
/// (`flip_winding` from `flags & 4`), and leaving all valid artist-authored normals untouched.
fn repair_antiparallel_mesh_normals(
    verts: &mut [SceneVertex3D],
    indices: &[u32],
    flip_winding: bool,
) {
    let vlen = verts.len();
    let dot_cos = |a: [f32; 3], b: [f32; 3]| -> f64 {
        let la2 = f64::from(a[0]) * f64::from(a[0])
            + f64::from(a[1]) * f64::from(a[1])
            + f64::from(a[2]) * f64::from(a[2]);
        let lb2 = f64::from(b[0]) * f64::from(b[0])
            + f64::from(b[1]) * f64::from(b[1])
            + f64::from(b[2]) * f64::from(b[2]);
        let denom = safe_sqrt(la2 * lb2);
        if denom <= 1e-8 {
            return 1.0;
        }
        (f64::from(a[0]) * f64::from(b[0])
            + f64::from(a[1]) * f64::from(b[1])
            + f64::from(a[2]) * f64::from(b[2]))
            / denom
    };

    let mut valid_tris = 0usize;
    let mut anti_tris = 0usize;
    for tri in indices.as_chunks::<3>().0 {
        let (u0, u1, u2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if u0 >= vlen || u1 >= vlen || u2 >= vlen {
            continue;
        }
        let (n0, n1, n2) = (verts[u0].normal, verts[u1].normal, verts[u2].normal);
        valid_tris += 1;
        let min_cos = dot_cos(n0, n1).min(dot_cos(n1, n2)).min(dot_cos(n2, n0));
        if min_cos < -0.9 {
            anti_tris += 1;
        }
    }
    if valid_tris == 0 || anti_tris * 2 < valid_tris {
        return;
    }

    let sign = if flip_winding { -1.0 } else { 1.0 };
    let mut accum = vec![[0.0_f64; 3]; vlen];
    for tri in indices.as_chunks::<3>().0 {
        let (u0, u1, u2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if u0 >= vlen || u1 >= vlen || u2 >= vlen {
            continue;
        }
        let p0 = verts[u0].pos;
        let p1 = verts[u1].pos;
        let p2 = verts[u2].pos;
        let e1 = [
            f64::from(p1[0]) - f64::from(p0[0]),
            f64::from(p1[1]) - f64::from(p0[1]),
            f64::from(p1[2]) - f64::from(p0[2]),
        ];
        let e2 = [
            f64::from(p2[0]) - f64::from(p0[0]),
            f64::from(p2[1]) - f64::from(p0[1]),
            f64::from(p2[2]) - f64::from(p0[2]),
        ];
        // Area-weighted `(p1 - p0) × (p2 - p0)` matches retail `Plane::FromPoints` / `CullMode::Cw`
        // outward orientation; flip when `flags & 4` (`CullMode::Ccw`).
        let fx = sign * (e1[1] * e2[2] - e1[2] * e2[1]);
        let fy = sign * (e1[2] * e2[0] - e1[0] * e2[2]);
        let fz = sign * (e1[0] * e2[1] - e1[1] * e2[0]);
        for idx in [u0, u1, u2] {
            accum[idx][0] += fx;
            accum[idx][1] += fy;
            accum[idx][2] += fz;
        }
    }

    for (v, acc) in verts.iter_mut().zip(accum.iter()) {
        let len = safe_sqrt(acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]);
        if len > 1e-6 {
            v.normal = [
                (acc[0] / len) as f32,
                (acc[1] / len) as f32,
                (acc[2] / len) as f32,
            ];
        }
    }
}

/// Identifies retail drivable road-surface materials (`mat_road*`, `mat_troad*`,
/// `mat_tunnel_road`, `mat_benzo_road`, `mat_gravii_road`, `mat_mount_road`, `mat_crkroad*`)
/// while excluding reflection overlays (`mat_refl_road`) and roadside fences (`mat_road_fence`).
fn is_road_surface_material(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.len() < 8 || !bytes[..4].eq_ignore_ascii_case(b"mat_") {
        return false;
    }
    let contains_ci = |needle: &[u8]| {
        bytes
            .windows(needle.len())
            .any(|w| w.eq_ignore_ascii_case(needle))
    };
    contains_ci(b"road") && !contains_ci(b"refl") && !contains_ci(b"fence")
}

/// Repairs grossly corrupted retail road vertex normals on lit `Triangles` (`kind 35`) meshes —
/// e.g. `ENV/{ae,af,aq,ba,bb,bc,db,dq,dr}.b3d` highway edges smoothed in 3ds Max with steep
/// embankments/retaining walls (`20°..82°` off the road plane) and `ENV/bd.b3d` `mat_troad2`
/// flat road strips exported with inverted `(0, 0, -1)` normals.
///
/// Computes area-weighted smooth geometric normals from the road mesh's own triangles and replaces
/// only upward-facing road vertices (`gn.z > 0.70`) whose stored normal is degenerate or deviates
/// by more than `15°` (`cos < 0.9659`), leaving valid smooth road camber/bank normals untouched.
fn repair_road_mesh_normals(verts: &mut [SceneVertex3D], indices: &[u32], flip_winding: bool) {
    // cos(15 deg) = 0.9659258
    const MAX_DEV_COS: f64 = 0.9659;
    let vlen = verts.len();
    let sign = if flip_winding { -1.0 } else { 1.0 };
    let mut accum = vec![[0.0_f64; 3]; vlen];
    for tri in indices.as_chunks::<3>().0 {
        let (u0, u1, u2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        if u0 >= vlen || u1 >= vlen || u2 >= vlen {
            continue;
        }
        let p0 = verts[u0].pos;
        let p1 = verts[u1].pos;
        let p2 = verts[u2].pos;
        let e1 = [
            f64::from(p1[0]) - f64::from(p0[0]),
            f64::from(p1[1]) - f64::from(p0[1]),
            f64::from(p1[2]) - f64::from(p0[2]),
        ];
        let e2 = [
            f64::from(p2[0]) - f64::from(p0[0]),
            f64::from(p2[1]) - f64::from(p0[1]),
            f64::from(p2[2]) - f64::from(p0[2]),
        ];
        let fx = sign * (e1[1] * e2[2] - e1[2] * e2[1]);
        let fy = sign * (e1[2] * e2[0] - e1[0] * e2[2]);
        let fz = sign * (e1[0] * e2[1] - e1[1] * e2[0]);
        for idx in [u0, u1, u2] {
            accum[idx][0] += fx;
            accum[idx][1] += fy;
            accum[idx][2] += fz;
        }
    }

    for (v, acc) in verts.iter_mut().zip(accum.iter()) {
        let glen = safe_sqrt(acc[0] * acc[0] + acc[1] * acc[1] + acc[2] * acc[2]);
        if glen <= 1e-6 {
            continue;
        }
        let gn = [acc[0] / glen, acc[1] / glen, acc[2] / glen];
        if gn[2] <= 0.70 {
            continue;
        }
        let n = v.normal;
        let nlen = safe_sqrt(
            f64::from(n[0]) * f64::from(n[0])
                + f64::from(n[1]) * f64::from(n[1])
                + f64::from(n[2]) * f64::from(n[2]),
        );
        let needs_repair = if nlen <= 1e-6 {
            true
        } else {
            let dot = (f64::from(n[0]) * gn[0] + f64::from(n[1]) * gn[1] + f64::from(n[2]) * gn[2])
                / nlen;
            dot < MAX_DEV_COS
        };
        if needs_repair {
            v.normal = [gn[0] as f32, gn[1] as f32, gn[2] as f32];
        }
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
