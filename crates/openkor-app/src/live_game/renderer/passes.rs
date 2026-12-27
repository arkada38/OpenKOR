use openkor_formats::vehicle_mod::GlbLampKind;
use openkor_math::{Mat3x4, Plane, Vec3};
use openkor_render::{
    BlendFactor, Cabin3dFrameState, CabinGear, CabinPartMode, ClearFlags, CompareFunc,
    CompiledWorldVehicle, CsmCameraBasis, CsmPlanInput, CubeMapCabinFrameState, CullMode,
    CurvedCylinderGlass, Draw3DState, ENV_PROBE_MAX_ROOM_DIST_M, ENV_PROBE_MIN_CLUTTER_DIST_M,
    EffectsQualityTable, FilterMode, ForwardHemiViewDesc, FrameRenderParams, LightDesc, LightType,
    LogicalViewport, PixelViewport, PrecipitationLiveInput, PrimitiveType, ReflectionQuality,
    RenderEngine, RenderError, ScissorRect, ShadowQuality, SideMirrorSlot, SpotDynamicMover,
    SpotShadowCandidate, SpotShadowKey, SpotShadowUniforms, StageState, SubmitPassMask,
    TERRAIN_GRID_BOUNDS, TexAddress, UiRenderer, Vehicle3dDrawState, Vehicle3dLoadSpec,
    VehicleLampGeometry, VehicleLightRole, VehicleVisuals, Vertex3D,
    WeatherFrameOutput as RenderWeatherFrameOutput, WeatherLiveParams, WindParticlesLiveInput,
    WorldEmitterCamera, WorldVehicleRenderDesc, append_tree_shadow_quad,
    build_curved_cylinder_glass, build_light_aligned_view_state, build_perspective_proj,
    build_static_spot_shadow_candidate, build_storm_lightning_directional_light,
    build_vehicle_headlight_shadow_candidate, compute_chase_panel_local_offset,
    compute_hemisphere_ambient, compute_odometer_digits, env_probe_face_basis,
    eval_curved_cylinder_glass_vertices, frustum_intersects_aabb, frustum_intersects_sphere,
    map_scene_light, project_vehicle_shadow_quad, resolve_cab_dashboard_parts,
    resolve_chase_panel_parts, retail_cab_daylight_scale, retail_tree_shadow_spec,
    shadow_casters_to_visibility_frame,
};
use openkor_scene::{
    BoundingSphere, ClusterId, CompiledSceneFrame, DrawCompileOptions, DrawPacketKind,
    FrustumClipFlags, GlowConeMode, LayeredOverrides, NodeId, PortalViewState, SceneBatchGeometry,
    SceneCompareFunc, SceneGraph, SceneLightDesc, SceneLightType, SceneNodeKind, SceneOverrides,
    ScopedLightInstance, VisibilityCamera, VisibilityFrame, build_d3d_camera_matrices,
    collect_shadow_casters_with_room_bounds, collect_visible_interpolated_with_overrides,
    compile_fog_ambient, compile_procedural_tree_batch, compile_scene_draws_with_overrides,
    compile_scene_light, view_sphere_clip,
};
use openkor_ui::{
    LogicalCanvas, SideMirrorOverlay, UiColor, UiDrawList, UiImageRef, UiPackId, UiRect,
};
use openkor_vfs::Vfs;
use openkor_world::decals::SurfaceRecord;
use openkor_world::host::SceneQueryKind;
use openkor_world::ids::TruckCarId;
use openkor_world::mod_vehicles::ModVehicleEntry;
use openkor_world::native_host::NativeWorldHost;
use openkor_world::native_scene::NativeSceneAdapter;
use std::collections::{BTreeMap, BTreeSet};

use super::super::config::extract_camera_yaw;
use super::super::interp::{PrevCabState, PrevVehiclePose, beacon_angle_from_phase};
use super::super::windscreen::WindscreenRainState;
use super::{
    LiveWorldRenderer, VehicleRenderItem, build_vehicle_shadow_mesh_with_terrain,
    clip_headlight_ray_hit, compute_live_wheel_shadow_plane, parked_shadow_quad_vertices,
    project_world_to_screen_min_w, retail_side_mirror_rects, retail_top_mirror_rects,
    side_mirror_outward_offset,
};

/// Cached read-only retail `CABINES.B3D` cylinder measurements and curved rain-glass mesh (`DEV-050`/`DEV-051`).
#[derive(Debug, Clone)]
pub(in crate::live_game) struct CachedRetailCylinderInfo {
    /// Horizontal cylinder radius measured strictly over direct `VertexGroup` descendants of `cab_root`.
    pub cab_radius: f32,
    /// Lowest vertical coordinate `z` across cylinder-shell vertices (`hypot(x, y) >= cab_radius * 0.75`),
    /// or `0.0` when no cylinder vertices were found.
    pub cyl_z_min: f32,
    /// Measured `(left_wall_rad, right_wall_rad)` cylinder angular coverage minus a `3°` safety margin.
    pub safe_walls_rad: Option<(f32, f32)>,
    /// `{prefix}GlassSpace` transform node overridden before visibility/compile so degenerate
    /// zero-`front` matrices (Zil/Daf/Gazel) become invertible.
    pub glass_space_node: Option<NodeId>,
    /// Unnamed `kind=8` polygon child under `GlassKey`/`refer_GlassKey` whose batch geometry is swapped.
    pub glass_mesh_node: Option<NodeId>,
    /// Precomputed `32×8` curved cylinder rain-glass mesh at `cab_radius * 1.02`.
    pub curved_glass: Option<CurvedCylinderGlass>,
    /// `SceneNodeKind::Mesh` descendants of direct cylinder-shell `VertexGroup`s (`hypot(x, y) >= cab_radius * 0.75`).
    pub cylinder_mesh_nodes: BTreeSet<NodeId>,
    /// `SceneNodeKind::Mesh` nodes visited strictly before the first cylinder `VertexGroup` in
    /// forward DFS order (`*Rule`, needles, `RadarDetector`, dashboard lamps), used as painter's
    /// order fallback when all cylinder meshes are frustum-culled (`first_cyl == None`).
    pub front_mesh_nodes: BTreeSet<NodeId>,
    /// Lazily built 1° angular window transparency map from retail `CABINES.B3D`/`CABINES.RES`
    /// cutout tiles (built at most once per cabin).
    pub window_map: Option<openkor_render::CabinWindowMap>,
    /// Marks whether `window_map` has already been probed for this cached cabin.
    pub window_map_built: bool,
}

/// Shared headlight + dusk/night cabin backlight intensity (`0.0..=1.0`, `DEV-047`/`DEV-050`).
#[inline]
#[must_use]
pub(in crate::live_game) fn compute_cab_backlight_intensity(
    weather_hour: f64,
    headlight_mode: i32,
) -> f32 {
    if headlight_mode > 0 {
        1.0
    } else {
        let kf = retail_cab_daylight_scale(weather_hour) as f32;
        ((0.85 - kf) / 0.55).clamp(0.0, 1.0)
    }
}

/// Inspects a retail `*Cab` root node strictly read-only to measure its cylinder radius,
/// left/right horizontal wall angular span, cylinder/front mesh node sets, and curved `32×8`
/// rain-glass mesh (`DEV-050`/`DEV-051`).
#[must_use]
pub(in crate::live_game) fn inspect_retail_cylinder_cabin(
    graph: &SceneGraph,
    cab_root: NodeId,
) -> CachedRetailCylinderInfo {
    let mut stack = vec![cab_root];
    let mut visited = BTreeSet::new();
    let mut cyl_positions: Vec<[f32; 3]> = Vec::new();
    let mut direct_vgs: Vec<(NodeId, f32)> = Vec::new();
    let mut glass_link: Option<(NodeId, NodeId)> = None;

    while let Some(nid) = stack.pop() {
        if !visited.insert(nid) {
            continue;
        }
        let Some(node) = graph.node(nid) else {
            continue;
        };
        match &node.kind {
            SceneNodeKind::VertexGroup1 { vertices, .. }
            | SceneNodeKind::VertexGroup2 { vertices, .. } => {
                let mut vg_max_r = 0.0_f32;
                for v in vertices {
                    if v.pos[0].is_finite() && v.pos[1].is_finite() && v.pos[2].is_finite() {
                        cyl_positions.push(v.pos);
                        vg_max_r = vg_max_r.max(v.pos[0].hypot(v.pos[1]));
                    }
                }
                direct_vgs.push((nid, vg_max_r));
            }
            SceneNodeKind::Instance {
                transform_ref,
                transform_node,
                target_node,
                ..
            } => {
                // Do NOT descend into `Instance` targets (`*Capot` hoods at 3–4 m or `Glass`!),
                // matching `CabChan::InitCabSpaces` (`CabChan.cpp:282-296`). Record the
                // `*GlassSpace` link if this instance binds the windscreen glass.
                if glass_link.is_none()
                    && let (Some(sp), Some(tgt)) = (*transform_node, *target_node)
                {
                    let is_glass_space = transform_ref.to_ascii_lowercase().ends_with("glassspace")
                        || graph
                            .node(sp)
                            .is_some_and(|sn| sn.name.to_ascii_lowercase().ends_with("glassspace"));
                    if is_glass_space {
                        glass_link = Some((sp, tgt));
                    }
                }
                continue;
            }
            _ => {}
        }
        // Push children in reverse so iterative pop follows exact SceneGraph forward DFS order.
        for slot in node.slots.iter().rev() {
            for &child in slot.iter().rev() {
                stack.push(child);
            }
        }
    }

    let mut cab_radius = 0.0_f32;
    for p in &cyl_positions {
        cab_radius = cab_radius.max(p[0].hypot(p[1]));
    }

    let mut cylinder_vgs = BTreeSet::new();
    let mut cylinder_mesh_nodes = BTreeSet::new();
    if cab_radius > 0.25 {
        let min_r = cab_radius * 0.75;
        for (vg_id, vg_max_r) in &direct_vgs {
            if *vg_max_r >= min_r {
                cylinder_vgs.insert(*vg_id);
                let mut mstack = vec![*vg_id];
                let mut mvisited = BTreeSet::new();
                while let Some(mnid) = mstack.pop() {
                    if !mvisited.insert(mnid) {
                        continue;
                    }
                    let Some(mnode) = graph.node(mnid) else {
                        continue;
                    };
                    if matches!(mnode.kind, SceneNodeKind::Instance { .. }) {
                        continue;
                    }
                    if matches!(mnode.kind, SceneNodeKind::Mesh { .. }) {
                        cylinder_mesh_nodes.insert(mnid);
                    }
                    for slot in mnode.slots.iter().rev() {
                        for &child in slot.iter().rev() {
                            mstack.push(child);
                        }
                    }
                }
            }
        }
    }

    // Collect every `Mesh` node visited strictly before the first cylinder `VertexGroup` in
    // forward DFS order (following `Instance::target_node` for front instruments/wheel/radar).
    let mut front_mesh_nodes = BTreeSet::new();
    if !cylinder_vgs.is_empty() {
        let mut fstack = vec![cab_root];
        let mut fvisited = BTreeSet::new();
        while let Some(fnid) = fstack.pop() {
            if cylinder_vgs.contains(&fnid) {
                break;
            }
            if !fvisited.insert(fnid) {
                continue;
            }
            let Some(fnode) = graph.node(fnid) else {
                continue;
            };
            if matches!(fnode.kind, SceneNodeKind::Mesh { .. })
                && !cylinder_mesh_nodes.contains(&fnid)
            {
                front_mesh_nodes.insert(fnid);
            }
            for slot in fnode.slots.iter().rev() {
                for &child in slot.iter().rev() {
                    fstack.push(child);
                }
            }
            if let SceneNodeKind::Instance {
                target_node: Some(tgt),
                ..
            } = fnode.kind
            {
                fstack.push(tgt);
            }
        }
    }

    let mut cyl_z_min = f32::INFINITY;
    let safe_walls_rad = if cab_radius > 0.25 {
        let min_r = cab_radius * 0.75;
        let mut max_left = 0.0_f32;
        let mut max_right = 0.0_f32;
        for p in &cyl_positions {
            if p[0].hypot(p[1]) >= min_r {
                cyl_z_min = cyl_z_min.min(p[2]);
                let left_ang = (-p[0]).atan2(p[1]);
                let right_ang = p[0].atan2(p[1]);
                if left_ang > max_left {
                    max_left = left_ang;
                }
                if right_ang > max_right {
                    max_right = right_ang;
                }
            }
        }
        let margin = 3.0_f32.to_radians();
        if max_left > 1.0 && max_right > 1.0 {
            Some((
                (max_left - margin).clamp(80.0_f32.to_radians(), 150.0_f32.to_radians()),
                (max_right - margin).clamp(80.0_f32.to_radians(), 150.0_f32.to_radians()),
            ))
        } else {
            None
        }
    } else {
        None
    };
    let cyl_z_min = if cyl_z_min.is_finite() {
        cyl_z_min
    } else {
        0.0
    };

    let mut glass_space_node = None;
    let mut glass_mesh_node = None;
    let mut curved_glass = None;

    if cab_radius > 0.05
        && let Some((sp_id, tgt_id)) = glass_link
        && let Some(glass_to_cab) = graph.node_local_matrix(sp_id)
    {
        // Locate the 4-vertex `VertexGroup` and its unnamed `Mesh` child under `Glass*`.
        let mut gstack = vec![tgt_id];
        let mut gvisited = BTreeSet::new();
        let mut quad_verts: Option<[(Vec3, [f32; 2]); 4]> = None;
        let mut found_mesh: Option<NodeId> = None;
        while let Some(gnid) = gstack.pop() {
            if !gvisited.insert(gnid) {
                continue;
            }
            let Some(gnode) = graph.node(gnid) else {
                continue;
            };
            match &gnode.kind {
                SceneNodeKind::VertexGroup1 { vertices, .. }
                | SceneNodeKind::VertexGroup2 { vertices, .. }
                    if vertices.len() == 4 && quad_verts.is_none() =>
                {
                    quad_verts = Some([
                        (
                            Vec3::new(vertices[0].pos[0], vertices[0].pos[1], vertices[0].pos[2]),
                            vertices[0].uv,
                        ),
                        (
                            Vec3::new(vertices[1].pos[0], vertices[1].pos[1], vertices[1].pos[2]),
                            vertices[1].uv,
                        ),
                        (
                            Vec3::new(vertices[2].pos[0], vertices[2].pos[1], vertices[2].pos[2]),
                            vertices[2].uv,
                        ),
                        (
                            Vec3::new(vertices[3].pos[0], vertices[3].pos[1], vertices[3].pos[2]),
                            vertices[3].uv,
                        ),
                    ]);
                }
                SceneNodeKind::Mesh { .. } if found_mesh.is_none() => {
                    found_mesh = Some(gnid);
                }
                _ => {}
            }
            for slot in &gnode.slots {
                for &child in slot {
                    gstack.push(child);
                }
            }
        }
        if let (Some(qv), Some(mesh_id)) = (quad_verts, found_mesh)
            && let Some(cg) = build_curved_cylinder_glass(qv, glass_to_cab, cab_radius)
        {
            glass_space_node = Some(sp_id);
            glass_mesh_node = Some(mesh_id);
            curved_glass = Some(cg);
        }
    }

    CachedRetailCylinderInfo {
        cab_radius,
        cyl_z_min,
        safe_walls_rad,
        glass_space_node,
        glass_mesh_node,
        curved_glass,
        cylinder_mesh_nodes,
        front_mesh_nodes,
        window_map: None,
        window_map_built: false,
    }
}

/// Builds a 1° angular window transparency map (`CabinWindowMap`) once for a retail `*Cab` root
/// by rasterizing its direct cylinder-shell `VertexGroup` triangles against decoded cutout masks
/// from `SceneAssetBank` (strictly read-only over `&SceneGraph`).
#[must_use]
pub(in crate::live_game) fn build_retail_cabin_window_map(
    graph: &SceneGraph,
    cab_root: NodeId,
    cab_radius: f32,
    assets: &openkor_render::SceneAssetBank,
    vfs: Option<&dyn Vfs>,
) -> Option<openkor_render::CabinWindowMap> {
    if !(cab_radius.is_finite() && cab_radius > 0.25) {
        return None;
    }
    type CutoutMask = (u32, u32, Vec<bool>);
    let min_r = cab_radius * 0.75;
    let mut map = openkor_render::CabinWindowMap::new_clear();
    let mut cyl_min_yaw = f32::INFINITY;
    let mut cyl_max_yaw = f32::NEG_INFINITY;
    let mut cyl_min_pitch = f32::INFINITY;
    let mut cyl_max_pitch = f32::NEG_INFINITY;
    let mut mask_cache: BTreeMap<(ClusterId, usize), Option<CutoutMask>> = BTreeMap::new();

    // Find every direct cylinder-shell VertexGroup under `cab_root` (never crossing `Instance`).
    let mut stack = vec![cab_root];
    let mut visited = BTreeSet::new();
    let mut cyl_vgs: Vec<NodeId> = Vec::new();
    while let Some(nid) = stack.pop() {
        if !visited.insert(nid) {
            continue;
        }
        let Some(node) = graph.node(nid) else {
            continue;
        };
        match &node.kind {
            SceneNodeKind::VertexGroup1 { vertices, .. }
            | SceneNodeKind::VertexGroup2 { vertices, .. } => {
                let vg_max_r = vertices
                    .iter()
                    .filter(|v| v.pos[0].is_finite() && v.pos[1].is_finite())
                    .map(|v| v.pos[0].hypot(v.pos[1]))
                    .fold(0.0_f32, f32::max);
                if vg_max_r >= min_r {
                    cyl_vgs.push(nid);
                }
            }
            SceneNodeKind::Instance { .. } => continue,
            _ => {}
        }
        for slot in node.slots.iter().rev() {
            for &child in slot.iter().rev() {
                stack.push(child);
            }
        }
    }

    for vg_id in cyl_vgs {
        let Some(vg_node) = graph.node(vg_id) else {
            continue;
        };
        let (SceneNodeKind::VertexGroup1 { vertices, .. }
        | SceneNodeKind::VertexGroup2 { vertices, .. }) = &vg_node.kind
        else {
            continue;
        };
        let mut mstack = vec![vg_id];
        let mut mvisited = BTreeSet::new();
        while let Some(mnid) = mstack.pop() {
            if !mvisited.insert(mnid) {
                continue;
            }
            let Some(mnode) = graph.node(mnid) else {
                continue;
            };
            if mnid != vg_id
                && matches!(
                    mnode.kind,
                    SceneNodeKind::Instance { .. }
                        | SceneNodeKind::VertexGroup1 { .. }
                        | SceneNodeKind::VertexGroup2 { .. }
                )
            {
                continue;
            }
            if let SceneNodeKind::Mesh {
                mat_idx: mesh_mat_idx,
                faces,
                ..
            } = &mnode.kind
            {
                let cluster = mnode.cluster;
                let mut raster_tri = |mat_raw: i32,
                                      p0: [f32; 3],
                                      uv0: [f32; 2],
                                      p1: [f32; 3],
                                      uv1: [f32; 2],
                                      p2: [f32; 3],
                                      uv2: [f32; 2]| {
                    if p0[0].hypot(p0[1]) < min_r
                        || p1[0].hypot(p1[1]) < min_r
                        || p2[0].hypot(p2[1]) < min_r
                    {
                        return;
                    }
                    for p in [p0, p1, p2] {
                        let horiz = p[0].hypot(p[1]);
                        if horiz > 1e-4 && p[2].is_finite() {
                            let y_deg = p[0].atan2(p[1]).to_degrees();
                            let p_deg = p[2].atan2(horiz).to_degrees();
                            cyl_min_yaw = cyl_min_yaw.min(y_deg);
                            cyl_max_yaw = cyl_max_yaw.max(y_deg);
                            cyl_min_pitch = cyl_min_pitch.min(p_deg);
                            cyl_max_pitch = cyl_max_pitch.max(p_deg);
                        }
                    }
                    let eff_mat = if mat_raw >= 0 { mat_raw } else { *mesh_mat_idx };
                    let mask_opt = if let Ok(midx) = usize::try_from(eff_mat) {
                        mask_cache
                            .entry((cluster, midx))
                            .or_insert_with(|| {
                                let spec = &graph.cluster(cluster)?.materials.get(midx)?.spec;
                                assets.decode_material_cutout_mask(cluster, spec, vfs)
                            })
                            .as_ref()
                    } else {
                        None
                    };
                    if let Some((tw, th, mask)) = mask_opt {
                        map.rasterize_cylinder_triangle(
                            p0,
                            uv0,
                            p1,
                            uv1,
                            p2,
                            uv2,
                            *tw,
                            *th,
                            Some(mask.as_slice()),
                        );
                    } else {
                        map.rasterize_cylinder_triangle(p0, uv0, p1, uv1, p2, uv2, 0, 0, None);
                    }
                };
                match faces {
                    openkor_formats::b3d::B3dMeshFaces::Polygons(polys) => {
                        for poly in polys {
                            if poly.vertices.len() < 3 {
                                continue;
                            }
                            let is_strip = (poly.flags & 128) != 0;
                            let tri_count = poly.vertices.len() - 2;
                            for i in 0..tri_count {
                                let (a, b, c) = if is_strip {
                                    if (i & 1) == 0 {
                                        (i, i + 1, i + 2)
                                    } else {
                                        (i + 1, i, i + 2)
                                    }
                                } else {
                                    (0, i + 1, i + 2)
                                };
                                let (fv0, fv1, fv2) =
                                    (&poly.vertices[a], &poly.vertices[b], &poly.vertices[c]);
                                let (Some(v0), Some(v1), Some(v2)) = (
                                    vertices.get(fv0.index as usize),
                                    vertices.get(fv1.index as usize),
                                    vertices.get(fv2.index as usize),
                                ) else {
                                    continue;
                                };
                                let uv0 = fv0.uvs.first().copied().unwrap_or(v0.uv);
                                let uv1 = fv1.uvs.first().copied().unwrap_or(v1.uv);
                                let uv2 = fv2.uvs.first().copied().unwrap_or(v2.uv);
                                raster_tri(poly.aux_idx, v0.pos, uv0, v1.pos, uv1, v2.pos, uv2);
                            }
                        }
                    }
                    openkor_formats::b3d::B3dMeshFaces::Triangles(tris) => {
                        for tri in tris {
                            let (Ok(i0), Ok(i1), Ok(i2)) = (
                                usize::try_from(tri.indices[0]),
                                usize::try_from(tri.indices[1]),
                                usize::try_from(tri.indices[2]),
                            ) else {
                                continue;
                            };
                            let (Some(v0), Some(v1), Some(v2)) =
                                (vertices.get(i0), vertices.get(i1), vertices.get(i2))
                            else {
                                continue;
                            };
                            raster_tri(*mesh_mat_idx, v0.pos, v0.uv, v1.pos, v1.uv, v2.pos, v2.uv);
                        }
                    }
                }
            }
            for slot in mnode.slots.iter().rev() {
                for &child in slot.iter().rev() {
                    mstack.push(child);
                }
            }
        }
    }

    if !(cyl_min_yaw < cyl_max_yaw && cyl_min_pitch < cyl_max_pitch) {
        return None;
    }
    map.clip_to_bounds(cyl_min_yaw, cyl_max_yaw, cyl_min_pitch, cyl_max_pitch);
    map.has_windows().then_some(map)
}

/// `ForwardHemi` lighting inputs shared by `.glb` and retail `CABINES.B3D` cabins.
struct CabForwardHemiLighting {
    sky_ambient: [f32; 4],
    ground_ambient: [f32; 4],
    hemi_up: [f32; 3],
    directional_lights: Vec<LightDesc>,
    local_lights: Vec<LightDesc>,
}

/// Builds `ForwardHemi` sky/ground ambient, cab-local directional lights, and cab-local point/spot
/// lights shared by both `.glb` and retail `CABINES.B3D` cabins (`DEV-047`/`DEV-050`), working
/// seamlessly under Clustered presets AND `Custom` presets with `clustered_lighting = false`.
fn build_cab_forward_hemi_lighting(
    ctx: &RenderFrameCtx<'_>,
    cab: &CabRenderInfo,
    clustered: Option<(&ClusteredFrameLights, &[LightDesc])>,
    kf: f32,
) -> CabForwardHemiLighting {
    let hemi_up_raw = Vec3::new(0.0, 0.0, 1.0).transform_dir(&cab.truck_inv_rot);
    let hemi_up_v = if hemi_up_raw.length_sq() > 1e-6 {
        hemi_up_raw.normalized()
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    let (sky_cab, gnd_cab, cab_dirs, cab_locals) = if let Some((cl, main_scene_lamps)) = clustered {
        let mut dirs: Vec<LightDesc> = Vec::with_capacity(cl.directional_lights.len());
        for &(mut dl) in &cl.directional_lights {
            let d_local = Vec3::new(dl.direction[0], dl.direction[1], dl.direction[2])
                .transform_dir(&cab.truck_inv_rot);
            if d_local.length_sq() > 1e-6 {
                let dn = d_local.normalized();
                dl.direction = [dn.x, dn.y, dn.z];
            }
            dirs.push(dl);
        }
        let mut locals = select_top_cab_local_lights(
            cl.cab_dynamic_lights.iter().chain(main_scene_lamps.iter()),
            cab.player_world_pos,
        );
        for l in &mut locals {
            let pw = Vec3::new(l.position[0], l.position[1], l.position[2]);
            let pc = pw.transform_point(&cab.truck_inv_rot) - cab.cam_origin;
            l.position = [pc.x, pc.y, pc.z];
            if l.kind == LightType::Spot {
                let dw = Vec3::new(l.direction[0], l.direction[1], l.direction[2]);
                let dc = dw.transform_dir(&cab.truck_inv_rot);
                if dc.length_sq() > 1e-6 {
                    let dn = dc.normalized();
                    l.direction = [dn.x, dn.y, dn.z];
                }
            }
            l.shadow_slot = -1;
            l.shadow_strength = 0.0;
        }
        let sky = [
            (cl.sky_ambient[0] * 0.72 + kf * 0.28)
                .max(kf * 0.45)
                .clamp(0.0, 1.0),
            (cl.sky_ambient[1] * 0.72 + kf * 0.28)
                .max(kf * 0.45)
                .clamp(0.0, 1.0),
            (cl.sky_ambient[2] * 0.72 + kf * 0.28)
                .max(kf * 0.45)
                .clamp(0.0, 1.0),
            1.0,
        ];
        let gnd = [
            (cl.ground_ambient[0] * 0.65 + kf * 0.22)
                .max(kf * 0.30)
                .clamp(0.0, 1.0),
            (cl.ground_ambient[1] * 0.65 + kf * 0.22)
                .max(kf * 0.30)
                .clamp(0.0, 1.0),
            (cl.ground_ambient[2] * 0.65 + kf * 0.22)
                .max(kf * 0.30)
                .clamp(0.0, 1.0),
            1.0,
        ];
        (sky, gnd, dirs, locals)
    } else {
        let (sa, ga) = compute_hemisphere_ambient(
            ctx.live_weather.sky_amb_rgb,
            ctx.live_weather.env_amb_rgb,
            ctx.live_weather.is_night,
            ctx.live_weather.lightning_flash,
        );
        let mut dl = map_scene_light(&ctx.weather_out.directional_light);
        let d_local = Vec3::new(dl.direction[0], dl.direction[1], dl.direction[2])
            .transform_dir(&cab.truck_inv_rot);
        if d_local.length_sq() > 1e-6 {
            let dn = d_local.normalized();
            dl.direction = [dn.x, dn.y, dn.z];
        }
        let sky = [
            (sa[0] * 0.72 + kf * 0.28).max(kf * 0.45).clamp(0.0, 1.0),
            (sa[1] * 0.72 + kf * 0.28).max(kf * 0.45).clamp(0.0, 1.0),
            (sa[2] * 0.72 + kf * 0.28).max(kf * 0.45).clamp(0.0, 1.0),
            1.0,
        ];
        let gnd = [
            (ga[0] * 0.65 + kf * 0.22).max(kf * 0.30).clamp(0.0, 1.0),
            (ga[1] * 0.65 + kf * 0.22).max(kf * 0.30).clamp(0.0, 1.0),
            (ga[2] * 0.65 + kf * 0.22).max(kf * 0.30).clamp(0.0, 1.0),
            1.0,
        ];
        (sky, gnd, vec![dl], Vec::new())
    };
    CabForwardHemiLighting {
        sky_ambient: sky_cab,
        ground_ambient: gnd_cab,
        hemi_up: [hemi_up_v.x, hemi_up_v.y, hemi_up_v.z],
        directional_lights: cab_dirs,
        local_lights: cab_locals,
    }
}

pub(super) struct VehicleSnapshotResult {
    pub(super) player_car: Option<TruckCarId>,
    player_hitch_partner: Option<TruckCarId>,
    pub(super) items: Vec<VehicleRenderItem>,
    pub(super) player_interp_world: Option<Mat3x4>,
}

/// Single-compiled visible live vehicle reused across Desktop Prepass (Pass 3), Main Opaque
/// (Pass 5), and PostSsr1x (Pass 7) without triple CPU scene compilation (Deviation DEV-038).
pub(super) struct CompiledLiveVehicle {
    pub(super) item_idx: usize,
    pub(super) compiled: CompiledWorldVehicle,
}

pub(super) struct CabRenderInfo {
    pub(super) cab_root: NodeId,
    rule_node: Option<NodeId>,
    tacho_node: Option<NodeId>,
    speed_node: Option<NodeId>,
    fuel_node: Option<NodeId>,
    tacho_ang: f32,
    speed_ang: f32,
    fuel_ang: f32,
    speed_norm: f32,
    tacho_norm: f32,
    fuel_norm: f32,
    damage_fc_node: Option<NodeId>,
    rd_key_node: Option<NodeId>,
    rd_lamp_node: Option<NodeId>,
    radar_active: bool,
    radar_signal: f32,
    steer_pedal: f32,
    interp_wiper_rot_y: f32,
    damage_fc_slot: i32,
    cab_sub_model: i32,
    cab_view_mat: Mat3x4,
    truck_inv_rot: Mat3x4,
    cam_origin: Vec3,
    player_world_pos: Vec3,
    weather_hour: f64,
    has_trailer: bool,
    ignition_on: bool,
    headlight_mode: i32,
    extra_lights_on: bool,
    brakes_on: bool,
    reversing: bool,
    abs_installed: bool,
    nitro_installed: bool,
    nitro_active: bool,
    armor_installed: bool,
    engine_upgraded: bool,
    damage_high: bool,
    throttle_norm: f32,
    brake_norm: f32,
    clutch_norm: f32,
    wear_norm: f32,
    player_car: TruckCarId,
}

/// Shared per-frame lighting bundle for Clustered Forward+ main, mirror, and 3D cabin views
/// (Deviation DEV-034).
pub(super) struct ClusteredFrameLights {
    pub(super) sky_ambient: [f32; 4],
    pub(super) ground_ambient: [f32; 4],
    pub(super) directional_lights: Vec<LightDesc>,
    /// Dynamic world local lights (fader, FX flashes, pump fires, vehicle lights).
    pub(super) dynamic_lights: Vec<LightDesc>,
    /// Origin label parallel to `dynamic_lights` for Tab 5 Light Inspector.
    pub(super) dynamic_origins: Vec<&'static str>,
    /// Parallel spotlight shadow key per `dynamic_lights` entry (`Some` for forward vehicle headlights).
    pub(super) dynamic_shadow_keys: Vec<Option<SpotShadowKey>>,
    /// Merged virtual headlight shadow projector candidates (1 per vehicle with active headlights).
    pub(super) spot_candidates: Vec<SpotShadowCandidate>,
    /// Active `SpotShadowKey -> (slot, strength)` assignments from this frame's spot shadow plan.
    pub(super) spot_assignments: BTreeMap<SpotShadowKey, (i32, f32)>,
    /// Same dynamic local lights excluding the player's own forward headlights (for `Pass 5.5` cab).
    pub(super) cab_dynamic_lights: Vec<LightDesc>,
    /// Non-map cluster IDs (`COMMON`, `TRUCKS`, etc.) excluded as outer roots during frustum lamp scans.
    pub(super) exclude_clusters: Vec<ClusterId>,
}

pub(super) struct PlayerCabSnapshot {
    pub(super) interp_gauges: Option<(f32, f32, f32, f32, f32, f32)>,
    pub(super) cab_info: Option<CabRenderInfo>,
}

pub(super) struct PlayerMirrorGeom {
    passenger: bool,
    /// `true` for passenger cars; `false` for trucks and `category == 0` vehicles sharing a
    /// truck donor cabin (e.g. `BUS` -> `Mercedes`, `GAZELLE` -> `Gazel`/`SOBOL`).
    side_mirror_passenger: bool,
    bbox_width_m: f32,
    p0: Vec3,
    p2: Vec3,
    delta: Vec3,
    cam_origin: Vec3,
    player_visual_world: Mat3x4,
    outward_x: f32,
    neck_left_deg: f32,
    neck_right_deg: f32,
}

/// Per-mirror viewport & camera geometry passed into `LiveWorldRenderer::render_mirror_subview`.
pub(super) struct MirrorSubviewSpec {
    pub(super) mirror_forward_world: Mat3x4,
    pub(super) mirror_rect: ScissorRect,
    pub(super) unclipped_glass: Option<UiRect>,
    pub(super) unclipped_fov_w: f32,
    pub(super) hide_player: bool,
    pub(super) use_forward_hemi: bool,
}

/// Immutable per-frame context shared across `LiveWorldRenderer::render_inner` passes.
pub(super) struct RenderFrameCtx<'a> {
    /// Scaled internal 3D HDR dimensions (`engine.hdr_size()`).
    pub(super) w: u32,
    pub(super) h: u32,
    /// Native output/HUD/LDR dimensions (`engine.scene_size()`).
    pub(super) native_w: u32,
    pub(super) native_h: u32,
    pub(super) xpyr: f32,
    pub(super) eff_alpha: f32,
    pub(super) in_free_cam: bool,
    pub(super) cam_pos: Vec3,
    pub(super) cam_yaw: f32,
    pub(super) proj_mat: Mat3x4,
    pub(super) frame_time: f64,
    pub(super) common_cluster: Option<ClusterId>,
    pub(super) fx_q: EffectsQualityTable,
    pub(super) weather_wave: f32,
    pub(super) under_roof: bool,
    pub(super) rain_wind_y: f32,
    pub(super) csm_strength: f32,
    pub(super) live_weather: &'a WeatherLiveParams,
    pub(super) weather_out: &'a RenderWeatherFrameOutput,
    pub(super) base_overrides: &'a SceneOverrides,
    pub(super) observer_node_and_mat: Option<(NodeId, Mat3x4)>,
    pub(super) main_cam: &'a VisibilityCamera,
    pub(super) params: FrameRenderParams,
    pub(super) compile_opts: &'a DrawCompileOptions,
    pub(super) vfs: &'a dyn Vfs,
}

/// Borrowed world state shared by side and top rear-view mirror subview passes.
pub(super) struct MirrorPassCtx<'a> {
    pub(super) mirror_root: NodeId,
    pub(super) extra_lights: &'a [SceneLightDesc],
    pub(super) clustered: Option<&'a ClusteredFrameLights>,
    pub(super) frame_precip_in: Option<&'a PrecipitationLiveInput>,
    pub(super) all_seen_rooms: &'a BTreeSet<NodeId>,
    pub(super) vehicle_items: &'a [VehicleRenderItem],
    pub(super) player_mirror: Option<&'a PlayerMirrorGeom>,
}

impl LiveWorldRenderer {
    /// Phase 3: Snapshot all active `TruckCarId` vehicles (exact visual origin `mat692 * mat500`,
    /// body-local `wheel_mats_9652`, cab rock, lights, and `hidden_flag_9616`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn snapshot_live_vehicles(
        &mut self,
        host: &NativeWorldHost,
        dt_f32: f32,
        eff_alpha: f32,
        cam_pos: Vec3,
        live_weather: &WeatherLiveParams,
        fx_q: EffectsQualityTable,
        csm_strength: f32,
    ) -> VehicleSnapshotResult {
        let player_car = host
            .world
            .core
            .player_view
            .validated_player_car(&host.world.core.vehicles);
        let player_hitch_partner = player_car
            .and_then(|c| host.world.core.vehicles.get(c))
            .and_then(|v| v.hitch_partner);
        let active_cars: Vec<_> = host.world.core.vehicles.iter_active().collect();
        let mut vehicle_items: Vec<VehicleRenderItem> = Vec::with_capacity(active_cars.len());
        let mut player_interp_world: Option<Mat3x4> = None;

        for car_id in active_cars {
            let Some(v) = host.world.core.vehicles.get(car_id) else {
                continue;
            };
            let Some(body) = host.world.core.fleet.get(v.body) else {
                continue;
            };
            let Some(ds) = host.world.vehicle_draw_snapshot(car_id, dt_f32) else {
                continue;
            };
            let mover_nodes = host.env.scene.mover_nodes(v.body);
            let inst_node = mover_nodes.map(|(inst, _)| inst);
            let is_copter = ds.i9548 == 5;
            // Police helicopters (`i9548 == 5`) carry `car_type == 0` (`Gazelle`), while their
            // `MovingBody` scene instance targets the real `"k50"` helicopter model node.
            let body_node_opt = if is_copter {
                mover_nodes
                    .and_then(|(_, model)| model)
                    .or_else(|| host.env.car_body_node(ds.car_type))
            } else {
                host.env
                    .car_body_node(ds.car_type)
                    .or_else(|| mover_nodes.and_then(|(_, model)| model))
            };
            let Some(body_node) = body_node_opt else {
                continue;
            };

            let model_idx = self.vehicles.find_model_index_by_root(body_node);
            let rec_opt = usize::try_from(ds.car_type)
                .ok()
                .and_then(|tidx| host.world.core.catalog.types.get(tidx));
            if !is_copter
                && !self.car_parts_cache.contains_key(&ds.car_type)
                && let Some(rec) = rec_opt
            {
                let parts = VehicleVisuals::resolve_car_parts(
                    &host.env.scene.graph,
                    &rec.type_name,
                    &rec.name_698166,
                    body_node,
                );
                self.car_parts_cache.insert(ds.car_type, parts);
            }

            // Retail visual origin (`Car_Draw`, `vehicle.cpp:1233`): `mat692 * mat500`, blended
            // from start-of-tick `prev` to live `curr` via `InterpPoseCache`.
            // Retail light flags (`vehicle.cpp:832-861`, `world_objects.cpp:4193-4207`):
            // `sync_flags_20920` = headlights (`0`=off, `1`=low, `2`=high),
            // `sync_light_20856` = brake lights, `sync_light_20860` = reverse lights.
            let raw_visual_world_mat = body.item.mat692.mul_mat(&body.item.mat500);
            let wheel_count = usize::try_from(ds.wheel_count).unwrap_or(0).min(8);
            let (visual_world_mat, wheel_mats, rock_x, rock_y, siren_phase) =
                self.interp.interpolate_vehicle(
                    car_id,
                    PrevVehiclePose {
                        car_type: ds.car_type,
                        hidden: ds.hidden_flag_9616 != 0,
                        visual_world_mat: raw_visual_world_mat,
                        wheel_count,
                        wheel_mats: ds.wheel_mats,
                        rock_x: ds.rock_x,
                        rock_y: ds.rock_y,
                        siren_phase: ds.siren_phase,
                    },
                    eff_alpha,
                );
            let beacon_angle = if ds.siren_active != 0 && self.interp.valid && eff_alpha < 1.0 {
                beacon_angle_from_phase(siren_phase)
            } else {
                ds.beacon_angle
            };
            let is_player = player_car == Some(car_id);
            if is_player {
                player_interp_world = Some(visual_world_mat);
            }
            let is_player_trailer = player_hitch_partner == Some(car_id);
            let is_trailer = v.kind == openkor_world::vehicle::VehicleKind::Trailer;
            let headlight_mode = if is_copter || is_trailer {
                0
            } else if is_player {
                ds.sync_flags_20920.clamp(0, 2)
            } else if ds.sync_flags_20920 != 0 {
                ds.sync_flags_20920.clamp(1, 2)
            } else if ds.sync_lights_night != 0 || live_weather.is_night {
                1
            } else {
                0
            };
            let headlights_on = headlight_mode > 0;
            let brakes_on = ds.sync_light_20856 != 0;
            // Match retail `Car_SetFlag9616` in Cab view (`camera_mode_1400 == 0`): hide the
            // exterior player truck mesh while rendering the 3D interior cab (`COMMON/CABINES.B3D`).
            let hidden_in_retail_cam = ds.hidden_flag_9616 != 0
                || (is_player && host.world.core.player_view.camera_mode_1400 == 0);

            // Retail headlight geometry & damage (`vehicle.cpp:823-832, 1908-1959`).
            let left_hl_intact = ds.damage_steps[1] == 0 && ds.damage_steps[2] == 0;
            let right_hl_intact = ds.damage_steps[1] == 0 && ds.damage_steps[3] == 0;
            let mut lamps = (!is_copter && !is_trailer)
                .then(|| {
                    rec_opt.map(|rec| VehicleLampGeometry {
                        headlight_left: Vec3::new(
                            rec.cam_lamp_vecs_1856[5][0],
                            rec.cam_lamp_vecs_1856[5][1],
                            rec.cam_lamp_vecs_1856[5][2],
                        ),
                        headlight_right: Vec3::new(
                            rec.cam_lamp_vecs_1856[6][0],
                            rec.cam_lamp_vecs_1856[6][1],
                            rec.cam_lamp_vecs_1856[6][2],
                        ),
                        headlight_size: rec.tail_params_2404[0],
                        headlight_mode,
                        left_headlight_intact: left_hl_intact,
                        right_headlight_intact: right_hl_intact,
                        is_player,
                    })
                })
                .flatten();

            // Ground-projected shadow plane: use average touching wheel contacts only for live
            // physics vehicles (`in_mode_10924 == 1`, rejecting stale wheel contacts from rail
            // transitions or distant spawns), otherwise run a read-only downward road raycast so
            // rail-mode AI traffic and rolled-over/airborne vehicles project directly onto local
            // asphalt instead of onto a stale distant plane.
            let shadow_ground_plane = if !is_copter {
                let car_pos = Vec3::new(
                    visual_world_mat.m[9],
                    visual_world_mat.m[10],
                    visual_world_mat.m[11],
                );
                let upright = visual_world_mat.m[8] > 0.65;
                let wheel_plane = if upright
                    && v.in_mode_10924 == 1
                    && wheel_count > 0
                    && let Some(cab_id) = v.cab
                    && let Some(cab) = host.world.core.cabs.get(cab_id)
                {
                    compute_live_wheel_shadow_plane(
                        car_pos,
                        &cab.wheels.saved_wheels[..wheel_count],
                    )
                } else {
                    None
                };
                wheel_plane.or_else(|| {
                    let from = Vec3::new(car_pos.x, car_pos.y, car_pos.z + 2.5);
                    let to = Vec3::new(car_pos.x, car_pos.y, car_pos.z - 8.0);
                    let mut hit = host.env.scene.query_scene(
                        SceneQueryKind::WheelGroundParts2,
                        Some(v.body),
                        body.item.room,
                        from,
                        to,
                        0.0,
                    );
                    if hit.is_none()
                        && !host.env.scene.camera_room.is_null()
                        && host.env.scene.camera_room != body.item.room
                    {
                        hit = host.env.scene.query_scene(
                            SceneQueryKind::WheelGroundParts2,
                            Some(v.body),
                            host.env.scene.camera_room,
                            from,
                            to,
                            0.0,
                        );
                    }
                    hit.filter(|h| {
                        h.normal.z > 0.25
                            && h.point.z.is_finite()
                            && (h.point.z - car_pos.z).abs() < 8.5
                    })
                    .map(|h| (h.point, h.normal.normalized()))
                })
            } else {
                None
            };

            // Retail light + damage + police siren/beacon + cargo/hitch switch overrides
            // (`Vehicle_SetLightSwitches`, `Car_Draw`, `Car_Lamps`, `MoverShell_ApplyDamageSwitches`).
            let mut switch_overrides: Vec<(NodeId, i32)> = Vec::new();
            let mut hidden_overrides: Vec<(NodeId, bool)> = Vec::new();
            let mut matrix_overrides: Vec<(NodeId, Mat3x4)> = Vec::new();
            let mut rear_siren_lamps: Vec<(Vec3, Vec3, f32, bool)> = Vec::new();
            let mut stop_lamp_locals: [Option<Vec3>; 2] = [None, None];
            let mut rev_lamp_locals: [Option<Vec3>; 2] = [None, None];
            let mut shadow_mesh_verts: Vec<Vertex3D> = Vec::new();
            if !is_copter {
                let dark = (ds.sync_flags_20900 & 0x80) == 0;
                let left_rear_ok = dark || ds.damage_steps[7] == 0;
                let right_rear_ok = dark || ds.damage_steps[6] == 0;
                let brake_idle = if ds.sync_lights_night != 0 { 2 } else { 0 };
                let stop_l_slot = if left_rear_ok && ds.sync_light_20856 != 0 {
                    1
                } else {
                    brake_idle
                };
                let stop_r_slot = if right_rear_ok && ds.sync_light_20856 != 0 {
                    1
                } else {
                    brake_idle
                };
                let back_l_slot = i32::from(left_rear_ok && ds.sync_light_20860 != 0);
                let back_r_slot = i32::from(right_rear_ok && ds.sync_light_20860 != 0);
                let night_slot = i32::from(ds.sync_lights_night != 0);
                let head_slot = i32::from(headlights_on || ds.sync_lights_night != 0);

                if let Some(parts) = self.car_parts_cache.get(&ds.car_type) {
                    for &sid in &parts.stop_l {
                        switch_overrides.push((sid, stop_l_slot));
                    }
                    for &sid in &parts.stop_r {
                        switch_overrides.push((sid, stop_r_slot));
                    }
                    for &sid in &parts.back_l {
                        switch_overrides.push((sid, back_l_slot));
                    }
                    for &sid in &parts.back_r {
                        switch_overrides.push((sid, back_r_slot));
                    }
                    for sid in parts.extra_lamps.into_iter().flatten() {
                        switch_overrides.push((sid, night_slot));
                    }
                    if let Some(sid) = parts.headlight_key {
                        switch_overrides.push((sid, head_slot));
                    }
                    if let Some(sid) = parts.sizelight_key {
                        switch_overrides.push((sid, head_slot));
                    }
                    if let Some(sid) = parts.glow_fl {
                        switch_overrides
                            .push((sid, i32::from(headlights_on && ds.damage_steps[3] == 0)));
                    }
                    if let Some(sid) = parts.glow_fr {
                        switch_overrides
                            .push((sid, i32::from(headlights_on && ds.damage_steps[2] == 0)));
                    }
                    if let Some(sid) = parts.test_key {
                        switch_overrides.push((sid, 0));
                    }
                    // Police cruiser siren flasher (`CopSirenKey` / `CopLightKey`) + rotating beacons.
                    // Gate strictly on `ds.siren_active != 0` (matching retail `Car_Draw` / `Car_AfterPhysics`)
                    // and render the 6 pulsing `CopGlowRed`/`CopGlowBlue` flares via `render_police_siren_glows`
                    // rather than floating static glare stars above the roof lightbar.
                    let siren_on = ds.siren_active != 0;
                    if let Some(sid) = parts.siren_switch {
                        switch_overrides.push((sid, i32::from(siren_on)));
                    }
                    if let Some(sid) = parts.siren_lamp {
                        let slot = if siren_on {
                            let mut g = (siren_phase * 0.954_929_65 + 1.0) as i32;
                            if g >= 7 {
                                g = 1;
                            }
                            g.clamp(1, 6)
                        } else {
                            0
                        };
                        switch_overrides.push((sid, slot));
                    }
                    if siren_on {
                        let rot = Mat3x4::rotation_z(beacon_angle * 2.0);
                        for (bnid, rest_pos) in parts.beacon_nodes.into_iter().flatten() {
                            matrix_overrides
                                .push((bnid, rot.mul_mat(&Mat3x4::translation(rest_pos))));
                        }
                        // Hide `cl1`/`cl2` inside the cruiser subtree because Pass 2 already
                        // injects them via `extra_lights`; avoids double-lighting the cruiser
                        // chassis and wasting 2 of its 8 active GPU light slots.
                        for lid in parts.beacon_lights.into_iter().flatten() {
                            hidden_overrides.push((lid, true));
                        }
                    }
                    // Trailer landing-gear (`SupportKey`), cargo bed (`IconKey`), mirror (`TextureMirrorKey`).
                    if let Some(sid) = parts.support_switch {
                        switch_overrides.push((sid, i32::from(!ds.has_trailer)));
                    }
                    if let Some(sid) = parts.extra_mirror_switch {
                        switch_overrides.push((sid, i32::from(ds.sub_model == 2)));
                    }
                    if let Some(sid) = parts.cargo_switch {
                        let cargo_slot = if ds.has_trailer && ds.trailer_player_value_156 >= 0 {
                            ds.trailer_player_value_156 + 1
                        } else if ds.has_player && ds.player_value_156 >= 0 {
                            ds.player_value_156 + 1
                        } else {
                            0
                        };
                        switch_overrides.push((sid, cargo_slot));
                    }
                    let driven_wheels = usize::try_from(ds.driven_wheels).unwrap_or(0).min(8);
                    for (wi, &wear) in ds.wheel_part_wear_21120[..driven_wheels].iter().enumerate()
                    {
                        if let Some(Some(sid)) = parts.wheel_damage_switches.get(wi) {
                            switch_overrides.push((*sid, wear));
                        }
                    }
                    // Keep shared `TRUCKS.B3D` template `lamp`/`lamp1` hidden during vehicle
                    // subtree draws so Pass 2's `Fx_CarShadows` `extra_lights` is the single
                    // properly positioned world-space headlight source.
                    if let Some(l1) = parts.head_lights[0] {
                        hidden_overrides.push((l1, true));
                    }
                    if let Some(l2) = parts.head_lights[1] {
                        hidden_overrides.push((l2, true));
                    }
                }
                // Rear brake / tail / reverse sockets & glares (`Car_LampShadows`, `vehicle.cpp:1853-1956`):
                // prefer probed `.glb` `Lamp_BrakeL/R` and `Lamp_ReverseL/R` directly for active
                // modular vehicles (bypassing inherited B3D `car_parts_cache`), falling back to
                // `rec.cam_lamp_vecs_1856[7..11]` so Clustered Forward+ emitters and glares align
                // accurately with modular exterior lamps.
                let active_mod = self.active_mod_vehicle_entry(host, ds.car_type);
                if let Some(me) = active_mod
                    && let Some(hl) = me.probe.lamps.get(&GlbLampKind::HeadL)
                    && let Some(hr) = me.probe.lamps.get(&GlbLampKind::HeadR)
                    && let Some(ref mut lg) = lamps
                {
                    lg.headlight_left = Vec3::new(hl.pos[0], hl.pos[1], hl.pos[2]);
                    lg.headlight_right = Vec3::new(hr.pos[0], hr.pos[1], hr.pos[2]);
                }
                let glare_weather = live_weather.is_night || live_weather.stillness > 0.2;
                if let Some(rec) = rec_opt {
                    let to_vec = |a: [f32; 3]| Vec3::new(a[0], a[1], a[2]);
                    let stop_base = rec.tail_params_2404[1].clamp(0.08, 0.45);
                    let rev_base = rec.tail_params_2404[2].clamp(0.08, 0.40);
                    let stop_l = active_mod
                        .and_then(|me| me.probe.lamps.get(&GlbLampKind::BrakeL))
                        .map_or_else(|| to_vec(rec.cam_lamp_vecs_1856[7]), |l| to_vec(l.pos));
                    let stop_r = active_mod
                        .and_then(|me| me.probe.lamps.get(&GlbLampKind::BrakeR))
                        .map_or_else(|| to_vec(rec.cam_lamp_vecs_1856[8]), |l| to_vec(l.pos));
                    let rev_l = active_mod
                        .and_then(|me| me.probe.lamps.get(&GlbLampKind::ReverseL))
                        .map_or_else(|| to_vec(rec.cam_lamp_vecs_1856[9]), |l| to_vec(l.pos));
                    let rev_r = active_mod
                        .and_then(|me| me.probe.lamps.get(&GlbLampKind::ReverseR))
                        .map_or_else(|| to_vec(rec.cam_lamp_vecs_1856[10]), |l| to_vec(l.pos));
                    if left_rear_ok && stop_l.length_sq() > 1e-4 {
                        stop_lamp_locals[0] = Some(stop_l);
                        if glare_weather && (ds.sync_light_20856 != 0 || ds.sync_lights_night != 0)
                        {
                            let sz = if ds.sync_light_20856 != 0 {
                                stop_base * 1.5
                            } else {
                                stop_base
                            };
                            rear_siren_lamps.push((stop_l, Vec3::new(0.0, -1.0, 0.0), sz, false));
                        }
                    }
                    if right_rear_ok && stop_r.length_sq() > 1e-4 {
                        stop_lamp_locals[1] = Some(stop_r);
                        if glare_weather && (ds.sync_light_20856 != 0 || ds.sync_lights_night != 0)
                        {
                            let sz = if ds.sync_light_20856 != 0 {
                                stop_base * 1.5
                            } else {
                                stop_base
                            };
                            rear_siren_lamps.push((stop_r, Vec3::new(0.0, -1.0, 0.0), sz, false));
                        }
                    }
                    if left_rear_ok && rev_l.length_sq() > 1e-4 {
                        rev_lamp_locals[0] = Some(rev_l);
                        if glare_weather && ds.sync_light_20860 != 0 {
                            rear_siren_lamps.push((
                                rev_l,
                                Vec3::new(0.0, -1.0, 0.0),
                                rev_base,
                                true,
                            ));
                        }
                    }
                    if right_rear_ok && rev_r.length_sq() > 1e-4 {
                        rev_lamp_locals[1] = Some(rev_r);
                        if glare_weather && ds.sync_light_20860 != 0 {
                            rear_siren_lamps.push((
                                rev_r,
                                Vec3::new(0.0, -1.0, 0.0),
                                rev_base,
                                true,
                            ));
                        }
                    }
                }
                // Conforming 4x6 terrain/road shadow mesh (`Car_LampShadows` + `Decal_Build`) &
                // headlight cones (`Fx_CarShadows`). `build_ground_decal` expects Z-order
                // `[FL, FR, BL, BR]` (matching `body.active_pts[0..4]`) and `height_k = bbox_size[2]`.
                if let Some((gp, gn)) = shadow_ground_plane
                    && fx_q.car_shadows
                {
                    let shadow_corners_and_k: Option<([Vec3; 4], f32)> =
                        if visual_world_mat.m[8] > 0.65 && body.active_pts.len() == 4 {
                            let interp_mat500 =
                                body.item.mat692.inverse().mul_mat(&visual_world_mat);
                            let pts = [0, 1, 2, 3].map(|i| {
                                let p = body.active_pts[i];
                                Vec3::new(p[0], p[1], p[2]).transform_point(&interp_mat500)
                            });
                            let k = rec_opt.map_or(1.5, |r| r.bbox_size[2].max(0.25));
                            Some((pts, k))
                        } else {
                            model_idx
                                .and_then(|i| self.vehicles.models.get(i))
                                .map(|m| {
                                    // `project_vehicle_shadow_quad` returns `[BL, BR, FR, FL]`;
                                    // convert to retail Z-order `[FL, FR, BL, BR]` with `k = 0.0`.
                                    let q = project_vehicle_shadow_quad(
                                        m.bounds_min,
                                        m.bounds_max,
                                        &visual_world_mat,
                                        (gp, gn),
                                    );
                                    ([q[3], q[2], q[0], q[1]], 0.0)
                                })
                        };
                    if let Some((corners, height_k)) = shadow_corners_and_k {
                        let car_pos = Vec3::new(
                            visual_world_mat.m[9],
                            visual_world_mat.m[10],
                            visual_world_mat.m[11],
                        );
                        let mut recs = Vec::with_capacity(8);
                        // Only live physics vehicles (`in_mode_10924 == 1`) have fresh wheel
                        // contacts; rail-mode AI vehicles retain stale `cab.wheels` from
                        // earlier physics positions hundreds of meters away, which extrapolated
                        // sloped shadow planes high into the sky!
                        if v.in_mode_10924 == 1
                            && wheel_count > 0
                            && let Some(cab_id) = v.cab
                            && let Some(cab) = host.world.core.cabs.get(cab_id)
                        {
                            for w in cab.wheels.saved_wheels.iter().take(wheel_count.min(8)) {
                                if w.touching != 0
                                    && w.flags26 == 0
                                    && w.normal.z > 0.25
                                    && (w.point - car_pos).length() < 12.0
                                {
                                    recs.push(SurfaceRecord {
                                        point: [w.point.x, w.point.y, w.point.z],
                                        normal: [w.normal.x, w.normal.y, w.normal.z],
                                    });
                                }
                            }
                        }
                        if recs.is_empty() {
                            recs.push(SurfaceRecord {
                                point: [gp.x, gp.y, gp.z],
                                normal: [gn.x, gn.y, gn.z],
                            });
                        }
                        // Retail `Shadow_Add` distance-adaptive row density + soft daylight/overcast alpha.
                        let vdist = (car_pos - cam_pos).length() as f32;
                        let shadow_rows = if vdist < 25.0 {
                            16
                        } else if vdist < 60.0 {
                            8
                        } else {
                            4
                        };
                        let overcast_fade = 1.0 - 0.30 * (live_weather.stillness.clamp(0.0, 1.0));
                        let night_fade = if live_weather.is_night { 0.72 } else { 1.0 };
                        // Deviation DEV-035: `blobShadows=auto` attenuates under-body `effect_Shadow`
                        // to a soft contact-AO floor (`42%`) when CSM shadows are strong.
                        let blob_scale = (1.0 - 0.58 * csm_strength).clamp(0.42, 1.0);
                        let shadow_alpha =
                            (0.68 * overcast_fade * night_fade * blob_scale).clamp(0.14, 0.72);
                        let terrain_room_id = host
                            .env
                            .scene
                            .graph
                            .find_by_name("room_aa_000")
                            .or_else(|| host.env.scene.graph.find_by_name("room_tr_000"));
                        let in_terrain_room = terrain_room_id.is_some()
                            && NativeSceneAdapter::decode_node(body.item.room) == terrain_room_id;
                        let shadow_terrain =
                            in_terrain_room.then_some(self.terrain.as_ref()).flatten();
                        shadow_mesh_verts = build_vehicle_shadow_mesh_with_terrain(
                            corners,
                            height_k,
                            shadow_rows,
                            shadow_alpha,
                            &recs,
                            shadow_terrain,
                        );
                    }
                }
                if let Some(cab_sw) = NativeSceneAdapter::decode_node(ds.cab_light_switch) {
                    switch_overrides.push((cab_sw, head_slot));
                }
                if let Some(extra_sw) = NativeSceneAdapter::decode_node(ds.extra_switch) {
                    switch_overrides.push((extra_sw, i32::from(ds.extra_switch_state_21348 != 0)));
                }
                for (idx, s) in body.damage_slots.iter().enumerate() {
                    if let Some(sid) = NativeSceneAdapter::decode_node(s.switch_node) {
                        let slot = if idx == 1 && s.progress.step == s.progress.max_step {
                            2
                        } else {
                            s.progress.step
                        };
                        switch_overrides.push((sid, slot));
                    }
                }
            } else if let Some(cid) = v.copter
                && let Some(copter) = host.world.core.copters.get(cid)
            {
                // Per-copter gun muzzle flash (`GunLeftKey`/`GunRightKey`) and night/strobe lights
                // (`SearchLightKey`/`BlinkLightKey`/`StaticLightKey`) so idle helicopters never
                // clobber a firing helicopter's shared `"k50"` switches (`helicopter.cpp:4526`).
                let wh = host.world.core.weather.active_hour() as i32;
                for (handle, slot) in copter.render_switch_overrides(wh) {
                    if let Some(nid) = NativeSceneAdapter::decode_node(handle) {
                        switch_overrides.push((nid, slot));
                    }
                }
                if live_weather.is_night || live_weather.stillness > 0.3 {
                    rear_siren_lamps.push((
                        Vec3::new(0.0, 2.2, -0.8),
                        Vec3::new(0.0, 1.0, -0.5),
                        0.48,
                        true,
                    ));
                }
            }

            let mod_vehicle_id = self
                .active_mod_vehicle_entry(host, ds.car_type)
                .map(|e| e.id.clone());
            let damage_steps = [
                body.damage_slots.first().map_or(0, |s| s.progress.step),
                body.damage_slots.get(1).map_or(0, |s| s.progress.step),
                body.damage_slots.get(2).map_or(0, |s| s.progress.step),
                body.damage_slots.get(3).map_or(0, |s| s.progress.step),
            ];

            vehicle_items.push(VehicleRenderItem {
                owner_key: car_id.to_u64(),
                vehicle_room: body.item.room,
                body_node,
                model_idx,
                car_type: ds.car_type,
                sub_model: ds.sub_model,
                is_player,
                is_player_trailer,
                inst_node,
                physics_world_mat: body.item.mat500,
                visual_world_mat,
                wheel_mats,
                wheel_count,
                rock_x,
                rock_y,
                headlights_on,
                brakes_on,
                taillights_on: !is_copter && ds.sync_lights_night != 0,
                reversing: !is_copter && ds.sync_light_20860 != 0,
                siren_on: !is_copter && ds.siren_active != 0,
                siren_phase,
                beacon_angle,
                is_copter,
                hidden_in_retail_cam,
                lamps,
                stop_lamp_locals,
                rev_lamp_locals,
                shadow_ground_plane,
                shadow_mesh_verts,
                rear_siren_lamps,
                switch_overrides,
                hidden_overrides,
                matrix_overrides,
                mod_vehicle_id,
                damage_steps,
            });
        }

        VehicleSnapshotResult {
            player_car,
            player_hitch_partner,
            items: vehicle_items,
            player_interp_world,
        }
    }

    /// Resolves the player's active cabin prefix (`"Zil"`, `"Kamaz"`, etc.) for 3D `.glb` lookup.
    pub(super) fn resolve_player_cab_prefix(host: &NativeWorldHost) -> Option<String> {
        let pcar = host
            .world
            .core
            .player_view
            .validated_player_car(&host.world.core.vehicles)?;
        let v = host.world.core.vehicles.get(pcar)?;
        let rec = usize::try_from(v.car_type)
            .ok()
            .and_then(|tidx| host.world.core.catalog.types.get(tidx));
        let prefix = rec
            .map(|r| {
                if !r.cab_cl_name.is_empty() {
                    r.cab_cl_name.as_str()
                } else {
                    r.type_name.as_str()
                }
            })
            .unwrap_or("Zil");
        if host
            .env
            .scene
            .graph
            .find_by_name(&format!("{prefix}Cab"))
            .is_some()
        {
            return Some(prefix.to_owned());
        }
        // For modular vehicles inheriting a retail truck, fall back to the inherited truck's
        // cabin prefix (e.g. `Daf`, `Zil`, `BmwM5`) when no `<id>Cab` exists in `CABINES.B3D`.
        if let Some(mod_entry) = host.mod_vehicles.get_by_car_type(v.car_type)
            && let Some(inh_rec) = host
                .world
                .core
                .catalog
                .types
                .get(mod_entry.inherit_car_type_idx)
        {
            let inh_pfx = if !inh_rec.cab_cl_name.is_empty() {
                inh_rec.cab_cl_name.as_str()
            } else {
                inh_rec.type_name.as_str()
            };
            if host
                .env
                .scene
                .graph
                .find_by_name(&format!("{inh_pfx}Cab"))
                .is_some()
            {
                return Some(inh_pfx.to_owned());
            }
        }
        Some("Zil".to_owned())
    }

    /// Returns the active modular vehicle entry for `car_type`, enforcing `Classic` policy:
    /// retail overrides (`< retail_count`) revert to vanilla `TRUCKS.B3D` in `Classic` mode,
    /// while newly added vehicles (`>= retail_count`) always render via [`Vehicle3dBank`].
    pub(in crate::live_game) fn active_mod_vehicle_entry<'a>(
        &self,
        host: &'a NativeWorldHost,
        car_type: i32,
    ) -> Option<&'a ModVehicleEntry> {
        let entry = host.mod_vehicles.get_by_car_type(car_type)?;
        if self.classic_mode && entry.is_retail_override {
            return None;
        }
        Some(entry)
    }

    /// Lazily ensures every visible modular vehicle in `vehicle_items` is uploaded into `vehicle_3d`.
    pub(super) fn ensure_mod_vehicles_loaded(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        vehicle_items: &[VehicleRenderItem],
    ) {
        if host.mod_vehicles.is_empty() {
            return;
        }
        let vfs = host.env.vfs.as_ref();
        for item in vehicle_items {
            if item.mod_vehicle_id.is_none() {
                continue;
            }
            let Some(entry) = self.active_mod_vehicle_entry(host, item.car_type) else {
                continue;
            };
            if self.vehicle_3d.is_known(&entry.id) {
                continue;
            }
            let spec = Vehicle3dLoadSpec {
                id: entry.id.clone(),
                model_path: entry.model_path.clone(),
                scale: entry.manifest.scale,
                offset: entry.manifest.offset,
                paint_material: entry.manifest.paint_material.clone(),
            };
            let _ = self.vehicle_3d.ensure_loaded(engine, vfs, &spec);
        }
    }

    /// Returns `(id, entry)` when `item` is a modular vehicle currently resident in `vehicle_3d`.
    pub(super) fn ready_mod_vehicle<'a>(
        &self,
        host: &'a NativeWorldHost,
        item: &'a VehicleRenderItem,
    ) -> Option<(&'a str, &'a ModVehicleEntry)> {
        let id = item.mod_vehicle_id.as_deref()?;
        let entry = self.active_mod_vehicle_entry(host, item.car_type)?;
        if !self.vehicle_3d.is_loaded(id) {
            return None;
        }
        Some((id, entry))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_vehicle_3d_draw_state(
        &self,
        host: &NativeWorldHost,
        item: &VehicleRenderItem,
        entry: &ModVehicleEntry,
        view_matrix: [f32; 16],
        proj_matrix: [f32; 16],
        pixel_viewport: PixelViewport,
        logical_viewport: LogicalViewport,
        fog: Option<(f32, f32, [f32; 4])>,
        mirror_parity: bool,
        include_exterior_interior: bool,
        extra_lights: &[SceneLightDesc],
        env_amb_rgb: [f32; 3],
    ) -> Vehicle3dDrawState {
        let to_col4 = |m: &Mat3x4| -> [f32; 16] {
            [
                m.m[0], m.m[1], m.m[2], 0.0, // col 0
                m.m[3], m.m[4], m.m[5], 0.0, // col 1
                m.m[6], m.m[7], m.m[8], 0.0, // col 2
                m.m[9], m.m[10], m.m[11], 1.0, // col 3
            ]
        };
        let mut wheel_local_mats = [StageState::identity_matrix(); 6];
        for i in 0..6 {
            wheel_local_mats[i] = to_col4(&item.wheel_mats[i]);
        }
        let retail_wheel_rest_hubs = entry.is_retail_override.then(|| {
            let mut hubs = [[0.0_f32; 3]; 6];
            if let Some(cm) = host.world.core.vehicles.car_models.get(entry.car_type_idx) {
                for (i, dst) in hubs.iter_mut().enumerate() {
                    let wm = &cm.wheel_frames_272[i].m;
                    *dst = [wm[9], wm[10], wm[11]];
                }
            }
            hubs
        });
        let (fog_enable, fog_start, fog_end, fog_color) = match fog {
            Some((s, e, c)) => (true, s, e, c),
            None => (false, 100.0, 800.0, [0.5, 0.5, 0.5, 1.0]),
        };
        let mut lights = [LightDesc::default(); 8];
        let light_count = extra_lights.len().min(8);
        for (dst, src) in lights.iter_mut().zip(extra_lights.iter().take(light_count)) {
            *dst = map_scene_light(src);
        }
        Vehicle3dDrawState {
            truck_world_col: to_col4(&item.visual_world_mat),
            wheel_local_mats,
            retail_wheel_rest_hubs,
            wheel_count: item.wheel_count.clamp(0, 6),
            rock_x: item.rock_x,
            rock_y: item.rock_y,
            paint_rgb: entry.paint_tint(item.sub_model),
            headlights_on: item.headlights_on,
            taillights_on: item.taillights_on,
            brakelights_on: item.brakes_on,
            reverselights_on: item.reversing,
            damage_front: item.damage_steps[0],
            damage_rear: item.damage_steps[1],
            damage_left: item.damage_steps[2],
            damage_right: item.damage_steps[3],
            view_matrix,
            proj_matrix,
            pixel_viewport,
            logical_viewport,
            fog_enable,
            fog_start,
            fog_end,
            fog_color,
            mirror_parity,
            classic_shading: self.classic_mode,
            include_exterior_interior,
            global_ambient: [env_amb_rgb[0], env_amb_rgb[1], env_amb_rgb[2], 1.0],
            lights,
            light_count,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_mod_vehicles_opaque(
        &self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        main_view_4x4: &[f32; 16],
        main_dev_vp: &openkor_scene::DeviceViewportProjection,
        vehicle_items: &[VehicleRenderItem],
        main_mvp: &Mat3x4,
        extra_lights: &[SceneLightDesc],
        include_player_exterior_interior: bool,
    ) -> Result<usize, RenderError> {
        self.render_mod_vehicles_subset(
            engine,
            host,
            ctx,
            main_view_4x4,
            main_dev_vp,
            vehicle_items,
            main_mvp,
            extra_lights,
            include_player_exterior_interior,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_mod_vehicles_translucent(
        &self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        main_view_4x4: &[f32; 16],
        main_dev_vp: &openkor_scene::DeviceViewportProjection,
        vehicle_items: &[VehicleRenderItem],
        main_mvp: &Mat3x4,
        extra_lights: &[SceneLightDesc],
        include_player_exterior_interior: bool,
    ) -> Result<usize, RenderError> {
        self.render_mod_vehicles_subset(
            engine,
            host,
            ctx,
            main_view_4x4,
            main_dev_vp,
            vehicle_items,
            main_mvp,
            extra_lights,
            include_player_exterior_interior,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_mod_vehicles_subset(
        &self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        main_view_4x4: &[f32; 16],
        main_dev_vp: &openkor_scene::DeviceViewportProjection,
        vehicle_items: &[VehicleRenderItem],
        main_mvp: &Mat3x4,
        extra_lights: &[SceneLightDesc],
        include_player_exterior_interior: bool,
        translucent: bool,
    ) -> Result<usize, RenderError> {
        if self.vehicle_3d.loaded_count() == 0 {
            return Ok(0);
        }
        let fog =
            (!self.fog_disabled && ctx.main_cam.fog_end > ctx.main_cam.fog_start).then_some((
                ctx.main_cam.fog_start as f32,
                ctx.main_cam.fog_end as f32,
                ctx.weather_out.sky_clear_color,
            ));
        let pvp = PixelViewport {
            x: main_dev_vp.rect[0],
            y: main_dev_vp.rect[1],
            width: main_dev_vp.rect[2],
            height: main_dev_vp.rect[3],
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let lvp = LogicalViewport::new(0.0, 0.0, ctx.w as f32, ctx.h as f32);
        let mut draws = 0usize;
        for item in vehicle_items {
            if !ctx.in_free_cam && item.hidden_in_retail_cam {
                continue;
            }
            let Some((mod_id, entry)) = self.ready_mod_vehicle(host, item) else {
                continue;
            };
            let vpos = Vec3::new(
                item.visual_world_mat.m[9],
                item.visual_world_mat.m[10],
                item.visual_world_mat.m[11],
            );
            if (vpos - ctx.cam_pos).length() > 1400.0
                || view_sphere_clip(
                    main_mvp,
                    ctx.main_cam.near_z,
                    ctx.main_cam.far_z,
                    true,
                    BoundingSphere::new(vpos, 18.0),
                ) == FrustumClipFlags::OUTSIDE
            {
                continue;
            }
            let inc_ext_int = !item.is_player || include_player_exterior_interior;
            let st = self.build_vehicle_3d_draw_state(
                host,
                item,
                entry,
                *main_view_4x4,
                main_dev_vp.proj_4x4,
                pvp,
                lvp,
                fog,
                false,
                inc_ext_int,
                extra_lights,
                ctx.live_weather.env_amb_rgb,
            );
            draws += if translucent {
                self.vehicle_3d.render_translucent(engine, mod_id, &st)?
            } else {
                self.vehicle_3d.render_opaque(engine, mod_id, &st)?
            };
        }
        Ok(draws)
    }

    /// Resolves the player's active retail `*Cab` root node and its measured `(left, right)`
    /// cylinder angular walls (minus `3°` margin) lazily via `retail_cylinder_cache` (`DEV-050`).
    pub(in crate::live_game) fn resolve_active_retail_cab_walls(
        &mut self,
        host: &NativeWorldHost,
    ) -> Option<(f32, f32)> {
        let pcar = host
            .world
            .core
            .player_view
            .validated_player_car(&host.world.core.vehicles)?;
        let v = host.world.core.vehicles.get(pcar)?;
        let rec_opt = usize::try_from(v.car_type)
            .ok()
            .and_then(|tidx| host.world.core.catalog.types.get(tidx));
        let prefix = rec_opt
            .map(|r| {
                if !r.cab_cl_name.is_empty() {
                    r.cab_cl_name.as_str()
                } else {
                    r.type_name.as_str()
                }
            })
            .unwrap_or("Zil");
        let graph = &host.env.scene.graph;
        let cab_root = graph
            .find_by_name(&format!("{prefix}Cab"))
            .or_else(|| {
                let mod_entry = host.mod_vehicles.get_by_car_type(v.car_type)?;
                let inh_rec = host
                    .world
                    .core
                    .catalog
                    .types
                    .get(mod_entry.inherit_car_type_idx)?;
                let inh_pfx = if !inh_rec.cab_cl_name.is_empty() {
                    inh_rec.cab_cl_name.as_str()
                } else {
                    inh_rec.type_name.as_str()
                };
                graph.find_by_name(&format!("{inh_pfx}Cab"))
            })
            .or_else(|| graph.find_by_name("ZilCab"))?;
        self.retail_cylinder_cache
            .entry(cab_root)
            .or_insert_with(|| inspect_retail_cylinder_cabin(graph, cab_root))
            .safe_walls_rad
    }

    /// Precompute interpolated player cab/chase-panel scalar instruments, wipers, and
    /// 3D interior cabin parameters (`COMMON/CABINES.B3D`, `Cab_Update`) when Cab view is active.
    pub(super) fn snapshot_player_cab(
        &self,
        host: &NativeWorldHost,
        veh_snap: &VehicleSnapshotResult,
        curr_wiper_rot_y: f32,
        eff_alpha: f32,
        in_cab_view: bool,
        cab_local_head: Option<Mat3x4>,
    ) -> PlayerCabSnapshot {
        let interp_gauges = veh_snap.player_car.and_then(|pcar| {
            let v = host.world.core.vehicles.get(pcar)?;
            let dash = host.world.core.vehicles.dash_snapshot(
                pcar,
                &host.world.core.fleet,
                &host.world.core.cabs,
            );
            let curr_speed_mps = Vec3::new(dash.vel[0], dash.vel[1], dash.vel[2]).length() as f32;
            let curr_fwd_speed_mps = host
                .world
                .vehicle_sound_snapshot(pcar)
                .map_or(0.0, |ss| ss.cab_fwd_speed_13104);
            let curr_steer = v
                .cab
                .and_then(|cid| host.world.core.cabs.get(cid))
                .map_or(0.0, |c| c.engine.pedal_10720);
            Some(self.interp.interpolate_cab(
                PrevCabState {
                    car_id: pcar,
                    speed_mps: curr_speed_mps,
                    fwd_speed_mps: curr_fwd_speed_mps,
                    rpm: v.rpm2_20972,
                    fuel: v.fuel_20988,
                    steer_pedal: curr_steer,
                    wiper_rot_y: curr_wiper_rot_y,
                },
                eff_alpha,
            ))
        });

        // Snapshot player 3D interior cabin parameters (`COMMON/CABINES.B3D`, `Cab_Update` in
        // `src/truck/vehicle.cpp:1129-1174`) when Cab view (`camera_mode_1400 == 0`) is active.
        let cab_info = if in_cab_view
            && let Some(pcar) = veh_snap.player_car
            && let Some(v) = host.world.core.vehicles.get(pcar)
        {
            let rec_opt = usize::try_from(v.car_type)
                .ok()
                .and_then(|tidx| host.world.core.catalog.types.get(tidx));
            let prefix = rec_opt
                .map(|r| {
                    if !r.cab_cl_name.is_empty() {
                        r.cab_cl_name.as_str()
                    } else {
                        r.type_name.as_str()
                    }
                })
                .unwrap_or("Zil");
            let (cab_root, eff_prefix) =
                if let Some(root) = host.env.scene.graph.find_by_name(&format!("{prefix}Cab")) {
                    (Some(root), prefix)
                } else if let Some(mod_entry) = host.mod_vehicles.get_by_car_type(v.car_type)
                    && let Some(inh_rec) = host
                        .world
                        .core
                        .catalog
                        .types
                        .get(mod_entry.inherit_car_type_idx)
                    && let Some(inh_pfx) = Some(if !inh_rec.cab_cl_name.is_empty() {
                        inh_rec.cab_cl_name.as_str()
                    } else {
                        inh_rec.type_name.as_str()
                    })
                    && let Some(root) = host.env.scene.graph.find_by_name(&format!("{inh_pfx}Cab"))
                {
                    (Some(root), inh_pfx)
                } else {
                    (host.env.scene.graph.find_by_name("ZilCab"), "Zil")
                };
            let rule_node = host
                .env
                .scene
                .graph
                .find_by_name(&format!("{eff_prefix}RuleSpace"));
            let tacho_node = host
                .env
                .scene
                .graph
                .find_by_name(&format!("{eff_prefix}TachoSpace"));
            let speed_node = host
                .env
                .scene
                .graph
                .find_by_name(&format!("{eff_prefix}SpeedSpace"));
            let fuel_node = host
                .env
                .scene
                .graph
                .find_by_name(&format!("{eff_prefix}FuelArrowSpace"));
            // Retail `Car_SetGauges` (`src/truck/vehicle.cpp:549-555, 1061-1111, 2201-2219`):
            // gauge_params_2056[0..5] = [speed_max_mps, speed_rad, rpm_max_rps, rpm_rad, fuel_rad]
            let (interp_speed_mps, _, interp_rpm, interp_fuel, steer_pedal, interp_wiper_rot_y) =
                interp_gauges.unwrap_or((
                    0.0,
                    0.0,
                    v.rpm2_20972,
                    v.fuel_20988,
                    0.0,
                    curr_wiper_rot_y,
                ));
            let (tacho_ang, speed_ang, fuel_ang, speed_norm, tacho_norm, fuel_norm) =
                if let Some(rec) = rec_opt {
                    let gp = rec.gauge_params_2056;
                    let sn = if gp[0].abs() > 1e-6 {
                        (interp_speed_mps.abs() / gp[0]).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let tn = if gp[2].abs() > 1e-6 {
                        (interp_rpm / gp[2]).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let fnm = interp_fuel.clamp(0.0, 1.0);
                    (tn * gp[3], sn * gp[1], interp_fuel * gp[4], sn, tn, fnm)
                } else {
                    (0.0, 0.0, 0.0, 0.0, 0.0, interp_fuel.clamp(0.0, 1.0))
                };
            let damage_fc_node = host.env.scene.graph.find_by_name("DamageFCKey");
            let rd_key_node = host.env.scene.graph.find_by_name("RD_Key");
            let rd_lamp_node = host.env.scene.graph.find_by_name("RD_LampKey");
            let radar_active = v.ramps_21152.get(6).is_some_and(|r| r.range != 0);
            let radar_signal = self.last_radar_signal;
            let ignition_on = v.engine_state_21012 != 0;
            let headlight_mode = v.sync.flags_20920.clamp(0, 2);
            let extra_lights_on =
                v.ramps_21152.get(3).is_some_and(|r| r.range != 0) && headlight_mode > 0;
            let brakes_on = v.sync_light_20856 != 0;
            let reversing = v.sync_light_20860 != 0;
            let abs_installed = v.ramps_21152.get(5).is_some_and(|r| r.range != 0);
            let nitro_installed = v.ramps_21152.get(7).is_some_and(|r| r.range != 0);
            let nitro_active = nitro_installed && host.env.input.action_pressed(4) != 0;
            let armor_installed = v.ramps_21152.get(4).is_some_and(|r| r.range != 0);
            let engine_upgraded = v.ramps_21152.first().is_some_and(|r| r.range != 0);
            let (throttle_norm, brake_norm) = v
                .cab
                .and_then(|cid| host.world.core.cabs.get(cid))
                .map_or((0.0, 0.0), |c| {
                    (
                        c.engine.manual_throttle_9996.clamp(0.0, 1.0),
                        c.engine.pedal_brake_10000.clamp(0.0, 1.0),
                    )
                });
            let clutch_norm = if host.env.input.action_pressed(10) != 0 {
                1.0
            } else {
                0.0
            };
            let wear_norm = v.wear_20992.clamp(0.0, 1.0);
            let damage_high = v.wear_20992 >= 0.65
                || host
                    .world
                    .core
                    .vehicles
                    .car_sum_abs9(pcar, &host.world.core.fleet)
                    >= 4;
            // Retail `Switches_Apply` (`vehicle.rs:255`) clamps `DamageFCKey` (`slot 1`, 3-slot
            // switch `0..=2`) from `max_step` (`3`) to `2` so a torn-off hood (`*Capot` ->
            // `refer_DamageFCKey`) hides identically in both 3rd-person and 3D cab views.
            let damage_fc_slot = host
                .world
                .core
                .fleet
                .get(v.body)
                .and_then(|b| b.damage_slots.get(1))
                .map_or(0, |s| {
                    if s.progress.step == s.progress.max_step {
                        2
                    } else {
                        s.progress.step
                    }
                });
            let truck_world_mat = veh_snap
                .player_interp_world
                .or_else(|| {
                    host.world
                        .core
                        .fleet
                        .get(v.body)
                        .map(|b| b.item.mat692.mul_mat(&b.item.mat500))
                })
                .unwrap_or(Mat3x4::IDENTITY);
            let player_world_pos = Vec3::new(
                truck_world_mat.m[9],
                truck_world_mat.m[10],
                truck_world_mat.m[11],
            );
            let truck_inv_rot = truck_world_mat.inverse();
            let o = host.world.core.player_view.camera_origin_604();
            let cam_origin = Vec3::new(o[0], o[1], o[2]);
            cab_root.map(|root| {
                let mut cab_view_mat = self.interp.interpolate_eye_frame(host, eff_alpha).inverse();
                if let Some(local_head) = cab_local_head {
                    cab_view_mat = cab_view_mat.mul_mat(&local_head.inverse());
                }
                CabRenderInfo {
                    cab_root: root,
                    rule_node,
                    tacho_node,
                    speed_node,
                    fuel_node,
                    tacho_ang,
                    speed_ang,
                    fuel_ang,
                    speed_norm,
                    tacho_norm,
                    fuel_norm,
                    damage_fc_node,
                    rd_key_node,
                    rd_lamp_node,
                    radar_active,
                    radar_signal,
                    steer_pedal,
                    interp_wiper_rot_y,
                    damage_fc_slot,
                    cab_sub_model: v.sub_model_20396,
                    cab_view_mat,
                    truck_inv_rot,
                    cam_origin,
                    player_world_pos,
                    weather_hour: host.world.core.weather.active_hour(),
                    has_trailer: veh_snap.player_hitch_partner.is_some(),
                    ignition_on,
                    headlight_mode,
                    extra_lights_on,
                    brakes_on,
                    reversing,
                    abs_installed,
                    nitro_installed,
                    nitro_active,
                    armor_installed,
                    engine_upgraded,
                    damage_high,
                    throttle_norm,
                    brake_norm,
                    clutch_norm,
                    wear_norm,
                    player_car: pcar,
                }
            })
        } else {
            None
        };

        PlayerCabSnapshot {
            interp_gauges,
            cab_info,
        }
    }

    /// Pass 2: Gather external lights (directional sun/moon + active `FaderList` `"ThrowLamp"`
    /// dynamic point lights + nearby vehicle headlights + hood-blow/mine flash lights).
    pub(super) fn gather_frame_lights(
        &self,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        vehicle_items: &[VehicleRenderItem],
    ) -> Vec<SceneLightDesc> {
        let mut extra_lights: Vec<SceneLightDesc> = vec![ctx.weather_out.directional_light];
        for &nh in host.env.fader_lights.values() {
            if let Some(nid) = NativeSceneAdapter::decode_node(nh) {
                let inst = ScopedLightInstance {
                    cluster: host
                        .env
                        .scene
                        .graph
                        .node(nid)
                        .map_or(ClusterId(0), |n| n.cluster),
                    node: nid,
                    world_mat: Mat3x4::IDENTITY,
                };
                if let Some(desc) = compile_scene_light(&host.env.scene.graph, &inst)
                    && (desc.position - ctx.cam_pos).length() <= 240.0
                {
                    extra_lights.push(desc);
                }
            }
        }
        for fl in &self.fx_flash_lights {
            let fade = (1.0 - fl.age / fl.ttl.max(1e-3)).clamp(0.0, 1.0);
            if fade > 0.01 && (fl.pos - ctx.cam_pos).length() <= 240.0 {
                extra_lights.push(SceneLightDesc {
                    light_type: SceneLightType::Point,
                    diffuse: [
                        fl.diffuse[0] * fade,
                        fl.diffuse[1] * fade,
                        fl.diffuse[2] * fade,
                        1.0,
                    ],
                    specular: [0.0; 4],
                    ambient: [0.0; 4],
                    position: fl.pos,
                    direction: Vec3::new(0.0, 0.0, -1.0),
                    range: fl.range,
                    falloff: 1.0,
                    attenuation: [1.0, 0.04, 0.0],
                    theta: 0.0,
                    phi: 0.0,
                    fader_priority: 100,
                });
            }
        }
        for fire in &self.gas_pump_fires {
            if fire.with_sparks && (fire.pos - ctx.cam_pos).length() <= 180.0 {
                let flicker = 0.72
                    + 0.28 * ((ctx.frame_time * 17.0 + f64::from(fire.pos.x)).sin() as f32).abs();
                extra_lights.push(SceneLightDesc {
                    light_type: SceneLightType::Point,
                    diffuse: [1.0 * flicker, 0.52 * flicker, 0.14 * flicker, 1.0],
                    specular: [0.0; 4],
                    ambient: [0.0; 4],
                    position: fire.pos + fire.up * 2.0,
                    direction: Vec3::new(0.0, 0.0, -1.0),
                    range: 45.0,
                    falloff: 1.0,
                    attenuation: [1.0, 0.06, 0.0],
                    theta: 0.0,
                    phi: 0.0,
                    fader_priority: 85,
                });
            }
        }
        for item in vehicle_items {
            if item.is_copter {
                continue;
            }
            let vpos = Vec3::new(
                item.visual_world_mat.m[9],
                item.visual_world_mat.m[10],
                item.visual_world_mat.m[11],
            );
            if (vpos - ctx.cam_pos).length() > 240.0 {
                continue;
            }
            if item.headlights_on {
                extra_lights.extend(self.vehicles.build_world_headlights(
                    &item.visual_world_mat,
                    true,
                    item.lamps,
                    item.shadow_ground_plane,
                ));
            }
            if item.siren_on
                && let Some(parts) = self.car_parts_cache.get(&item.car_type)
            {
                extra_lights.extend(self.vehicles.build_police_siren_spotlights(
                    &host.env.scene.graph,
                    parts,
                    &item.visual_world_mat,
                    item.beacon_angle,
                ));
            }
        }

        extra_lights
    }

    /// Pass 2 (Clustered Forward+, Deviation DEV-034): gathers hemisphere ambient, global
    /// directional lights (sun/moon + downward storm lightning pulse), reworked vehicle lights,
    /// fader/FX/fire dynamic lights, and non-map cluster IDs excluded as outer lamp roots.
    pub(super) fn gather_clustered_frame_lights(
        &self,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        vehicle_items: &[VehicleRenderItem],
    ) -> ClusteredFrameLights {
        let (sky_ambient, ground_ambient) = compute_hemisphere_ambient(
            ctx.live_weather.sky_amb_rgb,
            ctx.live_weather.env_amb_rgb,
            ctx.live_weather.is_night,
            ctx.live_weather.lightning_flash,
        );
        let mut directional_lights = Vec::with_capacity(2);
        directional_lights.push(map_scene_light(&ctx.weather_out.directional_light));
        let bolt_dir_hint = self.lightning_bolts.first().map(|b| {
            Vec3::new(ctx.cam_pos.x - b.pos.x, ctx.cam_pos.y - b.pos.y, -40.0).normalized()
        });
        if let Some(storm_dir) =
            build_storm_lightning_directional_light(ctx.live_weather.lightning_flash, bolt_dir_hint)
        {
            directional_lights.push(storm_dir);
        }

        let mut dynamic_lights: Vec<LightDesc> = Vec::with_capacity(vehicle_items.len() * 4 + 8);
        let mut dynamic_origins: Vec<&'static str> =
            Vec::with_capacity(vehicle_items.len() * 4 + 8);
        let mut dynamic_shadow_keys: Vec<Option<SpotShadowKey>> =
            Vec::with_capacity(vehicle_items.len() * 4 + 8);
        let mut spot_candidates: Vec<SpotShadowCandidate> = Vec::with_capacity(vehicle_items.len());
        let mut cab_dynamic_lights: Vec<LightDesc> =
            Vec::with_capacity(vehicle_items.len() * 4 + 8);

        for &nh in host.env.fader_lights.values() {
            if let Some(nid) = NativeSceneAdapter::decode_node(nh) {
                let inst = ScopedLightInstance {
                    cluster: host
                        .env
                        .scene
                        .graph
                        .node(nid)
                        .map_or(ClusterId(0), |n| n.cluster),
                    node: nid,
                    world_mat: Mat3x4::IDENTITY,
                };
                if let Some(desc) = compile_scene_light(&host.env.scene.graph, &inst)
                    && (desc.position - ctx.cam_pos).length() <= 240.0
                {
                    let mapped = map_scene_light(&desc);
                    dynamic_lights.push(mapped);
                    dynamic_origins.push("Фейдер");
                    dynamic_shadow_keys.push(None);
                    cab_dynamic_lights.push(mapped);
                }
            }
        }
        for fl in &self.fx_flash_lights {
            let fade = (1.0 - fl.age / fl.ttl.max(1e-3)).clamp(0.0, 1.0);
            if fade > 0.01 && (fl.pos - ctx.cam_pos).length() <= 240.0 {
                let ld = LightDesc {
                    kind: LightType::Point,
                    position: [fl.pos.x, fl.pos.y, fl.pos.z],
                    direction: [0.0, 0.0, -1.0],
                    diffuse: [
                        fl.diffuse[0] * fade,
                        fl.diffuse[1] * fade,
                        fl.diffuse[2] * fade,
                        1.0,
                    ],
                    ambient: [0.0; 4],
                    attenuation: [1.0, 0.04, 0.0],
                    range: fl.range,
                    theta: 0.0,
                    phi: 0.0,
                    falloff: 1.0,
                    grazing_lift: 0.0,
                    shadow_slot: -1,
                    shadow_strength: 0.0,
                };
                dynamic_lights.push(ld);
                dynamic_origins.push("Вспышка");
                dynamic_shadow_keys.push(None);
                cab_dynamic_lights.push(ld);
            }
        }
        for fire in &self.gas_pump_fires {
            if fire.with_sparks && (fire.pos - ctx.cam_pos).length() <= 180.0 {
                let flicker = 0.72
                    + 0.28 * ((ctx.frame_time * 17.0 + f64::from(fire.pos.x)).sin() as f32).abs();
                let pos = fire.pos + fire.up * 2.0;
                let ld = LightDesc {
                    kind: LightType::Point,
                    position: [pos.x, pos.y, pos.z],
                    direction: [0.0, 0.0, -1.0],
                    diffuse: [1.0 * flicker, 0.52 * flicker, 0.14 * flicker, 1.0],
                    ambient: [0.0; 4],
                    attenuation: [1.0, 0.06, 0.0],
                    range: 45.0,
                    theta: 0.0,
                    phi: 0.0,
                    falloff: 1.0,
                    grazing_lift: 0.0,
                    shadow_slot: -1,
                    shadow_strength: 0.0,
                };
                dynamic_lights.push(ld);
                dynamic_origins.push("Огонь");
                dynamic_shadow_keys.push(None);
                cab_dynamic_lights.push(ld);
            }
        }
        for item in vehicle_items {
            if item.is_copter {
                continue;
            }
            let vpos = Vec3::new(
                item.visual_world_mat.m[9],
                item.visual_world_mat.m[10],
                item.visual_world_mat.m[11],
            );
            if (vpos - ctx.cam_pos).length() > 240.0 {
                continue;
            }
            if !item.headlights_on
                && !item.brakes_on
                && !item.taillights_on
                && !item.reversing
                && !item.siren_on
            {
                continue;
            }
            let mut stop_buf = [Vec3::ZERO; 2];
            let mut stop_len = 0usize;
            for p in item.stop_lamp_locals.into_iter().flatten() {
                stop_buf[stop_len] = p;
                stop_len += 1;
            }
            let mut rev_buf = [Vec3::ZERO; 2];
            let mut rev_len = 0usize;
            for p in item.rev_lamp_locals.into_iter().flatten() {
                rev_buf[rev_len] = p;
                rev_len += 1;
            }
            let parts = self.car_parts_cache.get(&item.car_type);
            let v_lights = self.vehicles.build_world_vehicle_lights_clustered(
                &host.env.scene.graph,
                parts,
                item.model_idx,
                &item.visual_world_mat,
                item.headlights_on,
                item.lamps,
                &stop_buf[..stop_len],
                &rev_buf[..rev_len],
                item.brakes_on,
                item.taillights_on,
                item.reversing,
                item.siren_on,
                item.beacon_angle,
            );
            let mut veh_headlights = [LightDesc::default(); 2];
            let mut veh_hl_count = 0usize;
            let veh_shadow_key = if item.is_player {
                SpotShadowKey::PlayerHeadlights
            } else {
                SpotShadowKey::VehicleHeadlights(item.owner_key)
            };
            let mod_hl_override = self
                .active_mod_vehicle_entry(host, item.car_type)
                .map(|e| (e.manifest.headlight_color, e.manifest.headlight_range));
            for vl in &v_lights {
                let is_headlight = matches!(
                    vl.role,
                    VehicleLightRole::HeadlightLeft | VehicleLightRole::HeadlightRight
                );
                let mut light = vl.light;
                if is_headlight && let Some((hc, hr)) = mod_hl_override {
                    let peak = light.diffuse[0].max(light.diffuse[1]).max(light.diffuse[2]);
                    light.diffuse[0] = peak * hc[0];
                    light.diffuse[1] = peak * hc[1];
                    light.diffuse[2] = peak * hc[2];
                    let high_scale = if item.lamps.is_some_and(|l| l.headlight_mode >= 2) {
                        1.35
                    } else {
                        1.0
                    };
                    light.range = (hr * high_scale).clamp(10.0, 300.0);
                }
                if is_headlight && veh_hl_count < 2 {
                    veh_headlights[veh_hl_count] = light;
                    veh_hl_count += 1;
                }
                let origin = match vl.role {
                    VehicleLightRole::HeadlightLeft | VehicleLightRole::HeadlightRight => {
                        if item.is_player {
                            "Фара(иг)"
                        } else {
                            "Фара"
                        }
                    }
                    VehicleLightRole::TailBrake => "Стоп",
                    VehicleLightRole::Reverse => "З.ход",
                    VehicleLightRole::Siren => "Маяк",
                };
                dynamic_lights.push(light);
                dynamic_origins.push(origin);
                dynamic_shadow_keys.push(is_headlight.then_some(veh_shadow_key));
                if !item.is_player || !is_headlight {
                    cab_dynamic_lights.push(light);
                }
            }
            if veh_hl_count > 0
                && let Some(cand) = build_vehicle_headlight_shadow_candidate(
                    item.owner_key,
                    item.is_player,
                    &veh_headlights[..veh_hl_count],
                )
            {
                spot_candidates.push(cand);
            }
        }

        let map_cids: BTreeSet<ClusterId> = host
            .env
            .scene
            .mounted_map_clusters()
            .into_iter()
            .map(|(_, cid)| cid)
            .collect();
        let exclude_clusters: Vec<ClusterId> = host
            .env
            .scene
            .graph
            .clusters()
            .iter()
            .filter(|c| c.alive && !map_cids.contains(&c.id))
            .map(|c| c.id)
            .collect();

        ClusteredFrameLights {
            sky_ambient,
            ground_ambient,
            directional_lights,
            dynamic_lights,
            dynamic_origins,
            dynamic_shadow_keys,
            spot_candidates,
            spot_assignments: BTreeMap::new(),
            cab_dynamic_lights,
            exclude_clusters,
        }
    }

    /// Pass 5: Live simulated vehicles (player, AI traffic, trailers, police, helicopters).
    pub(super) fn render_live_vehicles_pass(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        vehicle_items: &[VehicleRenderItem],
        main_mvp: &Mat3x4,
        extra_lights: &[SceneLightDesc],
    ) -> Result<usize, RenderError> {
        let compiled_vehicles =
            self.compile_live_vehicles_for_ssr(host, ctx, vehicle_items, main_mvp, extra_lights);
        let mut total_batches = 0usize;
        for cv in &compiled_vehicles {
            if let Some(ref shadow_verts) = cv.compiled.shadow_verts
                && !shadow_verts.is_empty()
            {
                total_batches += self.vehicles.render_shadow_quads(
                    engine,
                    &mut self.assets,
                    &host.env.scene.graph,
                    shadow_verts,
                    ctx.main_cam,
                    &ctx.params,
                    Some(ctx.vfs),
                )?;
            }
        }
        let frames: Vec<(&VisibilityFrame, &CompiledSceneFrame)> = compiled_vehicles
            .iter()
            .map(|cv| (&cv.compiled.vis, &cv.compiled.frame))
            .collect();
        let stats = self.submitter.submit_compiled_frames_masked(
            engine,
            &mut self.assets,
            &host.env.scene.graph,
            &frames,
            &ctx.params,
            Some(ctx.vfs),
            SubmitPassMask::All,
        )?;
        total_batches += stats.batches_submitted;
        self.last_scene_submit_stats.add_assign(stats);
        for cv in &compiled_vehicles {
            let item = &vehicle_items[cv.item_idx];
            if item.siren_on
                && let Some(parts) = self.car_parts_cache.get(&item.car_type)
            {
                total_batches += self.vehicles.render_police_siren_glows(
                    &mut self.submitter,
                    engine,
                    &mut self.assets,
                    &host.env.scene.graph,
                    parts,
                    &item.visual_world_mat,
                    ctx.cam_pos,
                    item.siren_phase,
                    ctx.main_cam,
                    ctx.compile_opts,
                    &ctx.params,
                    Some(ctx.vfs),
                )?;
            }
        }
        Ok(total_batches)
    }

    /// Compiles every frustum-visible live vehicle strictly once per frame for Desktop Prepass +
    /// Main Opaque + PostSsr1x reuse (Deviation DEV-038).
    pub(super) fn compile_live_vehicles_for_ssr(
        &self,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        vehicle_items: &[VehicleRenderItem],
        main_mvp: &Mat3x4,
        extra_lights: &[SceneLightDesc],
    ) -> Vec<CompiledLiveVehicle> {
        let mut out = Vec::with_capacity(vehicle_items.len());
        for (item_idx, item) in vehicle_items.iter().enumerate() {
            if !ctx.in_free_cam && item.hidden_in_retail_cam {
                continue;
            }
            let vpos = Vec3::new(
                item.visual_world_mat.m[9],
                item.visual_world_mat.m[10],
                item.visual_world_mat.m[11],
            );
            if (vpos - ctx.cam_pos).length() > 1400.0 {
                continue;
            }
            if view_sphere_clip(
                main_mvp,
                ctx.main_cam.near_z,
                ctx.main_cam.far_z,
                true,
                BoundingSphere::new(vpos, 18.0),
            ) == FrustumClipFlags::OUTSIDE
            {
                continue;
            }
            let mut glares = if item.headlights_on && !item.is_copter {
                let mut g = ctx
                    .common_cluster
                    .map(|c| {
                        self.vehicles.build_world_headlight_glares(
                            &host.env.scene.graph,
                            c,
                            item.model_idx,
                            &item.visual_world_mat,
                            true,
                            item.lamps,
                            Some(ctx.cam_pos),
                            ctx.frame_time,
                        )
                    })
                    .unwrap_or_default();
                if !ctx.fx_q.glare_ext {
                    g.retain(|d| d.kind == 0);
                }
                g
            } else {
                Vec::new()
            };
            if !item.rear_siren_lamps.is_empty()
                && let Some(c) = ctx.common_cluster
            {
                glares.extend(self.vehicles.build_world_rear_and_siren_glares(
                    &host.env.scene.graph,
                    c,
                    &item.visual_world_mat,
                    &item.rear_siren_lamps,
                    Some(ctx.cam_pos),
                    ctx.frame_time,
                ));
            }
            if self.ready_mod_vehicle(host, item).is_some() {
                let shadow_slice =
                    (ctx.fx_q.car_shadows && !item.is_copter && !item.shadow_mesh_verts.is_empty())
                        .then_some(item.shadow_mesh_verts.as_slice());
                if let Some(compiled) = self.vehicles.compile_glares_and_shadow_only(
                    &self.assets,
                    &host.env.scene.graph,
                    ctx.base_overrides,
                    ctx.main_cam,
                    &glares,
                    shadow_slice,
                    ctx.compile_opts,
                ) {
                    out.push(CompiledLiveVehicle { item_idx, compiled });
                }
                continue;
            }
            let parts = self.car_parts_cache.get(&item.car_type);
            let wheel_nodes = parts.map_or(&[][..], |p| p.wheel_nodes.as_slice());
            let cab_node = parts.and_then(|p| p.cab_node);
            let desc = WorldVehicleRenderDesc {
                body_node: item.body_node,
                model_idx: item.model_idx,
                sub_model: item.sub_model,
                visual_world_mat: item.visual_world_mat,
                wheel_nodes,
                wheel_mats: &item.wheel_mats,
                wheel_count: item.wheel_count,
                cab_node,
                rock_x: item.rock_x,
                rock_y: item.rock_y,
                headlights_on: item.headlights_on,
                brakes_on: item.brakes_on,
                is_copter: item.is_copter,
                draw_shadow: ctx.fx_q.car_shadows
                    && !item.is_copter
                    && !item.shadow_mesh_verts.is_empty(),
                shadow_z_local: None,
                shadow_ground_plane: item.shadow_ground_plane,
                switch_overrides: &item.switch_overrides,
                hidden_overrides: &item.hidden_overrides,
                matrix_overrides: &item.matrix_overrides,
                shadow_mesh_verts: (!item.shadow_mesh_verts.is_empty())
                    .then_some(item.shadow_mesh_verts.as_slice()),
            };
            if let Some(compiled) = self.vehicles.compile_world_vehicle_with_overrides(
                &self.assets,
                &host.env.scene.graph,
                ctx.base_overrides,
                &desc,
                ctx.main_cam,
                extra_lights,
                &glares,
                ctx.compile_opts,
            ) {
                out.push(CompiledLiveVehicle { item_idx, compiled });
            }
        }
        out
    }

    /// Submits a filtered subset (`PrepassOpaque`, `MainOpaque`, or `BlendedZWriters`) of
    /// single-compiled live vehicles in one consolidated multi-frame submission.
    pub(super) fn submit_compiled_live_vehicles_masked(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        compiled_vehicles: &[CompiledLiveVehicle],
        mask: SubmitPassMask,
    ) -> Result<usize, RenderError> {
        if compiled_vehicles.is_empty() {
            return Ok(0);
        }
        let frames: Vec<(&VisibilityFrame, &CompiledSceneFrame)> = compiled_vehicles
            .iter()
            .map(|cv| (&cv.compiled.vis, &cv.compiled.frame))
            .collect();
        let stats = self.submitter.submit_compiled_frames_masked(
            engine,
            &mut self.assets,
            &host.env.scene.graph,
            &frames,
            &ctx.params,
            Some(ctx.vfs),
            mask,
        )?;
        self.last_scene_submit_stats.add_assign(stats);
        Ok(stats.batches_submitted)
    }

    /// Submits Pass 5b pre-SSR vehicle emissive marker/headlight/brake/reverse lamp glares
    /// (`common_SizeLight`, `mat_lg_*`) and pulsing police siren glows (`CopGlowRed`/`CopGlowBlue`)
    /// right after Pass 5 `MainOpaque` and strictly before Pass 6 SSR so wet puddles reflect them.
    pub(super) fn submit_compiled_live_vehicles_pre_ssr_emissive(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        vehicle_items: &[VehicleRenderItem],
        compiled_vehicles: &[CompiledLiveVehicle],
    ) -> Result<usize, RenderError> {
        if compiled_vehicles.is_empty() {
            return Ok(0);
        }
        let frames: Vec<(&VisibilityFrame, &CompiledSceneFrame)> = compiled_vehicles
            .iter()
            .map(|cv| (&cv.compiled.vis, &cv.compiled.frame))
            .collect();
        let stats = self.submitter.submit_compiled_frames_masked(
            engine,
            &mut self.assets,
            &host.env.scene.graph,
            &frames,
            &ctx.params,
            Some(ctx.vfs),
            SubmitPassMask::PreSsrEmissive,
        )?;
        self.last_scene_submit_stats.add_assign(stats);
        let mut total_batches = stats.batches_submitted;
        for cv in compiled_vehicles {
            let item = &vehicle_items[cv.item_idx];
            if item.siren_on
                && let Some(parts) = self.car_parts_cache.get(&item.car_type)
            {
                total_batches += self.vehicles.render_police_siren_glows(
                    &mut self.submitter,
                    engine,
                    &mut self.assets,
                    &host.env.scene.graph,
                    parts,
                    &item.visual_world_mat,
                    ctx.cam_pos,
                    item.siren_phase,
                    ctx.main_cam,
                    ctx.compile_opts,
                    &ctx.params,
                    Some(ctx.vfs),
                )?;
            }
        }
        Ok(total_batches)
    }

    /// Submits Pass 7 (`PostSsr1x`) soft-transparent vehicle meshes (glass, overlays) and
    /// deferred `effect_Shadow` ground decals.
    pub(super) fn submit_compiled_live_vehicles_post_ssr(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        compiled_vehicles: &[CompiledLiveVehicle],
    ) -> Result<usize, RenderError> {
        if compiled_vehicles.is_empty() {
            return Ok(0);
        }
        let mut total_batches = 0usize;
        for cv in compiled_vehicles {
            if let Some(ref shadow_verts) = cv.compiled.shadow_verts
                && !shadow_verts.is_empty()
            {
                total_batches += self.vehicles.render_shadow_quads(
                    engine,
                    &mut self.assets,
                    &host.env.scene.graph,
                    shadow_verts,
                    ctx.main_cam,
                    &ctx.params,
                    Some(ctx.vfs),
                )?;
            }
        }
        let frames: Vec<(&VisibilityFrame, &CompiledSceneFrame)> = compiled_vehicles
            .iter()
            .map(|cv| (&cv.compiled.vis, &cv.compiled.frame))
            .collect();
        let stats = self.submitter.submit_compiled_frames_masked(
            engine,
            &mut self.assets,
            &host.env.scene.graph,
            &frames,
            &ctx.params,
            Some(ctx.vfs),
            SubmitPassMask::SoftTransparent,
        )?;
        self.last_scene_submit_stats.add_assign(stats);
        total_batches += stats.batches_submitted;
        Ok(total_batches)
    }

    /// Pass 5.1: Full 3-layer headlights — Layer 1 ray-clipped road beams (`Fx_Beam`),
    /// Layer 3 `VehGlowTable`-backed volumetric cones (`mat_l_noiseHEAD`, `mat_l_noiseSTOP`,
    /// `mat_l_noiseRVRS`, skipped for player cab view).
    pub(super) fn render_headlight_beams_pass(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        vehicle_items: &[VehicleRenderItem],
        scene_lamps: &[LightDesc],
    ) -> Result<usize, RenderError> {
        let mut total_batches = 0usize;
        let beam_weather_k = if ctx.live_weather.is_night {
            1.0_f32
        } else if ctx.live_weather.stillness > 0.20 {
            ((ctx.live_weather.stillness - 0.20) / 0.80).clamp(0.0, 0.85)
        } else {
            0.0_f32
        };
        self.veh_glow_table.clear();
        // Deviation DEV-034: in Clustered Forward+ mode, real socket-origin `BeamShape` headlights
        // replace Classic Layer 1 ground decals while preserving Layer 2 glares and Layer 3 cones.
        let want_road_beams = ctx.fx_q.road_headlight_beams && !self.clustered_lighting;
        if beam_weather_k > 0.01 && (want_road_beams || ctx.fx_q.volumetric_cones) {
            let vm = ctx.main_cam.view_mat.m;
            let cam_right = Vec3::new(vm[0], vm[3], vm[6]).normalized();
            let cam_up = Vec3::new(vm[2], vm[5], vm[8]).normalized();
            let cam_room = host.env.scene.camera_room;
            self.scratch_dust_quads.clear();
            self.scratch_stop_beams.clear();
            self.scratch_rvrs_beams.clear();
            for item in vehicle_items {
                if item.is_copter {
                    continue;
                }
                let vpos = Vec3::new(
                    item.visual_world_mat.m[9],
                    item.visual_world_mat.m[10],
                    item.visual_world_mat.m[11],
                );
                let dist = (vpos - ctx.cam_pos).length() as f32;
                if dist > 140.0 {
                    continue;
                }
                let dist_fade = (1.0 - ((dist - 80.0) / 60.0).clamp(0.0, 1.0)) * beam_weather_k;
                let high_beam = item.lamps.is_some_and(|l| l.headlight_mode >= 2);
                let skip_cab_cones = !ctx.in_free_cam && item.hidden_in_retail_cam;

                if item.headlights_on {
                    let mut origins = [Vec3::ZERO; 2];
                    let mut count = 0usize;
                    if let Some(l) = item.lamps {
                        if l.left_headlight_intact && l.headlight_left.length_sq() > 1e-4 {
                            origins[count] =
                                l.headlight_left.transform_point(&item.visual_world_mat);
                            count += 1;
                        }
                        if l.right_headlight_intact && l.headlight_right.length_sq() > 1e-4 {
                            origins[count] =
                                l.headlight_right.transform_point(&item.visual_world_mat);
                            count += 1;
                        }
                    } else {
                        origins[0] =
                            Vec3::new(-0.9, 3.0, 0.8).transform_point(&item.visual_world_mat);
                        origins[1] =
                            Vec3::new(0.9, 3.0, 0.8).transform_point(&item.visual_world_mat);
                        count = 2;
                    }
                    // Ray-clip headlight reach along the vehicle's 3D forward axis from actual lamp origin,
                    // seeded with the vehicle's own room and ignoring upward road/ramp normals (`normal.z > 0.6`).
                    let fwd_3d = Vec3::new(
                        item.visual_world_mat.m[3],
                        item.visual_world_mat.m[4],
                        item.visual_world_mat.m[5],
                    );
                    let max_ray_d = if high_beam { 26.0_f32 } else { 15.5_f32 };
                    let query_room = if !item.vehicle_room.is_null() {
                        item.vehicle_room
                    } else {
                        cam_room
                    };
                    let clipped_len =
                        if !query_room.is_null() && count > 0 && fwd_3d.length_sq() > 1e-4 {
                            let fdir = fwd_3d.normalized();
                            let lamp_mid = if count == 2 {
                                (origins[0] + origins[1]) * 0.5
                            } else {
                                origins[0]
                            };
                            let r_from = lamp_mid + fdir * 0.35;
                            let r_to = lamp_mid + fdir * max_ray_d;
                            host.env
                                .scene
                                .query_scene(
                                    SceneQueryKind::ObstacleRay,
                                    None,
                                    query_room,
                                    r_from,
                                    r_to,
                                    0.0,
                                )
                                .and_then(|h| clip_headlight_ray_hit(lamp_mid, h.point, h.normal))
                        } else {
                            None
                        };

                    if want_road_beams {
                        let ground_z = item
                            .shadow_ground_plane
                            .map_or(vpos.z - 1.1, |(gp, _)| gp.z);
                        VehicleVisuals::append_road_headlight_cone_quads_clipped(
                            &item.visual_world_mat,
                            item.lamps,
                            ground_z,
                            high_beam,
                            dist_fade,
                            clipped_len,
                            &mut self.scratch_dust_quads,
                        );
                    }
                    if ctx.fx_q.volumetric_cones && !skip_cab_cones {
                        let pitch_drop = if high_beam { 0.025 } else { 0.06 };
                        let fdir = Vec3::new(
                            item.visual_world_mat.m[3],
                            item.visual_world_mat.m[4],
                            item.visual_world_mat.m[5] - pitch_drop,
                        );
                        // Retail `kLampHead` always uses `GlowConeMode::NarrowLong` (`3.3 m`
                        // narrow beam); `Wide` is reserved for rear brake and reverse lamps.
                        let cone_intensity = if high_beam {
                            dist_fade
                        } else {
                            dist_fade * 0.78
                        };
                        let cone_rgb = self
                            .active_mod_vehicle_entry(host, item.car_type)
                            .map_or([1.0, 0.97, 0.88], |e| e.manifest.headlight_color);
                        for (ki, &o) in origins[..count].iter().enumerate() {
                            VehicleVisuals::append_veh_glow_cone_quads(
                                &mut self.veh_glow_table,
                                item.owner_key,
                                ki as i32,
                                o,
                                fdir,
                                GlowConeMode::NarrowLong,
                                cam_right,
                                cam_up,
                                Some(ctx.cam_pos),
                                cone_rgb,
                                cone_intensity,
                                clipped_len,
                                &mut self.scratch_dust_quads,
                            );
                        }
                    }
                }

                // Layer 3 rear brake (`mat_l_noiseSTOP`) & reverse (`mat_l_noiseRVRS`) cones.
                if ctx.fx_q.volumetric_cones && !skip_cab_cones {
                    let rear_dir = Vec3::new(
                        -item.visual_world_mat.m[3],
                        -item.visual_world_mat.m[4],
                        -item.visual_world_mat.m[5],
                    );
                    if item.brakes_on {
                        for (ki, local_opt) in item.stop_lamp_locals.iter().enumerate() {
                            if let Some(lp) = local_opt {
                                let o = lp.transform_point(&item.visual_world_mat);
                                VehicleVisuals::append_veh_glow_cone_quads(
                                    &mut self.veh_glow_table,
                                    item.owner_key,
                                    10 + ki as i32,
                                    o,
                                    rear_dir,
                                    GlowConeMode::Wide,
                                    cam_right,
                                    cam_up,
                                    Some(ctx.cam_pos),
                                    [1.0, 0.22, 0.14],
                                    dist_fade * 0.72,
                                    None,
                                    &mut self.scratch_stop_beams,
                                );
                            }
                        }
                    }
                    if item.reversing {
                        for (ki, local_opt) in item.rev_lamp_locals.iter().enumerate() {
                            if let Some(lp) = local_opt {
                                let o = lp.transform_point(&item.visual_world_mat);
                                VehicleVisuals::append_veh_glow_cone_quads(
                                    &mut self.veh_glow_table,
                                    item.owner_key,
                                    20 + ki as i32,
                                    o,
                                    rear_dir,
                                    GlowConeMode::Wide,
                                    cam_right,
                                    cam_up,
                                    Some(ctx.cam_pos),
                                    [0.95, 0.96, 1.0],
                                    dist_fade * 0.65,
                                    None,
                                    &mut self.scratch_rvrs_beams,
                                );
                            }
                        }
                    }
                }
            }
            // Deviation DEV-040: soft additive volumetric glow cones beneath outdoor rainy/foggy
            // night streetlamps, suppressed inside roofs/tunnels (`!ctx.under_roof`).
            if self.atmospheric_fog_enabled
                && ctx.fx_q.volumetric_cones
                && ctx.live_weather.is_night
                && !ctx.under_roof
                && !scene_lamps.is_empty()
            {
                let haze = ((ctx.live_weather.stillness - 0.25) / 0.75)
                    .max(self.surface_wetness.rain_intensity)
                    .clamp(0.0, 1.0);
                if haze > 0.05 {
                    VehicleVisuals::append_streetlamp_glow_cone_quads(
                        scene_lamps,
                        ctx.cam_pos,
                        cam_right,
                        cam_up,
                        haze,
                        &mut self.scratch_dust_quads,
                    );
                }
            }
            if !self.scratch_dust_quads.is_empty() {
                total_batches += self.vehicles.render_headlight_beams(
                    engine,
                    &mut self.assets,
                    &host.env.scene.graph,
                    &self.scratch_dust_quads,
                    ctx.main_cam,
                    &ctx.params,
                    Some(ctx.vfs),
                )?;
            }
            if !self.scratch_stop_beams.is_empty() {
                total_batches += self.vehicles.render_named_headlight_beams(
                    engine,
                    &mut self.assets,
                    &host.env.scene.graph,
                    "mat_l_noiseSTOP",
                    [1.0, 0.22, 0.14, 1.0],
                    &self.scratch_stop_beams,
                    ctx.main_cam,
                    &ctx.params,
                    Some(ctx.vfs),
                )?;
            }
            if !self.scratch_rvrs_beams.is_empty() {
                total_batches += self.vehicles.render_named_headlight_beams(
                    engine,
                    &mut self.assets,
                    &host.env.scene.graph,
                    "mat_l_noiseRVRS",
                    [0.95, 0.96, 1.0, 1.0],
                    &self.scratch_rvrs_beams,
                    ctx.main_cam,
                    &ctx.params,
                    Some(ctx.vfs),
                )?;
            }
        }

        Ok(total_batches)
    }

    /// Pass 5.1b + 5.1c: Parked-car, TrashBox, and procedural tree ground shadows.
    pub(super) fn render_parked_and_tree_shadows_pass(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        collected_vis: &[VisibilityFrame],
        terrain_solid_trees_sync: Option<&[[f32; 6]]>,
    ) -> Result<usize, RenderError> {
        let mut total_batches = 0usize;
        if ctx.fx_q.car_shadows {
            self.scratch_parked_shadows.clear();
            for mid in host.world.core.fleet.iter_active() {
                let Some(body) = host.world.core.fleet.get(mid) else {
                    continue;
                };
                if !matches!(
                    body.kind,
                    openkor_world::fleet::MoverKind::ParkedCar
                        | openkor_world::fleet::MoverKind::TrashBox
                ) {
                    continue;
                }
                let (bbox_min, bbox_max) = body
                    .scenery
                    .model_id
                    .and_then(|mid| {
                        host.world
                            .core
                            .catalog
                            .models
                            .records
                            .get(mid.raw() as usize)
                    })
                    .map_or(([-1.0, -1.0, 0.0], [1.0, 1.0, 1.5]), |m| {
                        (m.bbox_min, m.bbox_max)
                    });
                let Some(sq) = openkor_world::scenery::parked_car_shadow_quad(
                    &openkor_world::scenery::ParkedShadowInput {
                        cam_pos: [ctx.cam_pos.x, ctx.cam_pos.y, ctx.cam_pos.z],
                        body_mat500: body.item.mat500,
                        local_mat692: body.item.mat692,
                        bbox_min,
                        bbox_max,
                        shadow_kind: if body.kind == openkor_world::fleet::MoverKind::ParkedCar {
                            1
                        } else {
                            0
                        },
                    },
                ) else {
                    continue;
                };
                let mm = body.item.mat692.mul_mat(&body.item.mat500);
                let half_z = 0.5
                    * ((bbox_max[0] - bbox_min[0]).abs() * mm.m[2].abs()
                        + (bbox_max[1] - bbox_min[1]).abs() * mm.m[5].abs()
                        + (bbox_max[2] - bbox_min[2]).abs() * mm.m[8].abs());
                let mid_z =
                    (sq.corners[0][2] + sq.corners[1][2] + sq.corners[2][2] + sq.corners[3][2])
                        * 0.25;
                let ground_z = mid_z - half_z + 0.08;
                // Deviation DEV-035: `blobShadows=auto` keeps soft contact-AO under parked cars.
                let parked_blob_scale = (1.0 - 0.58 * ctx.csm_strength).clamp(0.42, 1.0);
                self.scratch_parked_shadows
                    .extend_from_slice(&parked_shadow_quad_vertices(
                        sq.corners,
                        ground_z,
                        parked_blob_scale,
                    ));
            }
            if !self.scratch_parked_shadows.is_empty() {
                total_batches += self.vehicles.render_shadow_quads(
                    engine,
                    &mut self.assets,
                    &host.env.scene.graph,
                    &self.scratch_parked_shadows,
                    ctx.main_cam,
                    &ctx.params,
                    Some(ctx.vfs),
                )?;
            }

            // Pass 5.1c: Retail procedural tree ground shadows (`shadtree0` / `shadtree1`,
            // `Med_Sound_PlayAt` + `Obj_BillboardDraw`).
            // Deviation DEV-035: `blobShadows=auto` scales tree blobs by `(1.0 - csm_strength)`
            // so real CSM canopy shadows replace flat circles in clear sun while retaining retail
            // blobs in overcast/horizon/Off modes.
            let tree_blob_scale = (1.0 - ctx.csm_strength).clamp(0.0, 1.0);
            if tree_blob_scale > 0.02
                && let Some(common_clu) = ctx.common_cluster
            {
                self.scratch_tree_shadows_0.clear();
                self.scratch_tree_shadows_1.clear();
                let sky_rgb = [
                    ctx.weather_out.sky_clear_color[0] * tree_blob_scale,
                    ctx.weather_out.sky_clear_color[1] * tree_blob_scale,
                    ctx.weather_out.sky_clear_color[2] * tree_blob_scale,
                ];
                let tree_bright = host
                    .env
                    .last_weather
                    .as_ref()
                    .map_or(0.85, |w| w.sky.brightness);
                let mut seen_trees: BTreeSet<NodeId> = BTreeSet::new();
                for vis in collected_vis {
                    for pkt in &vis.packets {
                        if pkt.kind != openkor_scene::DrawPacketKind::ProceduralTree
                            || !seen_trees.insert(pkt.node)
                        {
                            continue;
                        }
                        let Some(node) = host.env.scene.graph.node(pkt.node) else {
                            continue;
                        };
                        let openkor_scene::SceneNodeKind::Callback { info, .. } = &node.kind else {
                            continue;
                        };
                        let height = node.sphere.radius;
                        if height <= 0.25 {
                            continue;
                        }
                        let base_world = node.sphere.center.transform_point(&pkt.world_mat);
                        let dx = base_world.x - ctx.cam_pos.x;
                        let dy = base_world.y - ctx.cam_pos.y;
                        if dx * dx + dy * dy > 160.0 * 160.0 {
                            continue;
                        }
                        let (g_pos, g_norm) = *self
                            .tree_shadow_ground_cache
                            .entry(pkt.node)
                            .or_insert_with(|| {
                                let room = host.env.scene.graph.node_root(pkt.node);
                                let room_h = NativeSceneAdapter::encode_node(room);
                                let from =
                                    Vec3::new(base_world.x, base_world.y, base_world.z + 2.5);
                                let to = Vec3::new(base_world.x, base_world.y, base_world.z - 6.0);
                                host.env
                                    .scene
                                    .query_scene(
                                        SceneQueryKind::ProbeGround,
                                        None,
                                        room_h,
                                        from,
                                        to,
                                        0.0,
                                    )
                                    .map_or((base_world, Vec3::new(0.0, 0.0, 1.0)), |h| {
                                        (h.point, h.normal)
                                    })
                            });
                        let (use_st1, scale) = retail_tree_shadow_spec(info.a as u32);
                        let target = if use_st1 {
                            &mut self.scratch_tree_shadows_1
                        } else {
                            &mut self.scratch_tree_shadows_0
                        };
                        let sway_xy = self
                            .tree_sway_offsets
                            .get(&pkt.node)
                            .copied()
                            .unwrap_or([0.0, 0.0]);
                        append_tree_shadow_quad(
                            target,
                            g_pos,
                            g_norm,
                            height * scale,
                            sway_xy,
                            sky_rgb,
                            tree_bright,
                        );
                    }
                }
                // Also emit shadows under `ENV/aa` procedural terrain trees.
                if let Some(aa_trees) = terrain_solid_trees_sync {
                    for bb in aa_trees {
                        let cx = (bb[0] + bb[3]) * 0.5;
                        let cy = (bb[1] + bb[4]) * 0.5;
                        let cz = bb[2];
                        let h = (bb[5] - bb[2]).max(3.0);
                        append_tree_shadow_quad(
                            &mut self.scratch_tree_shadows_1,
                            Vec3::new(cx, cy, cz),
                            Vec3::new(0.0, 0.0, 1.0),
                            h * 0.65,
                            [0.0, 0.0],
                            sky_rgb,
                            tree_bright,
                        );
                    }
                }
                if !self.scratch_tree_shadows_0.is_empty() {
                    total_batches += VehicleVisuals::render_named_shadow_quads(
                        engine,
                        &mut self.assets,
                        &host.env.scene.graph,
                        common_clu,
                        "shadtree0",
                        &self.scratch_tree_shadows_0,
                        ctx.main_cam,
                        &ctx.params,
                        Some(ctx.vfs),
                    )?;
                }
                if !self.scratch_tree_shadows_1.is_empty() {
                    total_batches += VehicleVisuals::render_named_shadow_quads(
                        engine,
                        &mut self.assets,
                        &host.env.scene.graph,
                        common_clu,
                        "shadtree1",
                        &self.scratch_tree_shadows_1,
                        ctx.main_cam,
                        &ctx.params,
                        Some(ctx.vfs),
                    )?;
                }
            }
        }

        Ok(total_batches)
    }

    /// Pass 5.2: 3D falling rain (`CRain`), high-altitude snow (`CSnow`), road/coastal splashes
    /// (`CDrops`), and ambient wind-blown leaves/dust (`Weather_LampRain`).
    pub(super) fn render_precipitation_and_wind_pass(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        emit_ctx: &WorldEmitterCamera<'_>,
        player_car: Option<TruckCarId>,
        sea_is_active: bool,
    ) -> Result<(usize, Option<PrecipitationLiveInput>), RenderError> {
        let mut total_batches = 0usize;
        let mut frame_precip_in: Option<PrecipitationLiveInput> = None;
        if self.show_world_emitters
            && let Some(common_clu) = ctx.common_cluster
        {
            let precip_time = self
                .last_precip_time
                .map_or(ctx.frame_time, |prev| prev.max(ctx.frame_time));
            let precip_dt = self
                .last_precip_time
                .map_or(1.0 / 30.0, |prev| (precip_time - prev).clamp(0.0, 0.1))
                as f32;
            self.last_precip_time = Some(precip_time);
            let (anchor_pos, player_vel) = player_car
                .and_then(|pcar| {
                    let d = host.world.core.vehicles.dash_snapshot(
                        pcar,
                        &host.world.core.fleet,
                        &host.world.core.cabs,
                    );
                    let p = host
                        .world
                        .core
                        .vehicles
                        .get(pcar)
                        .and_then(|v| host.world.core.fleet.get(v.body))
                        .map(|b| {
                            Vec3::new(b.item.mat500.m[9], b.item.mat500.m[10], b.item.mat500.m[11])
                        })?;
                    Some((p, Vec3::new(d.vel[0], d.vel[1], d.vel[2])))
                })
                .unwrap_or((ctx.cam_pos, Vec3::ZERO));
            let wind_bright = host
                .env
                .last_weather
                .as_ref()
                .map_or(1.0_f32, |w| w.sky.brightness)
                .clamp(0.15, 1.0);
            let precip_in = PrecipitationLiveInput {
                dt_secs: precip_dt,
                weather_wave: ctx.weather_wave,
                under_roof: ctx.under_roof,
                wind_y: ctx.rain_wind_y,
                vehicle_speed_mps: player_vel.length() as f32,
                fog_palette_rgb: ctx.live_weather.fog_palette_rgb,
                brightness: wind_bright,
            };
            frame_precip_in = Some(precip_in);
            let cam_room = host.env.scene.camera_room;
            let marine = &self.marine;
            let tris = self.precipitation.step_and_render(
                engine,
                &mut self.assets,
                &host.env.scene.graph,
                common_clu,
                emit_ctx,
                &precip_in,
                Some(ctx.vfs),
                |px, py, ref_z| {
                    if ctx.fx_q.water_drops
                        && sea_is_active
                        && let Some(sz) = marine.sample_sea_height(px, py, ctx.frame_time)
                        && (sz - ref_z).abs() < 35.0
                    {
                        return Some((sz, true));
                    }
                    if ctx.fx_q.road_drops && !cam_room.is_null() {
                        let from = Vec3::new(px, py, ref_z + 18.0);
                        let to = Vec3::new(px, py, ref_z - 22.0);
                        if let Some(hit) = host.env.scene.query_scene(
                            SceneQueryKind::WheelGroundParts2,
                            None,
                            cam_room,
                            from,
                            to,
                            0.0,
                        ) && hit.normal.z > 0.45
                            && hit.point.z.is_finite()
                        {
                            return Some((hit.point.z, false));
                        }
                    }
                    None
                },
            )?;
            if tris > 0 {
                total_batches += 1;
            }
            // Retail `Weather_LampRain` ambient wind-blown leaves (`leave01..04`) &
            // wind dust/mist billows (`dust02`, `effects.cpp:9424-9509`): leaves suppressed
            // over active sea (`g_marine`), at high altitude (`>= 470 m`), and in desert/mountain rooms.
            let cur_mod = host.env.scene.camera_module.as_str();
            let suppress_leaves = anchor_pos.z >= 470.0
                || (sea_is_active
                    && self
                        .marine
                        .sample_sea_height(anchor_pos.x, anchor_pos.y, ctx.frame_time)
                        .is_some())
                || cur_mod.eq_ignore_ascii_case("aa")
                || cur_mod.eq_ignore_ascii_case("tr")
                || cur_mod.eq_ignore_ascii_case("db")
                || cur_mod.eq_ignore_ascii_case("ac");
            let wind_in = WindParticlesLiveInput {
                dt_secs: precip_dt,
                wind_y: ctx.rain_wind_y,
                weather_wave: ctx.weather_wave,
                under_roof: ctx.under_roof,
                suppress_leaves: suppress_leaves || !ctx.fx_q.wind_leaves,
                enabled: ctx.fx_q.wind_debris,
                anchor_pos,
                player_vel,
                heading_yaw: ctx.cam_yaw,
                brightness: wind_bright,
            };
            let wtris = self.wind_particles.step_and_render(
                engine,
                &mut self.assets,
                &host.env.scene.graph,
                common_clu,
                emit_ctx,
                &wind_in,
                Some(ctx.vfs),
            )?;
            if wtris > 0 {
                total_batches += 1;
            }
        }

        Ok((total_batches, frame_precip_in))
    }

    /// Pass 5.26: Retail `GameBase::RenderForeground` (`Foreground_object` -> `sun_g1` /
    /// `lens0..lens7` lens flare rings) drawn before the 3D cabin so A-pillars naturally occlude them.
    pub(super) fn render_foreground_lens_flare_pass(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
    ) -> Result<usize, RenderError> {
        let mut total_batches = 0usize;
        if let Some(fg_root) = self.foreground_root
            && !ctx.live_weather.sun_flare_hide_all
            && !ctx.live_weather.sun_flare_glow1_hidden
        {
            let base_layered = LayeredOverrides::single(ctx.base_overrides);
            let fg_vis = collect_visible_interpolated_with_overrides(
                &host.env.scene.graph,
                base_layered,
                fg_root,
                ctx.main_cam,
                1.0,
            );
            if !fg_vis.packets.is_empty() {
                let fg_compiled = compile_scene_draws_with_overrides(
                    &host.env.scene.graph,
                    base_layered,
                    &fg_vis,
                    None,
                    &[],
                    &[],
                    &[],
                    None,
                    ctx.compile_opts,
                    |c| self.assets.palette_for_cluster(c),
                    |c, idx| self.assets.tex_meta(c, idx),
                    |c, idx| self.assets.mask_dims(c, idx),
                );
                let fg_params = FrameRenderParams {
                    fog_override_disabled: true,
                    ..ctx.params
                };
                let stats = self.submitter.submit_compiled_frame(
                    engine,
                    &mut self.assets,
                    &host.env.scene.graph,
                    &fg_vis,
                    &fg_compiled,
                    &fg_params,
                    Some(ctx.vfs),
                )?;
                total_batches += stats.batches_submitted;
            }
        }

        Ok(total_batches)
    }

    /// Compute player side/top rear-view mirror anchor geometry in cab view.
    pub(super) fn compute_player_mirror_geom(
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        player_car: Option<TruckCarId>,
        player_interp_world: Option<Mat3x4>,
    ) -> Option<PlayerMirrorGeom> {
        if !ctx.in_free_cam
            && host.world.core.player_view.camera_mode_1400 == 0
            && ctx.native_w >= 160
            && ctx.native_h >= 120
        {
            player_car.and_then(|pcar| {
                let pv_car = host.world.core.vehicles.get(pcar)?;
                let pbody = host.world.core.fleet.get(pv_car.body)?;
                let rec = usize::try_from(pv_car.car_type)
                    .ok()
                    .and_then(|tidx| host.world.core.catalog.types.get(tidx))?;
                let passenger = pv_car.cab.is_some()
                    && host.world.core.catalog.types.category_of(pv_car.car_type) == Some(0);
                let side_mirror_passenger = passenger
                    && !cabin_has_truck_donor(&host.world.core.catalog.types, &rec.cab_cl_name);
                let p0 = rec
                    .point(0)
                    .map_or(Vec3::ZERO, |p| Vec3::new(p[0], p[1], p[2]));
                let p2 = rec.point(2).map_or(p0, |p| Vec3::new(p[0], p[1], p[2]));
                let d = host.world.core.player_view.camera_delta_556();
                let delta = Vec3::new(d[0], d[1], d[2]);
                let o = host.world.core.player_view.camera_origin_604();
                let cam_origin = Vec3::new(o[0], o[1], o[2]);
                let player_visual_world = player_interp_world
                    .unwrap_or_else(|| pbody.item.mat692.mul_mat(&pbody.item.mat500));
                let outward_x = side_mirror_outward_offset(passenger, rec.bbox_size[0]);
                let neck_left_deg = sanitize_neck_angle_deg(rec.gauge_params_2056[15], true);
                let neck_right_deg = sanitize_neck_angle_deg(rec.gauge_params_2056[21], false);
                Some(PlayerMirrorGeom {
                    passenger,
                    side_mirror_passenger,
                    bbox_width_m: rec.bbox_size[0],
                    p0,
                    p2,
                    delta,
                    cam_origin,
                    player_visual_world,
                    outward_x,
                    neck_left_deg,
                    neck_right_deg,
                })
            })
        } else {
            None
        }
    }

    /// Returns the active non-`.glb` cabin shell (`Cylinder` or `Cube`) used to depth-lock
    /// Modern 3D side mirrors against head-sway parallax, lazily populating `retail_cylinder_cache`
    /// read-only from `graph` once per cabin so Pass 1.5 frame 0 matches Pass 5.25b and Pass 5.5
    /// identically. Only decodes/rasterizes the retail 1° `CabinWindowMap` when
    /// `need_retail_window_map` is `true` (skipped when a `.glb` cabin owns both mirrors or a
    /// CubeMap cabin already provides its own `active_window_map()`).
    fn active_cabin_mirror_shell(
        &mut self,
        graph: &SceneGraph,
        cab_root: NodeId,
        vfs: Option<&dyn Vfs>,
        need_retail_window_map: bool,
    ) -> CabinMirrorShell {
        let info = self
            .retail_cylinder_cache
            .entry(cab_root)
            .or_insert_with(|| inspect_retail_cylinder_cabin(graph, cab_root));
        if need_retail_window_map && !info.window_map_built {
            info.window_map =
                build_retail_cabin_window_map(graph, cab_root, info.cab_radius, &self.assets, vfs);
            info.window_map_built = true;
        }
        let cab_radius = info.cab_radius;
        if !self.classic_mode && self.cubemap_cabin.has_active_cabin() {
            CabinMirrorShell::Cube {
                half_extent: cab_radius.max(0.5),
            }
        } else {
            CabinMirrorShell::Cylinder {
                radius: if cab_radius > 0.25 { cab_radius } else { 1.75 },
            }
        }
    }

    /// Returns the active cabin's 1° window transparency map (CubeMap PNG alpha when a CubeMap
    /// cabin is active, falling back to the cached retail `CABINES.B3D` cutout map).
    fn active_cabin_window_map(
        &self,
        cab_root: NodeId,
        use_cubemap: bool,
    ) -> Option<&openkor_render::CabinWindowMap> {
        let retail_wm = self
            .retail_cylinder_cache
            .get(&cab_root)
            .and_then(|info| info.window_map.as_ref());
        if use_cubemap {
            self.cubemap_cabin.active_window_map().or(retail_wm)
        } else {
            retail_wm
        }
    }

    /// Pass 1.5 (Deviation DEV-047): Frustum-culled offscreen `ForwardHemi` 3D RTT side-mirror
    /// passes executed strictly BEFORE main scene/prepass passes so the main MSAA pass never splits
    /// and both `.glb` `MirrorGlassL`/`MirrorGlassR` and shell-locked 3D retail mirror quads sample
    /// live perspective-correct reflections.
    pub(super) fn render_side_mirror_rtt_passes(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        mirror_ctx: &MirrorPassCtx<'_>,
        cab: &CabRenderInfo,
    ) -> Result<(usize, [bool; 2]), RenderError> {
        let Some(pm) = mirror_ctx.player_mirror else {
            return Ok((0, [false, false]));
        };
        let cab_proj_cam = VisibilityCamera {
            view_mat: cab.cab_view_mat,
            proj_mat: ctx.proj_mat,
            viewport_width: ctx.native_w as i32,
            viewport_height: ctx.native_h as i32,
            near_z: 0.05,
            far_z: 50.0,
            has_d3d_device: true,
            ..VisibilityCamera::default()
        };
        let cab_root_view = PortalViewState::from_camera(&cab_proj_cam);
        let cab_dev_vp = cab_root_view.to_device_viewport(
            &cab_root_view,
            [0, 0, ctx.native_w as i32, ctx.native_h as i32],
        );
        let (cab_view_4x4, _) = build_d3d_camera_matrices(
            &cab_root_view.cam_view_mat,
            &cab_root_view.proj_mat,
            cab_root_view.near_z,
            None,
        );
        let (glb_l_bounds, glb_r_bounds) = self.cabin_3d.active_mirror_bounds_for([
            cab.cam_origin.x,
            cab.cam_origin.y,
            cab.cam_origin.z,
        ]);
        let use_cubemap = !self.classic_mode && self.cubemap_cabin.has_active_cabin();
        let need_non_glb_mirror = glb_l_bounds.is_none() || glb_r_bounds.is_none();
        let mirror_shell = need_non_glb_mirror.then(|| {
            let need_retail_wm = !(use_cubemap && self.cubemap_cabin.active_window_map().is_some());
            self.active_cabin_mirror_shell(
                &host.env.scene.graph,
                cab.cab_root,
                Some(ctx.vfs),
                need_retail_wm,
            )
        });
        let left_remapped_pitch = if glb_r_bounds.is_none() {
            remapped_retail_mirror_pitch(
                pm.p0,
                pm.cam_origin,
                pm.bbox_width_m,
                pm.neck_left_deg,
                true,
                pm.side_mirror_passenger,
            )
        } else {
            None
        };
        let is_android = cfg!(target_os = "android");
        let mut total_batches = 0usize;
        let mut rendered = [false, false];

        let sides = [
            (
                0usize,
                SideMirrorSlot::Left,
                true,
                pm.p0,
                pm.neck_left_deg,
                glb_l_bounds,
            ),
            (
                1usize,
                SideMirrorSlot::Right,
                false,
                pm.p2,
                pm.neck_right_deg,
                glb_r_bounds,
            ),
        ];
        for (slot_idx, slot, is_left, off, neck_deg, glb_bounds) in sides {
            let side_sign = if is_left { -1.0_f32 } else { 1.0_f32 };
            let mounted_off = Vec3::new(off.x + side_sign * pm.outward_x, off.y, off.z);
            let (aabb_min, aabb_max, phys_w, phys_h) = if let Some((bmin, bmax)) = glb_bounds {
                let pw = (bmax[0] - bmin[0]).hypot(bmax[1] - bmin[1]).max(0.05);
                let ph = (bmax[2] - bmin[2]).max(0.05);
                (bmin, bmax, pw, ph)
            } else {
                let Some(shell) = mirror_shell else {
                    continue;
                };
                let cm_ov = if use_cubemap {
                    self.cubemap_cabin.active_mirror_override(is_left)
                } else {
                    None
                };
                let window_map = self.active_cabin_window_map(cab.cab_root, use_cubemap);
                let Some(q) = resolve_modern_side_mirror_quad(
                    off,
                    pm.cam_origin,
                    pm.bbox_width_m,
                    neck_deg,
                    is_left,
                    pm.side_mirror_passenger,
                    ctx.native_h,
                    shell,
                    cm_ov,
                    if is_left { None } else { left_remapped_pitch },
                    window_map,
                ) else {
                    continue;
                };
                (q.aabb.0, q.aabb.1, q.glass_w, q.glass_h)
            };
            if !aabb_intersects_clip_frustum(
                &cab_view_4x4,
                &cab_dev_vp.proj_4x4,
                aabb_min,
                aabb_max,
            ) {
                continue;
            }
            let (rtt_w, rtt_h) =
                side_mirror_rtt_size(self.graphics_preset, is_android, phys_h >= phys_w);
            engine.begin_side_mirror_pass(slot, rtt_w, rtt_h, ctx.weather_out.sky_clear_color);
            let mirror_forward_world =
                Mat3x4::translation(pm.delta + mounted_off).mul_mat(&pm.player_visual_world);
            let sub_res = self.render_mirror_subview(
                engine,
                host,
                ctx,
                mirror_ctx,
                MirrorSubviewSpec {
                    mirror_forward_world,
                    mirror_rect: ScissorRect {
                        x: 0,
                        y: 0,
                        width: rtt_w,
                        height: rtt_h,
                    },
                    unclipped_glass: None,
                    unclipped_fov_w: (phys_h / phys_w.max(1e-4)).clamp(0.25, 4.0),
                    hide_player: false,
                    use_forward_hemi: true,
                },
            );
            engine.end_side_mirror_pass();
            total_batches += sub_res?;
            rendered[slot_idx] = true;
        }
        Ok((total_batches, rendered))
    }

    /// Pass 5.25b: Cab side mirrors rendered before Pass 5.5 (3D cabin) so the A-pillar and door
    /// frame naturally occlude them.
    /// - `Classic` preset: preserves exact retail 2D screen-space scissor subviews + `m16\mirrL/R.msk`.
    /// - Modern presets (DEV-047): draws fixed physical-meter 3D quads sampling Pass 1.5 RTTs +
    ///   asymmetric sRGB `.msk` bezels for retail `CABINES.B3D` cabins (skipping any side owned by
    ///   an active `.glb` cabin's `MirrorGlassL`/`MirrorGlassR` mesh).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_cab_side_mirrors_pass(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        mirror_ctx: &MirrorPassCtx<'_>,
        cab: &CabRenderInfo,
        side_mirror_rendered: [bool; 2],
        ui_renderer: &mut Option<&mut UiRenderer>,
    ) -> Result<usize, RenderError> {
        let Some(pm) = mirror_ctx.player_mirror else {
            return Ok(0);
        };
        let mut total_batches = 0usize;
        // Project cab mirror anchors in native `(native_w, native_h)` space so `retail_side_mirror_rects`
        // keeps its `hi_res` threshold and bezel proportions invariant across render scales, then scale
        // the resulting rects into `(ctx.w, ctx.h)` for the `scene_hdr` subview & Pass 5.25b bezel.
        let cab_proj_cam = VisibilityCamera {
            view_mat: cab.cab_view_mat,
            proj_mat: ctx.proj_mat,
            viewport_width: ctx.native_w as i32,
            viewport_height: ctx.native_h as i32,
            near_z: 0.05,
            far_z: 50.0,
            has_d3d_device: true,
            ..VisibilityCamera::default()
        };
        let cab_root_view = PortalViewState::from_camera(&cab_proj_cam);
        let cab_dev_vp = cab_root_view.to_device_viewport(
            &cab_root_view,
            [0, 0, ctx.native_w as i32, ctx.native_h as i32],
        );
        let (cab_view_4x4, _) = build_d3d_camera_matrices(
            &cab_root_view.cam_view_mat,
            &cab_root_view.proj_mat,
            cab_root_view.near_z,
            None,
        );

        if !self.classic_mode {
            let (has_glb_l, has_glb_r) = self.cabin_3d.active_mirror_glass_flags();
            let need_non_glb_mirror =
                (!has_glb_l && side_mirror_rendered[0]) || (!has_glb_r && side_mirror_rendered[1]);
            if !need_non_glb_mirror {
                return Ok(0);
            }
            let use_cubemap = self.cubemap_cabin.has_active_cabin();
            let need_retail_wm = !(use_cubemap && self.cubemap_cabin.active_window_map().is_some());
            let mirror_shell = self.active_cabin_mirror_shell(
                &host.env.scene.graph,
                cab.cab_root,
                Some(ctx.vfs),
                need_retail_wm,
            );
            let window_map = self.active_cabin_window_map(cab.cab_root, use_cubemap);
            let px_vp = PixelViewport {
                x: 0,
                y: 0,
                width: ctx.w as i32,
                height: ctx.h as i32,
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let lg_vp = LogicalViewport {
                x: 0.0,
                y: 0.0,
                width: ctx.w as f32,
                height: ctx.h as f32,
            };
            let sides = [
                (
                    0usize,
                    SideMirrorSlot::Left,
                    true,
                    pm.p0,
                    pm.neck_left_deg,
                    has_glb_l,
                ),
                (
                    1usize,
                    SideMirrorSlot::Right,
                    false,
                    pm.p2,
                    pm.neck_right_deg,
                    has_glb_r,
                ),
            ];
            let left_remapped_pitch = remapped_retail_mirror_pitch(
                pm.p0,
                pm.cam_origin,
                pm.bbox_width_m,
                pm.neck_left_deg,
                true,
                pm.side_mirror_passenger,
            );
            for (slot_idx, slot, is_left, off, neck_deg, covered_by_glb) in sides {
                if covered_by_glb || !side_mirror_rendered[slot_idx] {
                    continue;
                }
                let Some(rtt_tex) = engine.side_mirror_texture_id(slot) else {
                    continue;
                };
                let cm_ov = if use_cubemap {
                    self.cubemap_cabin.active_mirror_override(is_left)
                } else {
                    None
                };
                let Some(quad) = resolve_modern_side_mirror_quad(
                    off,
                    pm.cam_origin,
                    pm.bbox_width_m,
                    neck_deg,
                    is_left,
                    pm.side_mirror_passenger,
                    ctx.native_h,
                    mirror_shell,
                    cm_ov,
                    if is_left { None } else { left_remapped_pitch },
                    window_map,
                ) else {
                    continue;
                };

                // 1. 3D fixed-meter RTT glass quad (`z_enable = false, z_write_enable = false` so
                //    Pass 5.5 retail `CABINES.B3D` A-pillars/doors still occlude it cleanly).
                let glass_verts = quad_corners_to_vertices(quad.glass_corners);
                let mut glass_st = Draw3DState {
                    is_rhw: false,
                    has_diffuse: false,
                    has_normal: false,
                    lighting_enable: false,
                    z_enable: false,
                    z_write_enable: false,
                    z_func: CompareFunc::Always,
                    cull_mode: CullMode::None,
                    primitive: PrimitiveType::TriangleList,
                    world_matrix: StageState::identity_matrix(),
                    view_matrix: cab_view_4x4,
                    proj_matrix: cab_dev_vp.proj_4x4,
                    pixel_viewport: px_vp,
                    logical_viewport: lg_vp,
                    unlit_tint_rgba: [1.0, 1.0, 1.0, 1.0],
                    ..Default::default()
                };
                glass_st.stages[0] = StageState {
                    texture: rtt_tex,
                    color_op: 2,   // SELECTARG1
                    color_arg1: 2, // TEXTURE
                    color_arg2: 0,
                    alpha_op: 1, // DISABLE
                    alpha_arg1: 2,
                    alpha_arg2: 0,
                    tex_coord_index: 0,
                    address_u: TexAddress::Clamp,
                    address_v: TexAddress::Clamp,
                    mag_filter: FilterMode::Linear,
                    min_filter: FilterMode::Linear,
                    mip_enabled: false,
                    ..StageState::default_stage(0)
                };
                engine.draw_3d(&glass_st, &glass_verts, None)?;
                total_batches += 1;

                // 2. Asymmetric sRGB `.msk` bezel quad strictly around the glass in the same plane.
                if let Some(ur) = ui_renderer.as_deref_mut()
                    && let Some((bezel_tex, _, _)) =
                        ur.get_or_upload_mask_srgb(engine, UiPackId::Esc16, quad.bezel_asset)
                {
                    let bezel_verts =
                        quad_corners_to_vertices_u_max(quad.bezel_corners, quad.bezel_u_max);
                    let mut bezel_st = Draw3DState {
                        alpha_blend_enable: true,
                        src_blend: BlendFactor::SrcAlpha,
                        dst_blend: BlendFactor::InvSrcAlpha,
                        alpha_test_enable: true,
                        alpha_func: CompareFunc::GreaterEqual,
                        alpha_ref: 16,
                        ..glass_st
                    };
                    bezel_st.stages[0].texture = bezel_tex;
                    bezel_st.stages[0].alpha_op = 2; // SELECTARG1 (TEXTURE)
                    engine.draw_3d(&bezel_st, &bezel_verts, None)?;
                    total_batches += 1;
                }
            }
            return Ok(total_batches);
        }

        let (vw_f, vh_f) = (ctx.native_w as f32, ctx.native_h as f32);
        let sx = (ctx.w as f32) / vw_f.max(1.0);
        let sy = (ctx.h as f32) / vh_f.max(1.0);
        let eff_look_yaw = self.effective_cab_look_yaw();
        let prefer_left = eff_look_yaw >= -0.15;
        let candidates = if prefer_left {
            [(true, pm.p0), (false, pm.p2)]
        } else {
            [(false, pm.p2), (true, pm.p0)]
        };
        for (is_left, off) in candidates {
            // Per-vehicle outward bracket offset along `±X` keeps truck mirrors clear of
            // the A-pillar in forward widescreen view while passenger cars stay snug.
            let side_sign = if is_left { -1.0_f32 } else { 1.0_f32 };
            let mounted_off = Vec3::new(off.x + side_sign * pm.outward_x, off.y, off.z);
            let cab_anchor = mounted_off - pm.cam_origin;
            if let Some((fx, fy)) = project_world_to_screen_min_w(
                &cab_view_4x4,
                &cab_dev_vp.proj_4x4,
                [cab_anchor.x, cab_anchor.y, cab_anchor.z],
                vw_f,
                vh_f,
                0.15,
            ) && let Some((native_frame_rect, native_mirror_rect, native_unclipped_glass, asset)) =
                retail_side_mirror_rects(
                    ctx.native_w,
                    ctx.native_h,
                    fx,
                    fy,
                    is_left,
                    ctx.xpyr,
                    eff_look_yaw,
                )
            {
                let mirror_rect = scale_scissor_rect(native_mirror_rect, sx, sy, ctx.w, ctx.h);
                if mirror_rect.width < 4 || mirror_rect.height < 4 {
                    continue;
                }
                let frame_rect = scale_ui_rect(native_frame_rect, sx, sy);
                let unclipped_glass = scale_ui_rect(native_unclipped_glass, sx, sy);
                let mirror_forward_world =
                    Mat3x4::translation(pm.delta + mounted_off).mul_mat(&pm.player_visual_world);
                let glass_aspect = unclipped_glass.h / unclipped_glass.w.max(1.0);
                total_batches += self.render_mirror_subview(
                    engine,
                    host,
                    ctx,
                    mirror_ctx,
                    MirrorSubviewSpec {
                        mirror_forward_world,
                        mirror_rect,
                        unclipped_glass: Some(unclipped_glass),
                        unclipped_fov_w: glass_aspect,
                        hide_player: false,
                        use_forward_hemi: false,
                    },
                )?;
                if let Some(ur) = ui_renderer.as_deref_mut() {
                    let mut bezel_dl =
                        UiDrawList::new(LogicalCanvas::full_viewport(ctx.w, ctx.h), false);
                    bezel_dl.image_rect(
                        UiImageRef::esc16(asset),
                        frame_rect,
                        None,
                        UiColor::WHITE,
                        true,
                        true,
                    );
                    ur.submit(engine, &bezel_dl);
                } else {
                    self.last_side_mirrors.push(SideMirrorOverlay {
                        frame_rect: native_frame_rect,
                        is_left,
                    });
                }
            }
        }

        Ok(total_batches)
    }

    /// Pass 5.5: 3D interior truck cabin (`COMMON/CABINES.B3D`, `Cab_Update` parity, or opt-in
    /// modular 3D `.glb` cabin via `Cabin3dBank`, DEV-047) when driving in Cab view.
    /// Traverses `&SceneGraph` strictly read-only using layered [`SceneOverrides`].
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_cab_interior_pass(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        cab: &CabRenderInfo,
        windscreen: Option<&WindscreenRainState>,
        clustered: Option<(&ClusteredFrameLights, &[LightDesc])>,
        side_mirror_rendered: [bool; 2],
    ) -> Result<usize, RenderError> {
        let graph = &host.env.scene.graph;
        let wheel_ang = if self.cam_feel.steering_wheel_deg <= 180 {
            cab.steer_pedal * core::f32::consts::FRAC_PI_2
        } else {
            self.cam_feel.steer_visual * self.cam_feel.steering_wheel_half_lock_rad()
        };

        // Opt-in modular 3D `.glb` cabin path (Modern presets only, Deviation DEV-047).
        if !self.classic_mode && self.cabin_3d.has_active_cabin() {
            return self.render_glb_cab_interior_pass(
                engine,
                host,
                ctx,
                cab,
                windscreen,
                clustered,
                side_mirror_rendered,
                wheel_ang,
            );
        }

        let mut cab_ov = SceneOverrides::default();
        let glass_key_node = graph.find_by_name("GlassKey");
        let wiper_spaces = [
            graph.find_by_name("WiperSpace"),
            graph.find_by_name("Wiper1Space"),
            graph.find_by_name("Wiper2Space"),
        ];
        let wiper_meshes = [
            graph.find_by_name("Wiper"),
            graph.find_by_name("Wiper1"),
            graph.find_by_name("Wiper2"),
            graph.find_by_name("WWiper"),
            graph.find_by_name("WWiper1"),
            graph.find_by_name("WWiper2"),
        ];

        cab_ov.set_hidden(cab.cab_root, false);
        for id in wiper_meshes.into_iter().flatten() {
            cab_ov.set_hidden(id, false);
        }
        if let Some(ws) = windscreen {
            if let Some(gid) = glass_key_node {
                cab_ov.set_switch(graph, gid, i32::from(ws.show_glass()));
            }
            let wiper_ry = Mat3x4::rotation_y(cab.interp_wiper_rot_y);
            for sid in wiper_spaces.into_iter().flatten() {
                if let Some(rest_mat) = graph.node_local_matrix(sid) {
                    cab_ov.set_matrix(graph, sid, wiper_ry.mul_mat(&rest_mat));
                }
            }
        }
        if let Some(rid) = cab.rule_node
            && let Some(rest_rule) = graph.node_local_matrix(rid)
        {
            // Deviation DEV-043: configurable multi-turn steering wheel (540/720/900 deg);
            // 180 deg preserves exact retail ±90 deg pedal mapping.
            let rz = Mat3x4::rotation_z(wheel_ang);
            cab_ov.set_matrix(graph, rid, rz.mul_mat(&rest_rule));
        }
        for (nid_opt, angle) in [
            (cab.tacho_node, cab.tacho_ang),
            (cab.speed_node, cab.speed_ang),
            (cab.fuel_node, cab.fuel_ang),
        ] {
            if let Some(nid) = nid_opt
                && let Some(rest_mat) = graph.node_local_matrix(nid)
            {
                let ry = Mat3x4::rotation_y(angle);
                cab_ov.set_matrix(graph, nid, ry.mul_mat(&rest_mat));
            }
        }
        if let Some(did) = cab.damage_fc_node {
            cab_ov.set_switch(graph, did, cab.damage_fc_slot);
        }
        let rd_slot = i32::from(cab.radar_active);
        let rd_lamp_slot = if cab.radar_active && cab.radar_signal > 0.0 {
            self.last_radar_lamp_slot
        } else {
            0
        };
        if let Some(id) = cab.rd_key_node {
            cab_ov.set_switch(graph, id, rd_slot);
        }
        if let Some(id) = cab.rd_lamp_node {
            cab_ov.set_switch(graph, id, rd_lamp_slot);
        }
        // Drive all 10 retail interior dashboard switches (`Dash_Setup` / `Car_SetGauges`):
        // `GearKey`, `AvtoKey` (inverted!), `ParkKey`, `FuelLampKey`, `TrailerKey`, and
        // `KMeter4Key..KMeter0Key` (reversed odometer digits).
        let dash_parts = *self
            .cab_dash_cache
            .entry(cab.cab_root)
            .or_insert_with(|| resolve_cab_dashboard_parts(graph, cab.cab_root));
        if let Some(ss) = host.world.vehicle_sound_snapshot(cab.player_car) {
            let has_trailer = cab.has_trailer;
            let od = compute_odometer_digits(ss.odo_20980, true);
            let pairs = [
                (dash_parts.gear_key, ss.gear_20996),
                (dash_parts.avto_key, i32::from(ss.auto_gearbox_21024 == 0)),
                (dash_parts.park_key, ss.cab_handbrake_15440),
                (dash_parts.fuel_lamp_key, i32::from(ss.fuel_20988 < 0.1)),
                (dash_parts.trailer_key, i32::from(has_trailer)),
                (dash_parts.kmeter_keys[4], od[0]),
                (dash_parts.kmeter_keys[3], od[1]),
                (dash_parts.kmeter_keys[2], od[2]),
                (dash_parts.kmeter_keys[1], od[3]),
                (dash_parts.kmeter_keys[0], od[4]),
            ];
            for (opt_id, slot) in pairs {
                if let Some(sid) = opt_id {
                    cab_ov.set_switch(graph, sid, slot);
                }
            }
        }

        let show_rain_glass = windscreen.is_some_and(WindscreenRainState::show_glass);
        let use_cubemap = !self.classic_mode && self.cubemap_cabin.has_active_cabin();
        if !self.classic_mode && (show_rain_glass || use_cubemap) {
            let info = self
                .retail_cylinder_cache
                .entry(cab.cab_root)
                .or_insert_with(|| inspect_retail_cylinder_cabin(graph, cab.cab_root));
            if show_rain_glass
                && let (Some(sp_id), Some(cg)) = (info.glass_space_node, info.curved_glass.as_ref())
            {
                // Deviation DEV-050: override degenerate zero-`front` `*GlassSpace` BEFORE visibility
                // and compilation so culling and `batch.world_mat` stay non-degenerate.
                cab_ov.set_matrix(graph, sp_id, cg.restored_glass_to_cab);
            }
        }

        let layered = LayeredOverrides::layered(ctx.base_overrides, &cab_ov);
        engine.clear(ClearFlags::DEPTH, [0.0, 0.0, 0.0, 0.0], 1.0, None);
        // Retail `Cab_Update` (`src/truck/vehicle.cpp:1162-1168`): daylight cab ambient.
        let k = retail_cab_daylight_scale(cab.weather_hour);
        let cab_cam = VisibilityCamera {
            view_mat: cab.cab_view_mat,
            proj_mat: ctx.proj_mat,
            viewport_width: ctx.w as i32,
            viewport_height: ctx.h as i32,
            near_z: 0.05,
            far_z: 50.0,
            has_d3d_device: true,
            fog_start: 1000.0,
            fog_end: 2000.0,
            fog_palette_idx: ctx.weather_out.fog_scope.fog_palette_idx,
            ambient: [k, k, k],
            ..VisibilityCamera::default()
        };
        let cab_extra_lights = if !self.classic_mode {
            Vec::new()
        } else {
            let mut cab_sun = ctx.weather_out.directional_light;
            let local_sd = cab_sun.direction.transform_dir(&cab.truck_inv_rot);
            if local_sd.length() > 1e-4 {
                cab_sun.direction = local_sd.normalized();
            }
            vec![cab_sun]
        };
        let vis = collect_visible_interpolated_with_overrides(
            graph,
            layered,
            cab.cab_root,
            &cab_cam,
            ctx.eff_alpha,
        );
        // Match retail `Cab_Update` (`src/truck/vehicle.cpp:1160`): forward `sub_model`
        // into `pb548->v84` so the interior hood (`DamageFCKey` -> `Zil_kapot1..4`)
        // matches the truck's active paint color!
        let mut cab_compile_opts = DrawCompileOptions {
            frame_time: ctx.frame_time,
            camera_world_pos: Vec3::ZERO,
            camera_yaw: 0.0,
            ..DrawCompileOptions::default()
        };
        cab_compile_opts.material_caps.quality_level =
            usize::try_from(cab.cab_sub_model).unwrap_or(0);
        let mut compiled = compile_scene_draws_with_overrides(
            graph,
            layered,
            &vis,
            None,
            &[],
            &[],
            &cab_extra_lights,
            None,
            &cab_compile_opts,
            |c| self.assets.palette_for_cluster(c),
            |c, idx| self.assets.tex_meta(c, idx),
            |c, idx| self.assets.mask_dims(c, idx),
        );
        // Deviation DEV-050: swap the protruding flat retail `Glass` quad read-only to the cached
        // `32×8` curved cylinder mesh with live per-frame `env_kind == 3` refraction `uv1`.
        if show_rain_glass
            && !self.classic_mode
            && let Some(info) = self.retail_cylinder_cache.get(&cab.cab_root)
            && let (Some(mesh_id), Some(cg)) = (info.glass_mesh_node, info.curved_glass.as_ref())
        {
            let cab_view_proj = cab.cab_view_mat.mul_mat(&ctx.proj_mat);
            for batch in &mut compiled.batches {
                if batch.node == Some(mesh_id) {
                    let vertices =
                        eval_curved_cylinder_glass_vertices(cg, &cab_view_proj, 0xFFFF_FFFF);
                    batch.geometry = SceneBatchGeometry::Dynamic {
                        vertices,
                        indices: cg.indices.clone(),
                    };
                }
            }
        }
        // Retail `*Cab` nodes list non-Z-buffered (`z_enable = false`) interior layers
        // front-to-back (`*Rule` steering wheel first, dashboard/wipers/hood last);
        // reversing draws them in exact back-to-front painter's order so the steering
        // wheel sits cleanly in front of the dashboard and gauges.
        compiled.batches.reverse();
        let backlight = if !self.classic_mode {
            compute_cab_backlight_intensity(cab.weather_hour, cab.headlight_mode)
        } else {
            0.0
        };
        let cab_params = FrameRenderParams {
            fog_override_disabled: true,
            disable_shadows: true,
            emissive_gain_override: (!self.classic_mode).then_some(backlight * 1.4),
            ..ctx.params
        };
        let stats = if !self.classic_mode {
            // Deviations DEV-034 / DEV-050: enter `ForwardHemi` unconditionally across all
            // non-`Classic` presets (including `Custom` with `clustered_lighting = false`) so
            // retail sidecar PBR (`_normal`, `_roughness`, `_emissive`) and warm night fill work.
            let kf = k as f32;
            let CabForwardHemiLighting {
                sky_ambient: sky_cab,
                ground_ambient: gnd_cab,
                hemi_up,
                directional_lights: cab_dirs,
                local_lights: mut cab_locals,
            } = build_cab_forward_hemi_lighting(ctx, cab, clustered, kf);
            if backlight > 1e-3 && cab_locals.len() < 16 {
                cab_locals.push(LightDesc {
                    kind: LightType::Point,
                    position: [0.0, 0.25, 0.55],
                    direction: [0.0, 1.0, 0.0],
                    diffuse: [0.20 * backlight, 0.176 * backlight, 0.144 * backlight, 1.0],
                    ambient: [0.0; 4],
                    attenuation: [1.0, 0.25, 0.15],
                    range: 2.8,
                    falloff: 1.0,
                    theta: 0.0,
                    phi: 0.0,
                    grazing_lift: 0.0,
                    shadow_slot: -1,
                    shadow_strength: 0.0,
                });
            }
            engine.begin_forward_hemi_view(&ForwardHemiViewDesc {
                sky_ambient: sky_cab,
                ground_ambient: gnd_cab,
                hemi_up,
                directional_lights: &cab_dirs,
                local_lights: &cab_locals,
            });
            let cab_root_view = PortalViewState::from_camera(&cab_cam);
            let cab_dev_vp = cab_root_view
                .to_device_viewport(&cab_root_view, [0, 0, ctx.w as i32, ctx.h as i32]);
            let (cab_view_4x4, _) = build_d3d_camera_matrices(
                &cab_root_view.cam_view_mat,
                &cab_root_view.proj_mat,
                cab_root_view.near_z,
                None,
            );
            let cab_px_vp = PixelViewport {
                x: cab_dev_vp.rect[0],
                y: cab_dev_vp.rect[1],
                width: cab_dev_vp.rect[2],
                height: cab_dev_vp.rect[3],
                min_depth: 0.0,
                max_depth: 1.0,
            };
            let cab_logical_vp = LogicalViewport::new(0.0, 0.0, ctx.w as f32, ctx.h as f32);
            let floor_skirt_state = self
                .retail_cylinder_cache
                .get(&cab.cab_root)
                .filter(|info| info.cab_radius > 0.25 && info.cyl_z_min < -0.05)
                .map(|info| openkor_render::CabinFloorSkirtFrameState {
                    view_matrix: cab_view_4x4,
                    proj_matrix: cab_dev_vp.proj_4x4,
                    viewport: cab_px_vp,
                    logical_viewport: cab_logical_vp,
                    cab_radius: info.cab_radius,
                    cyl_z_min: info.cyl_z_min,
                });
            if use_cubemap && let Some(info) = self.retail_cylinder_cache.get(&cab.cab_root) {
                // Deviation DEV-051: suppress only the retail cylinder shell (`cylinder_mesh_nodes`)
                // and sandwich CubeMap faces strictly between back nodes (hood/wipers/curved glass)
                // and front nodes (`RadarDetector`, gauge needles, `*Rule` steering wheel).
                let first_cyl = compiled.batches.iter().position(|b| {
                    b.node
                        .is_some_and(|n| info.cylinder_mesh_nodes.contains(&n))
                });
                let mut back_batches = Vec::with_capacity(compiled.batches.len());
                let mut front_batches = Vec::with_capacity(compiled.batches.len());
                match first_cyl {
                    Some(fc) => {
                        for (idx, batch) in compiled.batches.into_iter().enumerate() {
                            if batch
                                .node
                                .is_some_and(|n| info.cylinder_mesh_nodes.contains(&n))
                            {
                                continue;
                            }
                            if idx < fc {
                                back_batches.push(batch);
                            } else {
                                front_batches.push(batch);
                            }
                        }
                    }
                    None => {
                        for batch in compiled.batches {
                            if batch
                                .node
                                .is_some_and(|n| info.front_mesh_nodes.contains(&n))
                            {
                                front_batches.push(batch);
                            } else {
                                back_batches.push(batch);
                            }
                        }
                    }
                }
                let sprites_2d = compiled.sprites_2d;
                let back_frame = CompiledSceneFrame {
                    batches: back_batches,
                    sprites_2d: Vec::new(),
                };
                let front_frame = CompiledSceneFrame {
                    batches: front_batches,
                    sprites_2d,
                };
                let cube_state = CubeMapCabinFrameState {
                    view_matrix: cab_view_4x4,
                    proj_matrix: cab_dev_vp.proj_4x4,
                    viewport: cab_px_vp,
                    logical_viewport: cab_logical_vp,
                    half_extent: info.cab_radius.max(0.5),
                    backlight_intensity: backlight,
                };
                let mut run_cubemap_seq = || -> Result<usize, RenderError> {
                    let mut total = 0usize;
                    if !back_frame.batches.is_empty() {
                        total += self
                            .submitter
                            .submit_compiled_frame(
                                engine,
                                &mut self.assets,
                                graph,
                                &vis,
                                &back_frame,
                                &cab_params,
                                Some(ctx.vfs),
                            )?
                            .batches_submitted;
                    }
                    if let Some(ref skirt) = floor_skirt_state {
                        total += openkor_render::render_cabin_floor_skirt(engine, skirt)?;
                    }
                    total += self.cubemap_cabin.render(engine, &cube_state)?;
                    if !front_frame.batches.is_empty() || !front_frame.sprites_2d.is_empty() {
                        total += self
                            .submitter
                            .submit_compiled_frame(
                                engine,
                                &mut self.assets,
                                graph,
                                &vis,
                                &front_frame,
                                &cab_params,
                                Some(ctx.vfs),
                            )?
                            .batches_submitted;
                    }
                    Ok(total)
                };
                let res = run_cubemap_seq();
                engine.end_forward_hemi_view();
                res?
            } else {
                let mut run_retail_seq = || -> Result<usize, RenderError> {
                    let mut total = 0usize;
                    if let Some(ref skirt) = floor_skirt_state {
                        total += openkor_render::render_cabin_floor_skirt(engine, skirt)?;
                    }
                    total += self
                        .submitter
                        .submit_compiled_frame(
                            engine,
                            &mut self.assets,
                            graph,
                            &vis,
                            &compiled,
                            &cab_params,
                            Some(ctx.vfs),
                        )?
                        .batches_submitted;
                    Ok(total)
                };
                let res = run_retail_seq();
                engine.end_forward_hemi_view();
                res?
            }
        } else {
            self.submitter
                .submit_compiled_frame(
                    engine,
                    &mut self.assets,
                    graph,
                    &vis,
                    &compiled,
                    &cab_params,
                    Some(ctx.vfs),
                )?
                .batches_submitted
        };
        Ok(stats)
    }

    /// Pass 5.5 (Modern `.glb` branch, Deviation DEV-047): renders an opt-in depth-tested 3D `.glb`
    /// cabin inside `CabMsaa` with unconditional `ForwardHemi` PBR lighting (including `Custom`
    /// presets with `clustered_lighting = false`), optional `interior_point_light`, hybrid
    /// `retail_b3d` hood/wipers (`z_enable/z_write/LessEqual`), live `MirrorGlassL/R` RTT binding,
    /// and dynamic `Glass` raindrop refraction.
    #[allow(clippy::too_many_arguments)]
    fn render_glb_cab_interior_pass(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        cab: &CabRenderInfo,
        windscreen: Option<&WindscreenRainState>,
        clustered: Option<(&ClusteredFrameLights, &[LightDesc])>,
        side_mirror_rendered: [bool; 2],
        wheel_ang: f32,
    ) -> Result<usize, RenderError> {
        let graph = &host.env.scene.graph;
        engine.clear(ClearFlags::DEPTH, [0.0, 0.0, 0.0, 0.0], 1.0, None);

        let k = retail_cab_daylight_scale(cab.weather_hour);
        let kf = k as f32;
        let backlight_intensity =
            compute_cab_backlight_intensity(cab.weather_hour, cab.headlight_mode);

        let cab_cam = VisibilityCamera {
            view_mat: cab.cab_view_mat,
            proj_mat: ctx.proj_mat,
            viewport_width: ctx.w as i32,
            viewport_height: ctx.h as i32,
            near_z: 0.05,
            far_z: 50.0,
            has_d3d_device: true,
            fog_start: 1000.0,
            fog_end: 2000.0,
            fog_palette_idx: ctx.weather_out.fog_scope.fog_palette_idx,
            ambient: [k, k, k],
            ..VisibilityCamera::default()
        };
        let cab_root_view = PortalViewState::from_camera(&cab_cam);
        let cab_dev_vp =
            cab_root_view.to_device_viewport(&cab_root_view, [0, 0, ctx.w as i32, ctx.h as i32]);
        let (cab_view_4x4, _) = build_d3d_camera_matrices(
            &cab_root_view.cam_view_mat,
            &cab_root_view.proj_mat,
            cab_root_view.near_z,
            None,
        );

        let CabForwardHemiLighting {
            sky_ambient: sky_cab,
            ground_ambient: gnd_cab,
            hemi_up,
            directional_lights: cab_dirs,
            local_lights: mut cab_locals,
        } = build_cab_forward_hemi_lighting(ctx, cab, clustered, kf);

        let cab_origin_arr = [cab.cam_origin.x, cab.cam_origin.y, cab.cam_origin.z];
        if let Some(int_light) = self
            .cabin_3d
            .interior_point_light_for(backlight_intensity, cab_origin_arr)
        {
            if cab_locals.len() >= 16 {
                cab_locals.truncate(15);
            }
            cab_locals.push(int_light);
        }

        let ss = host.world.vehicle_sound_snapshot(cab.player_car);
        let gear = match ss.as_ref().map_or(0, |s| s.gear_20996) {
            g if g < 0 => CabinGear::Reverse,
            0 => CabinGear::Neutral,
            g => CabinGear::Forward(g.clamp(1, 9) as u8),
        };
        let cab_cluster = graph.node(cab.cab_root).map(|n| n.cluster);
        let glass_tex = cab_cluster
            .and_then(|c| {
                self.assets
                    .find_texture_index(c, "glass.txr")
                    .map(|i| (c, i))
            })
            .and_then(|(c, i)| self.assets.cached_texture_id(c, i, None));
        let glass_env_tex = windscreen.filter(|ws| ws.has_env_capture()).and_then(|_| {
            cab_cluster
                .and_then(|c| {
                    self.assets
                        .find_texture_index(c, "glass_env.txr")
                        .map(|i| (c, i))
                })
                .and_then(|(c, i)| self.assets.cached_texture_id(c, i, None))
        });
        let paint_rgb = host
            .world
            .core
            .vehicles
            .get(cab.player_car)
            .and_then(|v| host.mod_vehicles.get_by_car_type(v.car_type))
            .map(|e| e.paint_tint(cab.cab_sub_model))
            .unwrap_or(match cab.cab_sub_model {
                1 => [0.85, 0.24, 0.22],
                2 => [0.22, 0.56, 0.30],
                3 => [0.88, 0.78, 0.30],
                _ => [1.0, 1.0, 1.0],
            });

        let wipers_active = cab.interp_wiper_rot_y.abs() > 0.02;
        let shifter_norm = match gear {
            CabinGear::Reverse => 0.0,
            CabinGear::Neutral => 0.5,
            CabinGear::Forward(g) => (0.55 + f32::from(g) * 0.05).clamp(0.55, 1.0),
        };
        let temp_norm = if cab.ignition_on {
            (0.48 + 0.18 * cab.tacho_norm + 0.25 * cab.wear_norm).clamp(0.0, 1.0)
        } else {
            0.08
        };
        let oil_norm = if cab.ignition_on {
            (0.35 + 0.45 * cab.tacho_norm - 0.20 * cab.wear_norm).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let air_norm = if cab.ignition_on {
            (0.82 - if cab.brakes_on { 0.12 } else { 0.0 } - 0.15 * cab.wear_norm).clamp(0.2, 1.0)
        } else {
            0.55
        };

        let frame_state = Cabin3dFrameState {
            view_matrix: cab_view_4x4,
            proj_matrix: cab_dev_vp.proj_4x4,
            pixel_viewport: PixelViewport {
                x: 0,
                y: 0,
                width: ctx.w as i32,
                height: ctx.h as i32,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            logical_viewport: LogicalViewport {
                x: 0.0,
                y: 0.0,
                width: ctx.w as f32,
                height: ctx.h as f32,
            },
            vehicle_cam_origin: cab_origin_arr,
            wheel_angle_rad: wheel_ang,
            speed_norm: cab.speed_norm,
            tacho_norm: cab.tacho_norm,
            fuel_norm: cab.fuel_norm,
            temp_norm,
            oil_norm,
            air_norm,
            throttle_norm: cab.throttle_norm,
            brake_norm: cab.brake_norm,
            clutch_norm: cab.clutch_norm,
            shifter_norm,
            turn_stalk: 0.0,
            wiper_stalk: if wipers_active { 1.0 } else { 0.0 },
            wiper_rot_y: cab.interp_wiper_rot_y,
            damage_fc_slot: cab.damage_fc_slot,
            paint_rgb,
            backlight_intensity,
            show_glass: windscreen.is_some_and(WindscreenRainState::show_glass),
            glass_tex,
            glass_env_tex,
            mirror_l_tex: side_mirror_rendered[0]
                .then(|| engine.side_mirror_texture_id(SideMirrorSlot::Left))
                .flatten(),
            mirror_r_tex: side_mirror_rendered[1]
                .then(|| engine.side_mirror_texture_id(SideMirrorSlot::Right))
                .flatten(),
            ignition: cab.ignition_on,
            headlights: cab.headlight_mode > 0,
            high_beam: cab.headlight_mode >= 2,
            extra_lights: cab.extra_lights_on,
            fuel_low: ss.as_ref().is_some_and(|s| s.fuel_20988 < 0.1),
            handbrake: ss.as_ref().is_some_and(|s| s.cab_handbrake_15440 != 0),
            trailer: cab.has_trailer,
            auto_gearbox: ss.as_ref().is_some_and(|s| s.auto_gearbox_21024 != 0),
            radar_installed: cab.radar_active,
            radar_alert: cab.radar_active && cab.radar_signal > 0.0,
            abs_installed: cab.abs_installed,
            nitro_installed: cab.nitro_installed,
            nitro_active: cab.nitro_active,
            armor_installed: cab.armor_installed,
            engine_upgraded: cab.engine_upgraded,
            brakes_on: cab.brakes_on,
            reversing: cab.reversing,
            damage_high: cab.damage_high,
            turn_left: false,
            turn_right: false,
            hazard: false,
            parking_lights: cab.headlight_mode > 0,
            wipers_active,
            gear,
        };

        let hood_retail = self.cabin_3d.active_hood_mode() == Some(CabinPartMode::RetailB3d);
        let wipers_retail = self.cabin_3d.active_wipers_mode() == Some(CabinPartMode::RetailB3d);
        let mut cab_ov = SceneOverrides::default();
        if hood_retail && let Some(did) = cab.damage_fc_node {
            cab_ov.set_switch(graph, did, cab.damage_fc_slot);
        }
        if wipers_retail {
            for name in ["Wiper", "Wiper1", "Wiper2", "WWiper", "WWiper1", "WWiper2"] {
                if let Some(id) = graph.find_by_name(name) {
                    cab_ov.set_hidden(id, false);
                }
            }
            let wiper_ry = Mat3x4::rotation_y(cab.interp_wiper_rot_y);
            for name in ["WiperSpace", "Wiper1Space", "Wiper2Space"] {
                if let Some(sid) = graph.find_by_name(name)
                    && let Some(rest_mat) = graph.node_local_matrix(sid)
                {
                    cab_ov.set_matrix(graph, sid, wiper_ry.mul_mat(&rest_mat));
                }
            }
        }
        let layered = LayeredOverrides::layered(ctx.base_overrides, &cab_ov);
        let mut cab_compile_opts = DrawCompileOptions {
            frame_time: ctx.frame_time,
            camera_world_pos: Vec3::ZERO,
            camera_yaw: 0.0,
            ..DrawCompileOptions::default()
        };
        cab_compile_opts.material_caps.quality_level =
            usize::try_from(cab.cab_sub_model).unwrap_or(0);
        let cab_params = FrameRenderParams {
            fog_override_disabled: true,
            disable_shadows: true,
            ..ctx.params
        };
        let (hood_len, wiper_len) = if hood_retail || wipers_retail {
            let entry = self
                .cab_hybrid_roots_cache
                .entry(cab.cab_root)
                .or_insert_with(|| find_cab_hybrid_roots(graph, cab.cab_root));
            (entry.0.len(), entry.1.len())
        } else {
            (0, 0)
        };

        engine.begin_forward_hemi_view(&ForwardHemiViewDesc {
            sky_ambient: sky_cab,
            ground_ambient: gnd_cab,
            hemi_up,
            directional_lights: &cab_dirs,
            local_lights: &cab_locals,
        });

        let draw_res = (|| -> Result<usize, RenderError> {
            let mut total = 0usize;
            if hood_retail {
                for i in 0..hood_len {
                    let root = self.cab_hybrid_roots_cache[&cab.cab_root].0[i];
                    total += self.submit_hybrid_retail_cab_part(
                        engine,
                        graph,
                        layered,
                        root,
                        &cab_cam,
                        ctx.eff_alpha,
                        &cab_compile_opts,
                        &cab_params,
                        ctx.vfs,
                    )?;
                }
                // Clear cab depth after exterior retail hood so its rear lip (`Y < 1.75`)
                // never depth-clips through the 3D cabin dashboard (preserves retail painter order).
                engine.clear(ClearFlags::DEPTH, [0.0; 4], 1.0, None);
            }
            total += self
                .cabin_3d
                .render_opaque_and_cutout(engine, &frame_state)?;
            if wipers_retail {
                for i in 0..wiper_len {
                    let root = self.cab_hybrid_roots_cache[&cab.cab_root].1[i];
                    total += self.submit_hybrid_retail_cab_part(
                        engine,
                        graph,
                        layered,
                        root,
                        &cab_cam,
                        ctx.eff_alpha,
                        &cab_compile_opts,
                        &cab_params,
                        ctx.vfs,
                    )?;
                }
            }
            total += self.cabin_3d.render_translucent(engine, &frame_state)?;
            Ok(total)
        })();
        engine.end_forward_hemi_view();
        draw_res
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_hybrid_retail_cab_part(
        &mut self,
        engine: &mut RenderEngine,
        graph: &openkor_scene::SceneGraph,
        layered: LayeredOverrides<'_>,
        root: NodeId,
        cab_cam: &VisibilityCamera,
        eff_alpha: f32,
        compile_opts: &DrawCompileOptions,
        params: &FrameRenderParams,
        vfs: &dyn Vfs,
    ) -> Result<usize, RenderError> {
        let vis =
            collect_visible_interpolated_with_overrides(graph, layered, root, cab_cam, eff_alpha);
        if vis.packets.is_empty() {
            return Ok(0);
        }
        let mut compiled = compile_scene_draws_with_overrides(
            graph,
            layered,
            &vis,
            None,
            &[],
            &[],
            &[],
            None,
            compile_opts,
            |c| self.assets.palette_for_cluster(c),
            |c, idx| self.assets.tex_meta(c, idx),
            |c, idx| self.assets.mask_dims(c, idx),
        );
        // Override `CABINES.RES` `noz` so hybrid retail hood & wipers participate cleanly in the
        // Reversed-Z depth buffer alongside the 3D `.glb` cabin shell (Deviation DEV-047).
        for batch in &mut compiled.batches {
            batch.material.z_enable = true;
            batch.material.z_write_enable = true;
            batch.material.z_func = SceneCompareFunc::LessEqual;
        }
        let stats = self.submitter.submit_compiled_frame(
            engine,
            &mut self.assets,
            graph,
            &vis,
            &compiled,
            params,
            Some(vfs),
        )?;
        Ok(stats.batches_submitted)
    }

    /// Pass 5.6: Outside-cab chase-view 3D mini-panel (`Panel` / `PanelSpace`) rendered in
    /// bottom-left camera space. Traverses `&SceneGraph` strictly read-only via [`SceneOverrides`].
    pub(super) fn render_chase_panel_pass(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        player_car: Option<TruckCarId>,
        interp_player_gauges: Option<(f32, f32, f32, f32, f32, f32)>,
    ) -> Result<usize, RenderError> {
        let mut total_batches = 0usize;
        if !ctx.in_free_cam
            && host.world.core.player_view.camera_mode_1400 != 0
            && let Some(pcar) = player_car
            && let Some(ss) = host.world.vehicle_sound_snapshot(pcar)
            && let Some(v) = host.world.core.vehicles.get(pcar)
        {
            let graph = &host.env.scene.graph;
            if self.chase_panel_parts.is_none() {
                self.chase_panel_parts = resolve_chase_panel_parts(graph);
            }
            if let Some(cp) = self.chase_panel_parts {
                let mut panel_ov = SceneOverrides::default();
                panel_ov.set_hidden(cp.panel_root, false);
                let off = compute_chase_panel_local_offset(ctx.native_w, ctx.native_h);
                panel_ov.set_matrix(graph, cp.panel_space, Mat3x4::translation(off));
                let (_, interp_fwd_mps, interp_rpm, interp_fuel, _, _) = interp_player_gauges
                    .unwrap_or((
                        0.0,
                        ss.cab_fwd_speed_13104,
                        v.rpm2_20972,
                        v.fuel_20988,
                        0.0,
                        0.0,
                    ));
                let speed_kmh = interp_fwd_mps.abs() * 3.6;
                let tacho_rad = (interp_rpm * 0.094_247_78).clamp(0.0, 3.8);
                let speed_rad = (speed_kmh * 0.039_269_91).clamp(0.0, 4.7);
                let fuel_rad = (interp_fuel * 2.356_194_5).clamp(0.0, 2.5);
                for (opt_id, ang) in [
                    (cp.tacho_space, tacho_rad),
                    (cp.speed_space, speed_rad),
                    (cp.fuel_space, fuel_rad),
                ] {
                    if let Some(nid) = opt_id
                        && let Some(rest) = graph.node_local_matrix(nid)
                    {
                        panel_ov.set_matrix(graph, nid, Mat3x4::rotation_y(ang).mul_mat(&rest));
                    }
                }
                let od = compute_odometer_digits(ss.odo_20980, true);
                for (opt_id, slot) in [
                    (cp.switches.gear_key, ss.gear_20996),
                    (cp.switches.avto_key, i32::from(ss.auto_gearbox_21024 == 0)),
                    (cp.switches.park_key, ss.cab_handbrake_15440),
                    (cp.switches.fuel_lamp_key, i32::from(ss.fuel_20988 < 0.1)),
                    (cp.switches.kmeter_keys[4], od[0]),
                    (cp.switches.kmeter_keys[3], od[1]),
                    (cp.switches.kmeter_keys[2], od[2]),
                    (cp.switches.kmeter_keys[1], od[3]),
                    (cp.switches.kmeter_keys[0], od[4]),
                ] {
                    if let Some(sid) = opt_id {
                        panel_ov.set_switch(graph, sid, slot);
                    }
                }

                let layered = LayeredOverrides::layered(ctx.base_overrides, &panel_ov);
                engine.clear(ClearFlags::DEPTH, [0.0; 4], 1.0, None);
                // Deviation DEV-040: pin Pass 5.6 3D chase speedometer panel to retail `xpyr = 2.0`
                // so opt-in `unified_zoom` (`1.00..=2.40`) never shifts or clips the panel off-screen.
                let panel_aspect = (ctx.native_w as f32) / (ctx.native_h.max(1) as f32);
                let panel_cam = VisibilityCamera {
                    view_mat: Mat3x4::IDENTITY,
                    proj_mat: build_perspective_proj(2.0, 1.5, false, Some(panel_aspect)),
                    viewport_width: ctx.w as i32,
                    viewport_height: ctx.h as i32,
                    near_z: 0.05,
                    far_z: 20.0,
                    has_d3d_device: true,
                    fog_start: 1000.0,
                    fog_end: 2000.0,
                    fog_palette_idx: ctx.weather_out.fog_scope.fog_palette_idx,
                    ambient: [0.85, 0.85, 0.85],
                    ..VisibilityCamera::default()
                };
                let vis = collect_visible_interpolated_with_overrides(
                    graph,
                    layered,
                    cp.panel_root,
                    &panel_cam,
                    ctx.eff_alpha,
                );
                if !vis.packets.is_empty() {
                    let compiled = compile_scene_draws_with_overrides(
                        graph,
                        layered,
                        &vis,
                        None,
                        &[],
                        &[],
                        &[ctx.weather_out.directional_light],
                        None,
                        &DrawCompileOptions {
                            frame_time: ctx.frame_time,
                            ..DrawCompileOptions::default()
                        },
                        |c| self.assets.palette_for_cluster(c),
                        |c, idx| self.assets.tex_meta(c, idx),
                        |c, idx| self.assets.mask_dims(c, idx),
                    );
                    let panel_params = FrameRenderParams {
                        fog_override_disabled: true,
                        disable_shadows: true,
                        ..ctx.params
                    };
                    let stats = self.submitter.submit_compiled_frame(
                        engine,
                        &mut self.assets,
                        graph,
                        &vis,
                        &compiled,
                        &panel_params,
                        Some(ctx.vfs),
                    )?;
                    total_batches += stats.batches_submitted;
                }
            }
        }

        Ok(total_batches)
    }

    /// Pass 6: Top center rear-view mirror (`m16\mirrTL.msk`) drawn after Pass 5.5 (3D cabin)
    /// when `show_mirror` is enabled and looking forward (`|cab_look_yaw| < 0.15`).
    pub(super) fn render_top_mirror_pass(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        mirror_ctx: &MirrorPassCtx<'_>,
    ) -> Result<usize, RenderError> {
        let mut total_batches = 0usize;
        if self.should_show_top_mirror(
            !ctx.in_free_cam && host.world.core.player_view.camera_mode_1400 == 0,
        ) && ctx.native_w >= 160
            && ctx.native_h >= 120
        {
            let (mirror_forward_world, hide_player) = if let Some(pm) = mirror_ctx.player_mirror {
                let off = if pm.passenger {
                    (pm.p0 + pm.p2) * 0.5
                } else {
                    pm.p0
                };
                (
                    Mat3x4::translation(pm.delta + off).mul_mat(&pm.player_visual_world),
                    pm.passenger,
                )
            } else {
                (
                    Mat3x4::rotation_z(ctx.cam_yaw).mul_mat(&Mat3x4::translation(ctx.cam_pos)),
                    true,
                )
            };
            let (native_frame_rect, native_mirror_rect) =
                retail_top_mirror_rects(ctx.native_w, ctx.native_h, self.top_hud);
            self.last_top_mirror_rect = Some(native_frame_rect);
            let sx = (ctx.w as f32) / (ctx.native_w.max(1) as f32);
            let sy = (ctx.h as f32) / (ctx.native_h.max(1) as f32);
            let mirror_rect = scale_scissor_rect(native_mirror_rect, sx, sy, ctx.w, ctx.h);
            if mirror_rect.width >= 4 && mirror_rect.height >= 4 {
                let top_aspect = mirror_rect.height as f32 / mirror_rect.width.max(1) as f32;
                total_batches += self.render_mirror_subview(
                    engine,
                    host,
                    ctx,
                    mirror_ctx,
                    MirrorSubviewSpec {
                        mirror_forward_world,
                        mirror_rect,
                        unclipped_glass: None,
                        unclipped_fov_w: top_aspect,
                        hide_player,
                        use_forward_hemi: false,
                    },
                )?;
            }
        }

        Ok(total_batches)
    }

    /// Deviation DEV-035: Plans and renders active Sun/Moon Cascaded Shadow Map depth cascades
    /// strictly before `engine.clear()` and uploads [`openkor_render::CsmShadowUniforms`] for the
    /// upcoming main `ScenePass`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_csm_shadow_passes(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        main_proj_4x4: &[f32; 16],
        main_mvp: &Mat3x4,
        main_visible_trees: &BTreeSet<NodeId>,
        terrain_active_cluster: Option<ClusterId>,
        vehicle_items: &[VehicleRenderItem],
    ) -> Result<(), RenderError> {
        let light_dir = ctx.weather_out.directional_light.direction;
        let cam_basis = CsmCameraBasis::from_scene_camera(&ctx.main_cam.view_mat, main_proj_4x4);
        let plan = self.csm_cache.plan_frame(&CsmPlanInput {
            quality: self.shadow_quality,
            map_resolution: engine.effective_shadow_resolution(),
            camera: cam_basis,
            light_dir,
            is_night: ctx.live_weather.is_night,
            strength: ctx.csm_strength,
            fog_end: ctx.main_cam.fog_end as f32,
        });

        if self.shadow_quality == ShadowQuality::Off || plan.uniforms.shadow_meta[2] == 0 {
            self.last_csm_boxes.clear();
            engine.set_csm_shadow_uniforms(&plan.uniforms);
            return Ok(());
        }

        // Capture world-space 8-corner ortho bounds for each active cascade (`F11` 3D CSM wireframe).
        self.last_csm_boxes.clear();
        for task in plan.cascades.iter().take(plan.active_cascades) {
            if let Some(inv_lvp) = openkor_render::shaders::invert_mat4_f64(&task.light_view_proj) {
                let mut corners = [[0.0_f32; 3]; 8];
                const NDC: [[f32; 3]; 8] = [
                    [-1.0, -1.0, 0.0],
                    [1.0, -1.0, 0.0],
                    [1.0, 1.0, 0.0],
                    [-1.0, 1.0, 0.0],
                    [-1.0, -1.0, 1.0],
                    [1.0, -1.0, 1.0],
                    [1.0, 1.0, 1.0],
                    [-1.0, 1.0, 1.0],
                ];
                for (ci, &[nx, ny, nz]) in NDC.iter().enumerate() {
                    let w = super::mul_mat4_col_major_vec4(&inv_lvp, [nx, ny, nz, 1.0]);
                    let inv_w = if w[3].abs() > 1e-6 { 1.0 / w[3] } else { 1.0 };
                    corners[ci] = [w[0] * inv_w, w[1] * inv_w, w[2] * inv_w];
                }
                self.last_csm_boxes.push(corners);
            }
        }

        let map_cids: BTreeSet<ClusterId> = host
            .env
            .scene
            .mounted_map_clusters()
            .into_iter()
            .map(|(_, cid)| cid)
            .collect();
        let exclude_clusters: Vec<ClusterId> = host
            .env
            .scene
            .graph
            .clusters()
            .iter()
            .filter(|c| c.alive && !map_cids.contains(&c.id))
            .map(|c| c.id)
            .collect();

        let base_layered = LayeredOverrides::single(ctx.base_overrides);
        let light_view = build_light_aligned_view_state(light_dir);
        let horiz_light = Vec3::new(light_dir.x, light_dir.y, 0.0);
        let light_yaw = if horiz_light.length_sq() > 1e-6 {
            extract_camera_yaw(horiz_light.normalized())
        } else {
            0.0
        };

        // Prepare light-aligned `ENV/aa` foliage shadow geometry and cutout textures once per
        // frame (before the cascade loop) instead of re-running `place_plants_nearest` per cascade.
        let any_cascade_renders = plan
            .cascades
            .iter()
            .take(plan.active_cascades)
            .any(|t| t.render_this_frame);
        if any_cascade_renders
            && let Some(terrain_clu) = terrain_active_cluster
            && let Some(terrain) = self.terrain.as_mut()
        {
            terrain.prepare_shadow_foliage(
                engine,
                &mut self.assets,
                &host.env.scene.graph,
                terrain_clu,
                ctx.cam_pos,
                ctx.cam_yaw,
                light_yaw,
                Some(ctx.vfs),
            );
        }

        let far_lod_cam = if ctx.main_cam.lod_config.no_lod {
            Some(VisibilityCamera {
                lod_config: openkor_scene::LodConfig {
                    no_lod: false,
                    ..ctx.main_cam.lod_config
                },
                ..*ctx.main_cam
            })
        } else {
            None
        };
        // Cache each vehicle's compiled CSM shadow frame once across all cascades sharing `light_view`.
        let mut veh_shadow_cache: Vec<Option<Option<CompiledSceneFrame>>> =
            vec![None; vehicle_items.len()];
        for task in &plan.cascades {
            if !task.render_this_frame {
                continue;
            }
            // Far cascades (`layer >= 2`, >= 55 m) use retail LOD even when `no_lod` is enabled
            // so distant shadow texels (~0.25–0.5 m) do not compile max-detail meshes.
            let cascade_lod_cam = if task.layer >= 2 {
                far_lod_cam.as_ref().unwrap_or(ctx.main_cam)
            } else {
                ctx.main_cam
            };
            engine.begin_shadow_cascade(task.layer, &task.light_view_proj);
            self.submit_shadow_casters_for_frustum(
                engine,
                host,
                ctx,
                cascade_lod_cam,
                base_layered,
                &exclude_clusters,
                &task.ortho_planes,
                light_view,
                main_mvp,
                main_visible_trees,
                terrain_active_cluster,
                true,
                None,
                None,
                vehicle_items,
                Some(&mut veh_shadow_cache),
            )?;
            engine.end_shadow_cascade();
        }

        engine.set_csm_shadow_uniforms(&plan.uniforms);
        Ok(())
    }

    /// Deviation DEV-037: Plans and renders amortized (`1` face/frame, or synchronous 6-face on
    /// init/teleport/weather-flip/quality-change) `Rgba16Float` environment cubemap faces using
    /// read-only `ForwardHemi` lighting strictly BEFORE `engine.clear()`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_env_probe_passes(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        primary_room: Option<NodeId>,
        hoisted_clustered: Option<&(ClusteredFrameLights, Vec<LightDesc>)>,
        terrain_active_cluster: Option<ClusterId>,
        vehicle_items: &[VehicleRenderItem],
    ) -> Result<(), RenderError> {
        if self.reflection_quality == ReflectionQuality::Off {
            return Ok(());
        }
        let probe_res = engine.env_probe_resolution();
        if probe_res == 0 {
            return Ok(());
        }
        let probe_origin = if ctx.in_free_cam {
            ctx.cam_pos
        } else {
            ctx.cam_pos + Vec3::new(0.0, 0.0, 0.8)
        };
        let cam_inv = ctx.main_cam.view_mat.inverse();
        let cam_fwd = Vec3::new(cam_inv.m[3], cam_inv.m[4], cam_inv.m[5]);
        let plan = self.env_probe_cache.plan_frame(
            self.reflection_quality,
            probe_res,
            probe_origin,
            cam_fwd,
            ctx.live_weather.is_night,
            ctx.live_weather.stillness,
            ctx.main_cam.fog_start,
            ctx.main_cam.fog_end,
            ctx.main_cam.fog_palette_idx,
            ctx.main_cam.ambient,
        );
        if plan.tasks.is_empty() {
            return Ok(());
        }

        // Build `ForwardHemi` lighting for probe faces (falls back cleanly to hemisphere ambient +
        // weather directional light under `Custom` Classic-lighting + Reflections).
        let (sky_ambient, ground_ambient, dir_lights, local_lights) =
            if let Some((clustered, scene_lamps)) = hoisted_clustered {
                let mut candidates: Vec<(f64, usize, LightDesc)> = Vec::new();
                for (i, &l) in clustered
                    .dynamic_lights
                    .iter()
                    .chain(scene_lamps.iter())
                    .enumerate()
                {
                    if l.range <= 0.0 {
                        continue;
                    }
                    let d = Vec3::new(
                        l.position[0] - plan.origin.x,
                        l.position[1] - plan.origin.y,
                        l.position[2] - plan.origin.z,
                    );
                    let dist_sq = d.length_sq();
                    let max_d = f64::from(l.range) + 150.0;
                    if dist_sq <= max_d * max_d {
                        candidates.push((dist_sq, i, l));
                    }
                }
                candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let top_locals: Vec<LightDesc> =
                    candidates.into_iter().take(16).map(|(_, _, l)| l).collect();
                (
                    clustered.sky_ambient,
                    clustered.ground_ambient,
                    clustered.directional_lights.clone(),
                    top_locals,
                )
            } else {
                let (sky_amb, ground_amb) = compute_hemisphere_ambient(
                    ctx.live_weather.sky_amb_rgb,
                    ctx.live_weather.env_amb_rgb,
                    ctx.live_weather.is_night,
                    ctx.live_weather.lightning_flash,
                );
                let mut dirs = Vec::with_capacity(2);
                dirs.push(map_scene_light(&ctx.weather_out.directional_light));
                if let Some(ll) =
                    build_storm_lightning_directional_light(ctx.live_weather.lightning_flash, None)
                {
                    dirs.push(ll);
                }
                (sky_amb, ground_amb, dirs, Vec::new())
            };

        let hemi_desc = ForwardHemiViewDesc {
            sky_ambient,
            ground_ambient,
            hemi_up: [0.0, 0.0, 1.0],
            directional_lights: &dir_lights,
            local_lights: &local_lights,
        };
        let base_layered = LayeredOverrides::single(ctx.base_overrides);
        let probe_params = FrameRenderParams {
            win_rect: [0, 0, plan.resolution as i32, plan.resolution as i32],
            logical_size: (plan.resolution, plan.resolution),
            wireframe: false,
            fog_override_disabled: self.fog_disabled,
            is_sky_pass: false,
            disable_shadows: true,
            emissive_gain_override: None,
        };
        let extra_lights = [ctx.weather_out.directional_light];
        let map_cids: BTreeSet<ClusterId> = host
            .env
            .scene
            .mounted_map_clusters()
            .into_iter()
            .map(|(_, cid)| cid)
            .collect();

        for task in &plan.tasks {
            let (_, fwd, _) = env_probe_face_basis(task.face as usize);
            let face_yaw = extract_camera_yaw(fwd);
            let probe_compile_opts = DrawCompileOptions {
                frame_time: ctx.frame_time,
                camera_world_pos: plan.origin,
                camera_yaw: face_yaw,
                sky_rgb: Some(ctx.live_weather.sky_color_rgb),
                lit_procedural_trees: false,
                ..DrawCompileOptions::default()
            };

            engine.begin_forward_hemi_view(&hemi_desc);
            engine.begin_env_probe_face(task.face as u8, ctx.weather_out.sky_clear_color);

            let face_res = (|| -> Result<(), RenderError> {
                // 1. Sky dome anchored at `plan.origin` via read-only `SceneOverrides`.
                if let Some(sky_root) = self.sky_root {
                    let mut sky_ov = SceneOverrides::default();
                    if let Some((obs_id, mut obs_mat)) = ctx.observer_node_and_mat {
                        obs_mat.m[9] = plan.origin.x;
                        obs_mat.m[10] = plan.origin.y;
                        obs_mat.m[11] = plan.origin.z;
                        sky_ov.set_matrix(&host.env.scene.graph, obs_id, obs_mat);
                    }
                    let _ = self.submitter.render_sky_pass_with_overrides(
                        engine,
                        &mut self.assets,
                        &host.env.scene.graph,
                        LayeredOverrides::layered(ctx.base_overrides, &sky_ov),
                        sky_root,
                        self.sky_space,
                        self.sky_key,
                        &task.camera,
                        plan.origin,
                        ctx.weather_out.sky_idx,
                        None,
                        self.sky_zb,
                        self.sky_fun,
                        &probe_compile_opts,
                        &probe_params,
                        Some(ctx.vfs),
                    )?;
                }

                // 2. Terrain mesh (read-only, no dense grass clutter, leaves `last_solid_trees` untouched).
                if self.show_world_emitters
                    && let Some(terrain_clu) = terrain_active_cluster
                    && let Some(terrain) = self.terrain.as_mut()
                {
                    let emit_ctx = WorldEmitterCamera {
                        camera: &task.camera,
                        camera_world_pos: plan.origin,
                        camera_yaw: face_yaw,
                        fog_scope: ctx.weather_out.fog_scope,
                        global_lights: &extra_lights,
                        frame_time_secs: ctx.frame_time,
                        params: probe_params,
                    };
                    let _ = terrain.render_terrain_and_foliage(
                        engine,
                        &mut self.assets,
                        &host.env.scene.graph,
                        terrain_clu,
                        &emit_ctx,
                        false,
                        false,
                        Some(ctx.vfs),
                    )?;
                }

                // 3. Map rooms within `ENV_PROBE_MAX_ROOM_DIST_M` intersecting this face's 90°
                //    frustum, sorted nearest-first with per-face `drawn_rooms` deduplication so
                //    portal-connected rooms are never submitted `O(R²)` times and non-map clusters
                //    (`COMMON`, `TRUCKS`, `CABINES`, sky) are excluded.
                let mut room_candidates: Vec<(bool, f64, NodeId)> = self
                    .room_caster_spheres
                    .iter()
                    .filter_map(|(&rid, sph)| {
                        if Some(rid) == self.sky_root {
                            return None;
                        }
                        let node = host.env.scene.graph.node(rid)?;
                        if !node.alive || !map_cids.contains(&node.cluster) {
                            return None;
                        }
                        let surf_dist = (sph.center - plan.origin).length() - f64::from(sph.radius);
                        if surf_dist > ENV_PROBE_MAX_ROOM_DIST_M
                            || !frustum_intersects_sphere(
                                &task.frustum_planes,
                                sph.center,
                                sph.radius,
                            )
                        {
                            return None;
                        }
                        Some((primary_room != Some(rid), surf_dist, rid))
                    })
                    .collect();
                room_candidates.sort_by(|a, b| {
                    a.0.cmp(&b.0)
                        .then_with(|| a.1.total_cmp(&b.1))
                        .then_with(|| a.2.cmp(&b.2))
                });

                let mut drawn_rooms: BTreeSet<NodeId> = BTreeSet::new();
                let mut face_rooms: Vec<(VisibilityFrame, CompiledSceneFrame)> = Vec::new();
                for (_, _, rid) in room_candidates {
                    if drawn_rooms.contains(&rid) {
                        continue;
                    }
                    let mut vis = collect_visible_interpolated_with_overrides(
                        &host.env.scene.graph,
                        base_layered,
                        rid,
                        &task.camera,
                        ctx.eff_alpha,
                    );
                    // Skip mirror-portal geometry, already-submitted portal-linked rooms, and tiny
                    // `< ENV_PROBE_MIN_CLUTTER_DIST_M` clutter near the probe origin.
                    vis.packets.retain(|pkt| {
                        if pkt.mirror_parity {
                            return false;
                        }
                        let pkt_root = host.env.scene.graph.node_root(pkt.node);
                        if drawn_rooms.contains(&pkt_root) {
                            return false;
                        }
                        if let Some(node) = host.env.scene.graph.node(pkt.node) {
                            let wcenter = node.sphere.center.transform_point(&pkt.world_mat);
                            let dist = (wcenter - plan.origin).length();
                            !(dist < ENV_PROBE_MIN_CLUTTER_DIST_M && node.sphere.radius < 2.5)
                        } else {
                            true
                        }
                    });
                    drawn_rooms.insert(rid);
                    drawn_rooms.extend(vis.visited_rooms.iter().copied());
                    for pkt in &vis.packets {
                        drawn_rooms.insert(host.env.scene.graph.node_root(pkt.node));
                    }
                    if vis.packets.is_empty() {
                        continue;
                    }
                    let compiled = compile_scene_draws_with_overrides(
                        &host.env.scene.graph,
                        base_layered,
                        &vis,
                        None,
                        &[],
                        &[],
                        &extra_lights,
                        None,
                        &probe_compile_opts,
                        |c| self.assets.palette_for_cluster(c),
                        |c, idx| self.assets.tex_meta(c, idx),
                        |c, idx| self.assets.mask_dims(c, idx),
                    );
                    face_rooms.push((vis, compiled));
                }
                if !face_rooms.is_empty() {
                    let room_refs: Vec<(&VisibilityFrame, &CompiledSceneFrame)> =
                        face_rooms.iter().map(|(v, f)| (v, f)).collect();
                    let _ = self.submitter.submit_compiled_frames_masked(
                        engine,
                        &mut self.assets,
                        &host.env.scene.graph,
                        &room_refs,
                        &probe_params,
                        Some(ctx.vfs),
                        SubmitPassMask::All,
                    )?;
                }

                // 4. Nearby AI vehicles & hitched trailer (excluding player's own tractor).
                let probe_root_view = PortalViewState::from_camera(&task.camera);
                let probe_dev_vp =
                    probe_root_view.to_device_viewport(&probe_root_view, probe_params.win_rect);
                let (probe_view_4x4, _) = build_d3d_camera_matrices(
                    &probe_root_view.cam_view_mat,
                    &probe_root_view.proj_mat,
                    probe_root_view.near_z,
                    None,
                );
                for item in vehicle_items {
                    if item.is_player {
                        continue;
                    }
                    let car_pos = Vec3::new(
                        item.visual_world_mat.m[9],
                        item.visual_world_mat.m[10],
                        item.visual_world_mat.m[11],
                    );
                    if (car_pos - plan.origin).length_sq() > 180.0 * 180.0
                        || !frustum_intersects_sphere(&task.frustum_planes, car_pos, 18.0)
                    {
                        continue;
                    }
                    if let Some((mod_id, entry)) = self.ready_mod_vehicle(host, item) {
                        let st = self.build_vehicle_3d_draw_state(
                            host,
                            item,
                            entry,
                            probe_view_4x4,
                            probe_dev_vp.proj_4x4,
                            PixelViewport {
                                x: probe_dev_vp.rect[0],
                                y: probe_dev_vp.rect[1],
                                width: probe_dev_vp.rect[2],
                                height: probe_dev_vp.rect[3],
                                min_depth: 0.0,
                                max_depth: 1.0,
                            },
                            LogicalViewport::new(
                                0.0,
                                0.0,
                                plan.resolution as f32,
                                plan.resolution as f32,
                            ),
                            None,
                            false,
                            true,
                            &extra_lights,
                            ctx.live_weather.env_amb_rgb,
                        );
                        let _ = self.vehicle_3d.render_opaque(engine, mod_id, &st)?;
                        let _ = self.vehicle_3d.render_translucent(engine, mod_id, &st)?;
                        continue;
                    }
                    let parts = self.car_parts_cache.get(&item.car_type);
                    let wheel_nodes = parts.map_or(&[][..], |p| p.wheel_nodes.as_slice());
                    let cab_node = parts.and_then(|p| p.cab_node);
                    let desc = WorldVehicleRenderDesc {
                        body_node: item.body_node,
                        model_idx: item.model_idx,
                        sub_model: item.sub_model,
                        visual_world_mat: item.visual_world_mat,
                        wheel_nodes,
                        wheel_mats: &item.wheel_mats,
                        wheel_count: item.wheel_count,
                        cab_node,
                        rock_x: item.rock_x,
                        rock_y: item.rock_y,
                        headlights_on: item.headlights_on,
                        brakes_on: item.brakes_on,
                        is_copter: item.is_copter,
                        draw_shadow: false,
                        shadow_z_local: None,
                        shadow_ground_plane: None,
                        switch_overrides: &item.switch_overrides,
                        hidden_overrides: &item.hidden_overrides,
                        matrix_overrides: &item.matrix_overrides,
                        shadow_mesh_verts: None,
                    };
                    let _ = self.vehicles.render_world_vehicle_with_overrides(
                        &mut self.submitter,
                        engine,
                        &mut self.assets,
                        &host.env.scene.graph,
                        ctx.base_overrides,
                        &desc,
                        &task.camera,
                        &extra_lights,
                        &[],
                        &probe_compile_opts,
                        &probe_params,
                        Some(ctx.vfs),
                    )?;
                }
                Ok(())
            })();

            engine.end_env_probe_face();
            engine.end_forward_hemi_view();
            face_res?;
        }
        Ok(())
    }

    /// Shared shadow-caster submission for a single CSM cascade or spotlight atlas tile
    /// (rooms + procedural trees/people, optional terrain + foliage, live vehicles, and falling trees).
    #[allow(clippy::too_many_arguments)]
    fn submit_shadow_casters_for_frustum(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        lod_cam: &VisibilityCamera,
        base_layered: LayeredOverrides<'_>,
        exclude_clusters: &[ClusterId],
        frustum_planes: &[Plane; 6],
        light_view: PortalViewState,
        main_mvp: &Mat3x4,
        main_visible_trees: &BTreeSet<NodeId>,
        terrain_active_cluster: Option<ClusterId>,
        draw_terrain_foliage: bool,
        terrain_cull_aabb: Option<(Vec3, Vec3)>,
        exclude_owner_key: Option<u64>,
        vehicle_items: &[VehicleRenderItem],
        mut veh_shadow_cache: Option<&mut [Option<Option<CompiledSceneFrame>>]>,
    ) -> Result<(), RenderError> {
        let tree_sway_arg = (!self.tree_sway_offsets.is_empty()).then_some(&self.tree_sway_offsets);

        // 1. Static/instanced rooms + light-aligned `$$TreeGenerator1` & `$$People` cutouts.
        let mut casters = collect_shadow_casters_with_room_bounds(
            &host.env.scene.graph,
            base_layered,
            exclude_clusters,
            frustum_planes,
            lod_cam,
            ctx.eff_alpha,
            Some(&self.room_caster_spheres),
        );
        // Suppress phantom trees inside the main frustum that were not visible in Pass 4a
        // (e.g. behind portal walls or knocked-down trees), while keeping behind/off-screen trees.
        casters.packets.retain(|pkt| {
            if pkt.kind == DrawPacketKind::ProceduralTree
                && view_sphere_clip(
                    main_mvp,
                    ctx.main_cam.near_z,
                    ctx.main_cam.far_z,
                    true,
                    pkt.world_sphere,
                ) == FrustumClipFlags::INSIDE
            {
                main_visible_trees.contains(&pkt.node)
            } else {
                true
            }
        });
        let room_compiled = if !casters.packets.is_empty() {
            let shadow_vis = shadow_casters_to_visibility_frame(&casters.packets, light_view);
            Some(compile_scene_draws_with_overrides(
                &host.env.scene.graph,
                base_layered,
                &shadow_vis,
                None,
                &[],
                &[],
                &[],
                tree_sway_arg,
                ctx.compile_opts,
                |c| self.assets.palette_for_cluster(c),
                |c, idx| self.assets.tex_meta(c, idx),
                |c, idx| self.assets.mask_dims(c, idx),
            ))
        } else {
            None
        };

        // Compile physical `MoverKind::FallingTree` casters intersecting the shadow frustum so
        // standing and falling procedural trees consolidate together in one shadow submission.
        let mut falling_tree_frame = CompiledSceneFrame::default();
        if !host.env.falling_trees.is_empty() {
            for (&mover_id, ft) in &host.env.falling_trees {
                let Some(body) = host.world.core.fleet.get(mover_id) else {
                    continue;
                };
                let world_mat = body.item.mat692.mul_mat(&body.item.mat500);
                let tree_pos = Vec3::new(world_mat.m[9], world_mat.m[10], world_mat.m[11]);
                if !frustum_intersects_sphere(frustum_planes, tree_pos, (ft.height * 0.85).max(4.0))
                {
                    continue;
                }
                let Some(cl) = host.env.scene.graph.cluster(ft.cluster) else {
                    continue;
                };
                let pal = self.assets.palette_for_cluster(ft.cluster);
                let fog_ambient = compile_fog_ambient(&ctx.weather_out.fog_scope, &pal);
                if let Some(batch) = compile_procedural_tree_batch(
                    ft.cluster,
                    ft.tree_node,
                    0,
                    world_mat,
                    Vec3::ZERO,
                    ft.height,
                    ft.flags,
                    true,
                    255,
                    false,
                    &cl.materials,
                    &light_view,
                    &pal,
                    &fog_ambient,
                    &[],
                    ctx.compile_opts,
                    |idx| self.assets.tex_meta(ft.cluster, idx),
                ) {
                    falling_tree_frame.batches.push(batch);
                }
            }
        }
        // 2. Compile (or reuse cached) live vehicles intersecting this frustum and batch-submit
        //    rooms + falling trees + vehicles together so identical truck models hardware-instance.
        let mut uncached_veh_frames: Vec<CompiledSceneFrame> = Vec::new();
        let mut cached_veh_indices: Vec<usize> = Vec::new();
        const UNBOUNDED_PLANES: [Plane; 6] = [Plane::new(Vec3::new(0.0, 0.0, 1.0), 1.0e9); 6];
        for (veh_idx, item) in vehicle_items.iter().enumerate() {
            if exclude_owner_key == Some(item.owner_key) {
                continue;
            }
            let vpos = Vec3::new(
                item.visual_world_mat.m[9],
                item.visual_world_mat.m[10],
                item.visual_world_mat.m[11],
            );
            if !frustum_intersects_sphere(frustum_planes, vpos, 18.0) {
                continue;
            }
            if let Some((mod_id, entry)) = self.ready_mod_vehicle(host, item) {
                let st = self.build_vehicle_3d_draw_state(
                    host,
                    item,
                    entry,
                    StageState::identity_matrix(),
                    StageState::identity_matrix(),
                    PixelViewport::full(1, 1),
                    LogicalViewport::new(0.0, 0.0, 1.0, 1.0),
                    None,
                    false,
                    false,
                    &[],
                    [0.0; 3],
                );
                let _ = self.vehicle_3d.render_shadows(engine, mod_id, &st)?;
                continue;
            }
            let parts = self.car_parts_cache.get(&item.car_type);
            let wheel_nodes = parts.map_or(&[][..], |p| p.wheel_nodes.as_slice());
            let cab_node = parts.and_then(|p| p.cab_node);
            let desc = WorldVehicleRenderDesc {
                body_node: item.body_node,
                model_idx: item.model_idx,
                sub_model: item.sub_model,
                visual_world_mat: item.visual_world_mat,
                wheel_nodes,
                wheel_mats: &item.wheel_mats,
                wheel_count: item.wheel_count,
                cab_node,
                rock_x: item.rock_x,
                rock_y: item.rock_y,
                headlights_on: item.headlights_on,
                brakes_on: item.brakes_on,
                is_copter: item.is_copter,
                draw_shadow: false,
                shadow_z_local: None,
                shadow_ground_plane: None,
                switch_overrides: &item.switch_overrides,
                hidden_overrides: &item.hidden_overrides,
                matrix_overrides: &item.matrix_overrides,
                shadow_mesh_verts: None,
            };
            if let Some(cache) = veh_shadow_cache.as_deref_mut()
                && let Some(slot) = cache.get_mut(veh_idx)
            {
                if slot.is_none() {
                    *slot = Some(self.vehicles.compile_world_vehicle_shadow_with_overrides(
                        &self.assets,
                        &host.env.scene.graph,
                        ctx.base_overrides,
                        &desc,
                        &UNBOUNDED_PLANES,
                        lod_cam,
                        light_view,
                        ctx.compile_opts,
                    ));
                }
                if slot.as_ref().and_then(|o| o.as_ref()).is_some() {
                    cached_veh_indices.push(veh_idx);
                }
            } else if let Some(compiled) =
                self.vehicles.compile_world_vehicle_shadow_with_overrides(
                    &self.assets,
                    &host.env.scene.graph,
                    ctx.base_overrides,
                    &desc,
                    frustum_planes,
                    lod_cam,
                    light_view,
                    ctx.compile_opts,
                )
            {
                uncached_veh_frames.push(compiled);
            }
        }

        let mut shadow_frames: Vec<&CompiledSceneFrame> =
            Vec::with_capacity(2 + cached_veh_indices.len() + uncached_veh_frames.len());
        if let Some(ref compiled) = room_compiled {
            shadow_frames.push(compiled);
        }
        if !falling_tree_frame.batches.is_empty() {
            shadow_frames.push(&falling_tree_frame);
        }
        if let Some(cache) = veh_shadow_cache.as_deref() {
            for &veh_idx in &cached_veh_indices {
                if let Some(Some(Some(compiled))) = cache.get(veh_idx) {
                    shadow_frames.push(compiled);
                }
            }
        }
        for compiled in &uncached_veh_frames {
            shadow_frames.push(compiled);
        }
        if !shadow_frames.is_empty() {
            let _ = self.submitter.submit_compiled_shadow_frames(
                engine,
                &mut self.assets,
                &host.env.scene.graph,
                &shadow_frames,
                Some(ctx.vfs),
            )?;
        }

        // 3. Heightfield terrain (optionally AABB-culled for local spots) + optional foliage.
        let terrain_in_frustum = terrain_cull_aabb
            .is_none_or(|(bmin, bmax)| frustum_intersects_aabb(frustum_planes, bmin, bmax));
        if terrain_active_cluster.is_some()
            && terrain_in_frustum
            && let Some(terrain) = self.terrain.as_mut()
        {
            let _ = terrain.render_shadow_casters_prepared(engine, draw_terrain_foliage)?;
        }

        Ok(())
    }

    /// Deviation DEV-036: Renders the shared Headlight & Spotlight Shadow Atlas (`"ShadowSpot"`)
    /// strictly BEFORE `engine.clear()`, reusing cached `room_caster_spheres`, culling terrain
    /// bounds, skipping sun-aligned `ENV/aa` foliage quads, skipping owning-tractor self-shadowing
    /// (while keeping coupled trailers as casters), and preserving untouched static spotlight tiles.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn render_spot_shadow_atlas_passes(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        main_mvp: &Mat3x4,
        main_visible_trees: &BTreeSet<NodeId>,
        terrain_active_cluster: Option<ClusterId>,
        vehicle_items: &[VehicleRenderItem],
        clustered: &ClusteredFrameLights,
        scene_lamps: &[LightDesc],
    ) -> Result<BTreeMap<SpotShadowKey, (i32, f32)>, RenderError> {
        if !self.clustered_lighting || self.shadow_quality == ShadowQuality::Off {
            self.last_spot_time = None;
            engine.set_spot_shadow_uniforms(&SpotShadowUniforms::default());
            return Ok(BTreeMap::new());
        }
        if self.spot_atlas_needs_invalidate {
            self.spot_atlas_needs_invalidate = false;
            engine.invalidate_spot_shadow_atlas();
        }

        let mut candidates: Vec<SpotShadowCandidate> =
            Vec::with_capacity(clustered.spot_candidates.len() + 16);
        candidates.extend_from_slice(&clustered.spot_candidates);
        for l in scene_lamps {
            if let Some((_, cand)) = build_static_spot_shadow_candidate(l) {
                candidates.push(cand);
            }
        }

        let mut dynamic_movers: Vec<SpotDynamicMover> =
            Vec::with_capacity(vehicle_items.len() + host.env.falling_trees.len());
        for item in vehicle_items {
            let vpos = Vec3::new(
                item.visual_world_mat.m[9],
                item.visual_world_mat.m[10],
                item.visual_world_mat.m[11],
            );
            dynamic_movers.push(SpotDynamicMover {
                center: vpos,
                radius: 10.0,
            });
        }
        for (&mover_id, ft) in &host.env.falling_trees {
            if let Some(body) = host.world.core.fleet.get(mover_id) {
                let world_mat = body.item.mat692.mul_mat(&body.item.mat500);
                let tree_pos = Vec3::new(world_mat.m[9], world_mat.m[10], world_mat.m[11]);
                dynamic_movers.push(SpotDynamicMover {
                    center: tree_pos,
                    radius: (ft.height * 0.85).max(4.0),
                });
            }
        }

        let max_dim = engine.adapter_info().max_texture_dimension_2d.max(1);
        let spot_time = self
            .last_spot_time
            .map_or(ctx.frame_time, |prev| prev.max(ctx.frame_time));
        let raw_dt =
            self.last_spot_time
                .map_or(1.0 / 60.0, |prev| (spot_time - prev).clamp(0.0, 0.1)) as f32;
        self.last_spot_time = Some(spot_time);
        // When sim time is paused in Free Cam, keep fades progressing smoothly as camera flies.
        let spot_dt = if ctx.in_free_cam && raw_dt <= 0.0 {
            1.0 / 60.0
        } else {
            raw_dt
        };
        let plan = self.spot_cache.plan_frame(
            self.shadow_quality,
            max_dim,
            ctx.cam_pos,
            spot_dt,
            &candidates,
            &dynamic_movers,
        );

        if !plan.is_enabled() {
            engine.set_spot_shadow_uniforms(&plan.uniforms);
            return Ok(plan.assignments);
        }

        let base_layered = LayeredOverrides::single(ctx.base_overrides);
        let terrain_bounds = (
            Vec3::new(
                TERRAIN_GRID_BOUNDS.origin_x,
                TERRAIN_GRID_BOUNDS.origin_y,
                0.0,
            ),
            Vec3::new(TERRAIN_GRID_BOUNDS.max_x, TERRAIN_GRID_BOUNDS.max_y, 800.0),
        );

        for task in &plan.tasks {
            if !task.render_this_frame {
                continue;
            }
            engine.begin_spot_shadow_tile(task.slot, task.viewport, &task.light_view_proj);
            // Near plane inward normal (`frustum_planes[4].normal`) is the exact spotlight forward axis.
            let spot_view = build_light_aligned_view_state(task.frustum_planes[4].normal);
            self.submit_shadow_casters_for_frustum(
                engine,
                host,
                ctx,
                ctx.main_cam,
                base_layered,
                &clustered.exclude_clusters,
                &task.frustum_planes,
                spot_view,
                main_mvp,
                main_visible_trees,
                terrain_active_cluster,
                false,
                Some(terrain_bounds),
                task.exclude_owner_key,
                vehicle_items,
                None,
            )?;
            engine.end_spot_shadow_tile();
        }

        engine.set_spot_shadow_uniforms(&plan.uniforms);
        Ok(plan.assignments)
    }
}

/// Ranks nearby non-directional lights by attenuated contribution on a `2.5 m` cab bounding sphere
/// (culling spotlights whose cone misses that sphere) and keeps the top 4 for `ForwardHemi`.
fn select_top_cab_local_lights<'a, I>(lights: I, player_world_pos: Vec3) -> Vec<LightDesc>
where
    I: IntoIterator<Item = &'a LightDesc>,
{
    const MAX_CAB_LOCAL_LIGHTS: usize = 4;
    const CAB_BOUND_RADIUS_M: f32 = 2.5;
    let mut scored_locals: Vec<(f32, usize, LightDesc)> = Vec::new();
    for (idx, &l) in lights.into_iter().enumerate() {
        if l.kind == LightType::Directional || !l.range.is_finite() || l.range <= 0.0 {
            continue;
        }
        let pw = Vec3::new(l.position[0], l.position[1], l.position[2]);
        let to_cab = player_world_pos - pw;
        let d2 = to_cab.length_sq();
        let reach = f64::from(l.range) + f64::from(CAB_BOUND_RADIUS_M);
        if !d2.is_finite() || d2 > reach * reach {
            continue;
        }
        let dist = d2.sqrt() as f32;
        if l.kind == LightType::Spot && dist > CAB_BOUND_RADIUS_M {
            let sdir = Vec3::new(l.direction[0], l.direction[1], l.direction[2]);
            let slen = sdir.length();
            if slen > 1e-4 {
                let cos_ang = to_cab.dot(sdir) / (f64::from(dist) * slen);
                let angular_pad = (f64::from(CAB_BOUND_RADIUS_M) / f64::from(dist))
                    .min(1.0)
                    .asin();
                let half_phi =
                    (f64::from(l.phi.max(0.2)) * 0.5 + angular_pad).min(core::f64::consts::PI);
                if cos_ang < half_phi.cos() {
                    continue;
                }
            }
        }
        let lum = 0.2126 * l.diffuse[0].max(0.0)
            + 0.7152 * l.diffuse[1].max(0.0)
            + 0.0722 * l.diffuse[2].max(0.0);
        if lum <= 1e-4 {
            continue;
        }
        let eff_dist = (dist - CAB_BOUND_RADIUS_M).max(0.0);
        let denom = (l.attenuation[0]
            + l.attenuation[1] * eff_dist
            + l.attenuation[2] * eff_dist * eff_dist)
            .max(1e-3);
        let r_norm = (eff_dist / l.range.max(1e-3)).clamp(0.0, 1.0);
        let win = (1.0 - r_norm * r_norm).max(0.0);
        let contrib = (lum / denom) * win * win;
        if contrib > 1e-4 {
            scored_locals.push((contrib, idx, l));
        }
    }
    scored_locals.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    scored_locals
        .into_iter()
        .take(MAX_CAB_LOCAL_LIGHTS)
        .map(|(_, _, l)| l)
        .collect()
}

#[inline]
fn scale_ui_rect(r: UiRect, sx: f32, sy: f32) -> UiRect {
    UiRect::new(r.x * sx, r.y * sy, r.w * sx, r.h * sy)
}

#[inline]
fn scale_scissor_rect(r: ScissorRect, sx: f32, sy: f32, max_w: u32, max_h: u32) -> ScissorRect {
    let x0 = ((r.x as f32) * sx).round().clamp(0.0, max_w as f32) as u32;
    let y0 = ((r.y as f32) * sy).round().clamp(0.0, max_h as f32) as u32;
    let x1 = (((r.x + r.width) as f32) * sx)
        .round()
        .clamp(x0 as f32, max_w as f32) as u32;
    let y1 = (((r.y + r.height) as f32) * sy)
        .round()
        .clamp(y0 as f32, max_h as f32) as u32;
    ScissorRect {
        x: x0,
        y: y0,
        width: x1.saturating_sub(x0),
        height: y1.saturating_sub(y0),
    }
}

/// Fixed physical-meter 3D side-mirror glass + asymmetric bezel quad in cab-local space (`+X`
/// right, `+Y` forward, `+Z` up; Deviation DEV-047).
#[derive(Debug, Clone, Copy)]
pub(in crate::live_game) struct SideMirrorQuad3d {
    /// `[tl, tr, bl, br]` corners of the RTT glass surface in cab-local meters.
    pub glass_corners: [[f32; 3]; 4],
    /// `[tl, tr, bl, br]` corners of the surrounding sRGB `m16\mirr*.msk` bezel in cab-local meters.
    pub bezel_corners: [[f32; 3]; 4],
    /// Conservative cab-local AABB `(min, max)` enclosing the bezel quad for frustum culling.
    pub aabb: ([f32; 3], [f32; 3]),
    pub glass_w: f32,
    pub glass_h: f32,
    /// Right-edge UV cutoff (`< 1.0` for `m16\mirrlh.msk` to crop retail's `x = 168` garbage line).
    pub bezel_u_max: f32,
    pub bezel_asset: &'static str,
}

/// Cabin shell surface used to depth-lock Modern 3D side mirrors against head-sway parallax.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(in crate::live_game) enum CabinMirrorShell {
    /// Retail `CABINES.B3D` cylinder of horizontal radius `radius` (`>= 0.25 m`).
    Cylinder { radius: f32 },
    /// Native `CubeMapCabinBank` cube of half-extent `half_extent` (`>= 0.5 m`).
    Cube { half_extent: f32 },
}

/// Validates per-vehicle `Drivers_neck_Angles` (`[15]` left, `[21]` right) with signed range
/// guards so zero, wrong-sign, or corrupt mod values fall back cleanly to retail defaults.
#[must_use]
pub(in crate::live_game) fn sanitize_neck_angle_deg(raw: f32, is_left: bool) -> f32 {
    if is_left {
        if raw.is_finite() && (10.0..=120.0).contains(&raw) {
            raw
        } else {
            60.0
        }
    } else if raw.is_finite() && (-120.0..=-10.0).contains(&raw) {
        raw
    } else {
        -65.0
    }
}

/// Remaps a retail `tvCameraPosition{1|3} - cam_origin` sight ray from retail `90°` full-screen
/// 2D overlay projection (with `50 / 768` top-bar vertical bias) into retail `4:3` cab FOV
/// (`tanX = 0.8`, `tanY = 0.6`) at the vehicle's per-side `Drivers_neck_Angles` turn angle.
#[must_use]
pub(in crate::live_game) fn remap_retail_mirror_ray(eye_to_mirror: Vec3, neck_deg: f32) -> Vec3 {
    const BASE_TAN_X: f32 = 0.8;
    const BASE_TAN_Y: f32 = 0.6;
    const TOP_BAR_BIAS: f32 = 50.0 / 718.0;
    const TOP_BAR_SCALE: f32 = 768.0 / 718.0;

    let ang = neck_deg.to_radians();
    let (s, c) = ang.sin_cos();
    let lk_x = eye_to_mirror.x * c + eye_to_mirror.y * s;
    let lk_y = -eye_to_mirror.x * s + eye_to_mirror.y * c;
    let lk_z = eye_to_mirror.z;
    if !lk_y.is_finite() || lk_y <= 0.1 {
        return eye_to_mirror;
    }
    let nx = lk_x * BASE_TAN_X;
    let nz = (TOP_BAR_BIAS * lk_y + TOP_BAR_SCALE * lk_z) * BASE_TAN_Y;
    Vec3::new(nx * c - lk_y * s, nx * s + lk_y * c, nz)
}

/// Returns `true` if `cab_cl_name` is shared by any truck (`category == 1` or `2`) in `types`,
/// so `category == 0` vehicles built on truck donor cabins (`BUS` -> `Mercedes`,
/// `GAZELLE`/`GAZELLE_1C` -> `Gazel`/`SOBOL`) use full-size truck side mirrors.
#[must_use]
pub(in crate::live_game) fn cabin_has_truck_donor(
    types: &openkor_world::catalog::CarTypeCatalog,
    cab_cl_name: &str,
) -> bool {
    let target = cab_cl_name.trim();
    if target.is_empty() {
        return false;
    }
    types.records.iter().enumerate().any(|(idx, other)| {
        i32::try_from(idx)
            .ok()
            .and_then(|id| types.category_of(id))
            .is_some_and(|cat| cat == 1 || cat == 2)
            && other.cab_cl_name.trim().eq_ignore_ascii_case(target)
    })
}

/// Computes the effective physical distance (meters) from the driver's eye to an identical left
/// or right side mirror so both mirrors occupy the same natural fraction (~50%) of their
/// respective `CABINES.B3D` side windows.
///
/// Pre-rendered truck cabins (`Zil`, `Kamaz`, `Scania`, `Volvo`, `Renault`, `Freightliner`,
/// `Kenworth`, `Mercedes`) have a `2.6–2.95×` perspective ratio between the near left window
/// (`39–43°`) and far right window (`13.4–14.9°`), while narrow vans (`Gazel`/`Sobol`) sit near
/// `1.8×`. Scaling right-mirror distance smoothly with cab width (`bbox_width_m`) keeps left and
/// right mirrors physically identical (`0.18 × 0.44 m` trucks / `0.16 × 0.11 m` cars) while
/// matching the cabin's baked perspective (`~2.5–2.85×` on wide trucks, `~1.8×` on vans/cars).
#[must_use]
pub(in crate::live_game) fn physical_side_mirror_distance(
    bbox_width_m: f32,
    is_left: bool,
    passenger: bool,
) -> f32 {
    if passenger {
        if is_left { 0.85 } else { 1.55 }
    } else if is_left {
        1.20
    } else {
        let w = if bbox_width_m.is_finite() && bbox_width_m > 0.5 {
            bbox_width_m.clamp(1.95, 2.80)
        } else {
            2.55
        };
        let t = (w - 1.95) / 0.85;
        2.35 + t * 1.65
    }
}

/// Computes the Modern-mode cab-FOV remapped sight ray for a retail vehicle side mirror mount.
#[must_use]
fn remapped_retail_mirror_ray(
    raw_vehicle_point: Vec3,
    cam_origin: Vec3,
    bbox_width_m: f32,
    neck_deg: f32,
    is_left: bool,
    passenger: bool,
) -> Vec3 {
    let side_sign = if is_left { -1.0_f32 } else { 1.0_f32 };
    let modern_outward_x =
        side_mirror_outward_offset(passenger, bbox_width_m) + if passenger { 0.06 } else { 0.0 };
    let mounted_off = Vec3::new(
        raw_vehicle_point.x + side_sign * modern_outward_x,
        raw_vehicle_point.y,
        raw_vehicle_point.z,
    );
    remap_retail_mirror_ray(mounted_off - cam_origin, neck_deg)
}

/// Computes the remapped retail mirror elevation angle (radians) for a vehicle side point,
/// used to transfer the physical mounting height (`ΔZ = D_L * tan(pitch_L)`) symmetrically to the
/// right mirror via `pitch_R = atan(tan(pitch_L) * (D_L / D_R))`.
#[must_use]
pub(in crate::live_game) fn remapped_retail_mirror_pitch(
    raw_vehicle_point: Vec3,
    cam_origin: Vec3,
    bbox_width_m: f32,
    neck_deg: f32,
    is_left: bool,
    passenger: bool,
) -> Option<f32> {
    let remapped = remapped_retail_mirror_ray(
        raw_vehicle_point,
        cam_origin,
        bbox_width_m,
        neck_deg,
        is_left,
        passenger,
    );
    if !remapped.x.is_finite()
        || !remapped.y.is_finite()
        || !remapped.z.is_finite()
        || (remapped.length() as f32) < 1e-4
    {
        return None;
    }
    Some(remapped.z.atan2(remapped.x.hypot(remapped.y)))
}

/// Computes the bezel-inclusive `(half_width_deg, half_height_deg)` angular footprint used for
/// `CabinWindowMap` visibility and A-pillar clearance queries.
#[must_use]
pub(in crate::live_game) fn side_mirror_angular_half_extents_deg(
    yaw_rad: f32,
    phys_dist: f32,
    is_left: bool,
    passenger: bool,
    cubemap_override: Option<openkor_render::CubeMapMirrorOverride>,
) -> (f32, f32) {
    let (base_w, base_h, left_tilt_deg) = default_side_mirror_dims(passenger);
    let default_tilt_deg = if is_left {
        left_tilt_deg
    } else if passenger {
        30.0_f32
    } else {
        36.0_f32
    };
    let tilt_deg = cubemap_override
        .and_then(|ov| ov.tilt_deg)
        .unwrap_or(default_tilt_deg);
    let raw_plane_yaw = if is_left {
        -tilt_deg.to_radians()
    } else {
        tilt_deg.to_radians()
    };
    let cos_inc = super::wrap_angle_pi(raw_plane_yaw - yaw_rad)
        .clamp(-75.0_f32.to_radians(), 75.0_f32.to_radians())
        .cos();
    let ref_w = cubemap_override
        .and_then(|ov| ov.width)
        .unwrap_or(base_w / phys_dist);
    let ref_h = cubemap_override
        .and_then(|ov| ov.height)
        .unwrap_or(base_h / phys_dist);
    let hw_deg = (0.5 * ref_w * 1.12 * cos_inc).atan().to_degrees();
    let hh_deg = (0.5 * ref_h * 1.12).atan().to_degrees();
    (hw_deg, hh_deg)
}

/// Resolves the Modern non-`.glb` 3D side-mirror quad shared identically by Pass 1.5 frustum
/// culling and Pass 5.25b rendering (Deviation DEV-047 / DEV-051): applies retail `90° -> cab 4:3`
/// ray alignment, symmetric equal-height right-mirror elevation (`atan(tan(pitch_L) * D_L / D_R)`),
/// optional CubeMap `[MIRROR_L]`/`[MIRROR_R]` overrides, cabin-shell depth locking (`Cylinder` or
/// `Cube`), and physical-distance angular scaling (`shell_dist / phys_dist`) so identical
/// left/right mirrors match the cabin's perspective with zero drift during cabin sway.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub(in crate::live_game) fn resolve_modern_side_mirror_quad(
    raw_vehicle_point: Vec3,
    cam_origin: Vec3,
    bbox_width_m: f32,
    neck_deg: f32,
    is_left: bool,
    passenger: bool,
    native_h: u32,
    shell: CabinMirrorShell,
    cubemap_override: Option<openkor_render::CubeMapMirrorOverride>,
    paired_left_pitch_rad: Option<f32>,
    window_map: Option<&openkor_render::CabinWindowMap>,
) -> Option<SideMirrorQuad3d> {
    if let Some(ov) = cubemap_override
        && !ov.enabled
    {
        return None;
    }
    let remapped_ray = remapped_retail_mirror_ray(
        raw_vehicle_point,
        cam_origin,
        bbox_width_m,
        neck_deg,
        is_left,
        passenger,
    );
    let phys_dist = physical_side_mirror_distance(bbox_width_m, is_left, passenger);
    let (base_w, base_h, left_tilt_deg) = default_side_mirror_dims(passenger);
    let default_tilt_deg = if is_left {
        left_tilt_deg
    } else if passenger {
        30.0_f32
    } else {
        36.0_f32
    };
    let tilt_deg = cubemap_override
        .and_then(|ov| ov.tilt_deg)
        .unwrap_or(default_tilt_deg);

    // Equal-height mounting geometry: left and right mirrors sit at the same vertical height
    // `ΔZ = D_L * tan(pitch_L)` relative to the driver's eye, so across cab width `D_R` the far
    // right mirror's elevation angle is `atan(tan(pitch_L) * (D_L / D_R))`.
    let derived_right_pitch = if !is_left {
        paired_left_pitch_rad.map(|pit_l| {
            let d_l = physical_side_mirror_distance(bbox_width_m, true, passenger);
            (pit_l.tan() * (d_l / phys_dist)).atan()
        })
    } else {
        None
    };

    let has_manual_dir =
        cubemap_override.is_some_and(|ov| ov.yaw_deg.is_some() || ov.pitch_deg.is_some());
    let mut dir = if let Some(ov) = cubemap_override
        && has_manual_dir
    {
        let valid_ray = remapped_ray.x.is_finite()
            && remapped_ray.y.is_finite()
            && remapped_ray.z.is_finite()
            && (remapped_ray.length() as f32) >= 1e-4;
        let (base_yaw, base_pitch) = if valid_ray {
            (
                remapped_ray.x.atan2(remapped_ray.y),
                derived_right_pitch
                    .unwrap_or_else(|| remapped_ray.z.atan2(remapped_ray.x.hypot(remapped_ray.y))),
            )
        } else if ov.yaw_deg.is_some() && ov.pitch_deg.is_some() {
            (0.0, 0.0)
        } else {
            return None;
        };
        let yaw = ov.yaw_deg.map_or(base_yaw, f32::to_radians);
        let pitch = ov.pitch_deg.map_or(base_pitch, f32::to_radians);
        Vec3::new(
            pitch.cos() * yaw.sin(),
            pitch.cos() * yaw.cos(),
            pitch.sin(),
        )
    } else {
        if !remapped_ray.x.is_finite()
            || !remapped_ray.y.is_finite()
            || !remapped_ray.z.is_finite()
            || (remapped_ray.length() as f32) < 1e-4
        {
            return None;
        }
        if let Some(pitch) = derived_right_pitch {
            let yaw = remapped_ray.x.atan2(remapped_ray.y);
            Vec3::new(
                pitch.cos() * yaw.sin(),
                pitch.cos() * yaw.cos(),
                pitch.sin(),
            )
        } else {
            remapped_ray.normalized()
        }
    };

    // Automatic alpha-mask A-pillar / window-frame clearance (skipped when the author supplied
    // explicit `[MIRROR_L]`/`[MIRROR_R]` `yaw_deg` or `pitch_deg` in `cabin_cube.ini`).
    if !has_manual_dir && let Some(wm) = window_map {
        let yaw_rad = dir.x.atan2(dir.y);
        let pitch_rad = dir.z.atan2(dir.x.hypot(dir.y));
        let (hw_deg, hh_deg) = side_mirror_angular_half_extents_deg(
            yaw_rad,
            phys_dist,
            is_left,
            passenger,
            cubemap_override,
        );
        let (fit_yaw_deg, fit_pitch_deg) = wm.fit_mirror_in_window(
            yaw_rad.to_degrees(),
            pitch_rad.to_degrees(),
            hw_deg,
            hh_deg,
            is_left,
        );
        let fy = fit_yaw_deg.to_radians();
        let fp = fit_pitch_deg.to_radians();
        dir = Vec3::new(fp.cos() * fy.sin(), fp.cos() * fy.cos(), fp.sin());
    }

    let shell_anchor = match shell {
        CabinMirrorShell::Cylinder { radius } => {
            let r = radius.max(0.25);
            let horiz = dir.x.hypot(dir.y).max(0.01);
            dir * (r / horiz)
        }
        CabinMirrorShell::Cube { half_extent } => {
            let h = half_extent.max(0.5);
            let max_comp = dir.x.abs().max(dir.y.abs()).max(dir.z.abs()).max(0.01);
            dir * (h / max_comp)
        }
    };
    let shell_dist = (shell_anchor.length() as f32).max(0.1);
    let angular_scale = shell_dist / phys_dist;
    let glass_w = cubemap_override
        .and_then(|ov| ov.width)
        .map_or(base_w * angular_scale, |w| w * shell_dist);
    let glass_h = cubemap_override
        .and_then(|ov| ov.height)
        .map_or(base_h * angular_scale, |h| h * shell_dist);
    Some(build_3d_side_mirror_quad_sized(
        shell_anchor,
        glass_w,
        glass_h,
        tilt_deg,
        is_left,
        native_h,
    ))
}

#[must_use]
const fn default_side_mirror_dims(passenger: bool) -> (f32, f32, f32) {
    if passenger {
        (0.16_f32, 0.11_f32, 16.0_f32)
    } else {
        (0.18_f32, 0.44_f32, 18.0_f32)
    }
}

/// Builds a perspective-correct fixed-meter 3D side-mirror quad and asymmetric `.msk` bezel
/// anchored at cab-local `cab_anchor`. Never applies screen-space `look_t` scaling so rotating
/// the camera produces natural 3D foreshortening (Deviation DEV-047).
#[cfg(test)]
#[must_use]
pub(in crate::live_game) fn build_retail_3d_side_mirror_quad(
    cab_anchor: Vec3,
    is_left: bool,
    passenger: bool,
    native_h: u32,
) -> SideMirrorQuad3d {
    let (glass_w, glass_h, tilt_deg) = default_side_mirror_dims(passenger);
    build_3d_side_mirror_quad_sized(cab_anchor, glass_w, glass_h, tilt_deg, is_left, native_h)
}

#[must_use]
fn build_3d_side_mirror_quad_sized(
    cab_anchor: Vec3,
    glass_w: f32,
    glass_h: f32,
    tilt_deg: f32,
    is_left: bool,
    native_h: u32,
) -> SideMirrorQuad3d {
    const MAX_INCIDENCE_RAD: f32 = 75.0_f32.to_radians();
    let tilt = tilt_deg.to_radians();
    let raw_plane_yaw = if is_left { -tilt } else { tilt };
    let plane_yaw = if cab_anchor.x.hypot(cab_anchor.y) > 1e-4 {
        let anchor_yaw = cab_anchor.x.atan2(cab_anchor.y);
        let delta = super::wrap_angle_pi(raw_plane_yaw - anchor_yaw)
            .clamp(-MAX_INCIDENCE_RAD, MAX_INCIDENCE_RAD);
        anchor_yaw + delta
    } else {
        raw_plane_yaw
    };
    let right = Vec3::new(plane_yaw.cos(), -plane_yaw.sin(), 0.0);
    let up = Vec3::new(0.0, 0.0, 1.0);

    let hi_res = native_h >= 900;
    // Retail `m16\mirrlh.msk` (`169×419`) has a 1-px vertical crop-artifact line baked into its
    // rightmost column `x = 168` separated by 3 transparent columns (`165..=167`). Crop `fw_crop`
    // to `166.0` (`u_max = 166 / 169`) so texel alignment stays 1:1 and bilinear filtering stays
    // 2 texels clear of column `168`.
    let (fw_crop, fh, ins_x, ins_y, gw, gh, bezel_u_max, bezel_asset) = match (is_left, hi_res) {
        (true, true) => (
            166.0_f32,
            419.0,
            14.0,
            19.0,
            126.0,
            379.0,
            166.0_f32 / 169.0_f32,
            "m16\\mirrlh.msk",
        ),
        (true, false) => (
            108.0_f32,
            268.0,
            9.0,
            12.0,
            81.0,
            243.0,
            1.0_f32,
            "m16\\mirrll.msk",
        ),
        (false, true) => (
            81.0_f32,
            202.0,
            14.0,
            9.0,
            60.0,
            182.0,
            1.0_f32,
            "m16\\mirrrh.msk",
        ),
        (false, false) => (
            50.0_f32,
            126.0,
            8.0,
            6.0,
            38.0,
            114.0,
            1.0_f32,
            "m16\\mirrrl.msk",
        ),
    };
    let hw = glass_w * 0.5;
    let hh = glass_h * 0.5;
    let left_pad = glass_w * (ins_x / gw);
    let right_pad = glass_w * ((fw_crop - ins_x - gw) / gw);
    let top_pad = glass_h * (ins_y / gh);
    let bottom_pad = glass_h * ((fh - ins_y - gh) / gh);

    let pt = |rx: f32, uz: f32| -> [f32; 3] {
        let p = cab_anchor + right * rx + up * uz;
        [p.x, p.y, p.z]
    };
    let glass_corners = [
        pt(-hw, hh),  // tl
        pt(hw, hh),   // tr
        pt(-hw, -hh), // bl
        pt(hw, -hh),  // br
    ];
    let bezel_corners = [
        pt(-hw - left_pad, hh + top_pad),     // tl
        pt(hw + right_pad, hh + top_pad),     // tr
        pt(-hw - left_pad, -hh - bottom_pad), // bl
        pt(hw + right_pad, -hh - bottom_pad), // br
    ];
    let mut bmin = bezel_corners[0];
    let mut bmax = bezel_corners[0];
    for c in &bezel_corners[1..] {
        bmin[0] = bmin[0].min(c[0]);
        bmin[1] = bmin[1].min(c[1]);
        bmin[2] = bmin[2].min(c[2]);
        bmax[0] = bmax[0].max(c[0]);
        bmax[1] = bmax[1].max(c[1]);
        bmax[2] = bmax[2].max(c[2]);
    }
    SideMirrorQuad3d {
        glass_corners,
        bezel_corners,
        aabb: (bmin, bmax),
        glass_w,
        glass_h,
        bezel_u_max,
        bezel_asset,
    }
}

/// Triangulates `[tl, tr, bl, br]` corners into 6 `Vertex3D` vertices with standard non-flipped
/// UVs (`u = 0..1` left-to-right, `v = 0..1` top-to-bottom).
#[must_use]
fn quad_corners_to_vertices(corners: [[f32; 3]; 4]) -> [Vertex3D; 6] {
    quad_corners_to_vertices_u_max(corners, 1.0)
}

#[must_use]
fn quad_corners_to_vertices_u_max(corners: [[f32; 3]; 4], u_max: f32) -> [Vertex3D; 6] {
    let mk = |pos: [f32; 3], uv: [f32; 2]| Vertex3D {
        pos,
        normal: [0.0, -1.0, 0.0],
        color: [255, 255, 255, 255],
        uv0: uv,
        uv1: uv,
    };
    let tl = mk(corners[0], [0.0, 0.0]);
    let tr = mk(corners[1], [u_max, 0.0]);
    let bl = mk(corners[2], [0.0, 1.0]);
    let br = mk(corners[3], [u_max, 1.0]);
    [tl, tr, bl, tr, br, bl]
}

/// Adaptive offscreen side-mirror RTT resolution `(width, height)` per preset, platform, and
/// physical mirror aspect orientation (`portrait` for tall truck mirrors vs `landscape` for cars).
#[must_use]
pub(in crate::live_game) const fn side_mirror_rtt_size(
    preset: openkor_ui::GraphicsPreset,
    is_android: bool,
    portrait: bool,
) -> (u32, u32) {
    if is_android || matches!(preset, openkor_ui::GraphicsPreset::Low) {
        if portrait { (128, 256) } else { (192, 128) }
    } else if matches!(preset, openkor_ui::GraphicsPreset::Ultra) {
        if portrait { (384, 768) } else { (384, 256) }
    } else if portrait {
        (256, 512)
    } else {
        (256, 192)
    }
}

/// Conservative clip-space frustum intersection test for a cab-local AABB `(bmin, bmax)`.
/// Returns `false` when all 8 corners lie strictly outside any single D3D/wgpu clip half-space.
#[must_use]
pub(in crate::live_game) fn aabb_intersects_clip_frustum(
    view_4x4: &[f32; 16],
    proj_4x4: &[f32; 16],
    bmin: [f32; 3],
    bmax: [f32; 3],
) -> bool {
    let mul4 = |m: &[f32; 16], v: [f32; 4]| -> [f32; 4] {
        [
            m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12] * v[3],
            m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13] * v[3],
            m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * v[3],
            m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] * v[3],
        ]
    };
    let mut out_behind = true;
    let mut out_left = true;
    let mut out_right = true;
    let mut out_bottom = true;
    let mut out_top = true;
    let mut out_near = true;
    let mut out_far = true;
    for xi in 0..2 {
        let x = if xi == 0 { bmin[0] } else { bmax[0] };
        for yi in 0..2 {
            let y = if yi == 0 { bmin[1] } else { bmax[1] };
            for zi in 0..2 {
                let z = if zi == 0 { bmin[2] } else { bmax[2] };
                let view_p = mul4(view_4x4, [x, y, z, 1.0]);
                let c = mul4(proj_4x4, view_p);
                let w = c[3];
                if w > 0.01 {
                    out_behind = false;
                }
                if c[0] >= -w {
                    out_left = false;
                }
                if c[0] <= w {
                    out_right = false;
                }
                if c[1] >= -w {
                    out_bottom = false;
                }
                if c[1] <= w {
                    out_top = false;
                }
                if c[2] >= 0.0 {
                    out_near = false;
                }
                if c[2] <= w {
                    out_far = false;
                }
            }
        }
    }
    !(out_behind || out_left || out_right || out_bottom || out_top || out_near || out_far)
}

/// Discovers top-most hybrid `retail_b3d` hood (`*Capot*`/`DamageFCKey`) and wiper (`*Wiper*`)
/// subtrees beneath `cab_root` without descending into matched subtrees (avoiding double draws).
fn find_cab_hybrid_roots(
    graph: &openkor_scene::SceneGraph,
    cab_root: NodeId,
) -> (Vec<NodeId>, Vec<NodeId>) {
    let mut hood_roots = Vec::new();
    let mut wiper_roots = Vec::new();
    let mut stack = Vec::new();
    let mut visited = BTreeSet::new();
    if let Some(root_node) = graph.node(cab_root) {
        visited.insert(cab_root);
        for slot in root_node.slots.iter().rev() {
            for &ch in slot.iter().rev() {
                stack.push(ch);
            }
        }
    }
    while let Some(nid) = stack.pop() {
        if !visited.insert(nid) {
            continue;
        }
        let Some(node) = graph.node(nid) else {
            continue;
        };
        if !node.alive {
            continue;
        }
        let is_hood_name = |name: &str| {
            let lower = name.to_ascii_lowercase();
            lower.contains("capot") || lower == "damagefckey" || lower == "refer_damagefckey"
        };
        let is_wiper_name = |name: &str| name.to_ascii_lowercase().contains("wiper");

        let (inst_target, inst_xform) = match &node.kind {
            openkor_scene::SceneNodeKind::Instance {
                target_ref,
                transform_ref,
                ..
            } => (target_ref.as_str(), transform_ref.as_str()),
            _ => ("", ""),
        };
        if is_hood_name(&node.name) || is_hood_name(inst_target) {
            hood_roots.push(nid);
            continue;
        }
        if is_wiper_name(&node.name) || is_wiper_name(inst_target) || is_wiper_name(inst_xform) {
            wiper_roots.push(nid);
            continue;
        }
        for slot in node.slots.iter().rev() {
            for &ch in slot.iter().rev() {
                stack.push(ch);
            }
        }
    }
    (hood_roots, wiper_roots)
}

#[cfg(test)]
mod cab_light_cull_tests {
    use super::*;

    fn mk_spot(pos: [f32; 3], dir: [f32; 3], range: f32, phi: f32, lum: f32) -> LightDesc {
        LightDesc {
            kind: LightType::Spot,
            position: pos,
            direction: dir,
            diffuse: [lum, lum, lum, 1.0],
            range,
            phi,
            theta: phi * 0.5,
            attenuation: [1.0, 0.05, 0.0],
            ..LightDesc::default()
        }
    }

    #[test]
    fn cab_local_culling_honors_bounding_radius_cone_pad_and_top_4_ranking() {
        let cab_pos = Vec3::ZERO;
        // 1. Brake light at 10.5 m with range 10.0 m still reaches the 2.5 m cab exterior.
        let near_edge = LightDesc {
            kind: LightType::Point,
            position: [0.0, 10.5, 0.0],
            diffuse: [0.8, 0.2, 0.2, 1.0],
            range: 10.0,
            attenuation: [1.0, 0.0, 0.0],
            ..LightDesc::default()
        };
        // 2. Close off-axis oncoming headlight at 4.0 m aiming ~50 deg off cab center still
        //    grazes the 2.5 m cab sphere (half_phi 0.47 + asin(2.5/4) 0.67 = 1.14 rad > 0.87 rad).
        let grazing_spot = mk_spot([0.0, 4.0, 0.0], [0.766, -0.643, 0.0], 75.0, 0.94, 1.4);
        // 3. Spotlight aimed strictly away from cab must be culled.
        let away_spot = mk_spot([0.0, 6.0, 0.0], [0.0, 1.0, 0.0], 75.0, 0.94, 2.0);
        // 4. Three strong point lights + one weaker distant light to test top-4 cap & ordering.
        let p_bright = LightDesc {
            kind: LightType::Point,
            position: [2.0, 0.0, 0.0],
            diffuse: [2.0, 2.0, 2.0, 1.0],
            range: 30.0,
            attenuation: [1.0, 0.0, 0.0],
            ..LightDesc::default()
        };
        let p_mid = LightDesc {
            kind: LightType::Point,
            position: [5.0, 0.0, 0.0],
            diffuse: [1.0, 1.0, 1.0, 1.0],
            range: 30.0,
            attenuation: [1.0, 0.0, 0.0],
            ..LightDesc::default()
        };
        let p_weak = LightDesc {
            kind: LightType::Point,
            position: [25.0, 0.0, 0.0],
            diffuse: [0.2, 0.2, 0.2, 1.0],
            range: 30.0,
            attenuation: [1.0, 0.1, 0.0],
            ..LightDesc::default()
        };

        let all = [near_edge, grazing_spot, away_spot, p_bright, p_mid, p_weak];
        let picked = select_top_cab_local_lights(all.iter(), cab_pos);
        assert_eq!(picked.len(), 4);
        assert!(
            !picked.iter().any(|l| l.position == away_spot.position),
            "away-facing spotlight must be culled"
        );
        assert!(
            picked.iter().any(|l| l.position == grazing_spot.position),
            "close off-axis spotlight intersecting 2.5 m cab sphere must be kept"
        );
        assert!(
            picked.iter().any(|l| l.position == near_edge.position),
            "light within range + 2.5 m cab radius must be kept"
        );
        assert_eq!(
            picked[0].position, p_bright.position,
            "highest-contribution light must rank first"
        );
    }
}
