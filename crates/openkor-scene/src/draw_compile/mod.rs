//! Headless 3D mesh, billboard, `EffectPool` particle, `Fx_GlareDraw` cone glare,
//! sky-dome, and `Backdrop_Place` / `Backdrop_Draw` horizon-strip batch compiler
//! (`VertexDesc_Build`, `MeshObject_Draw`, `Sprite_Draw`, `Sce_5fab50`, `Sce_5fa9d0`
//! in `src/engine/scene.cpp:849-855, 1207-1221, 2332-2408, 4765-4808, 5055-5105`;
//! `Mesh_BuildVertices`, `Backdrop_Place`, `Backdrop_Draw` in
//! `src/engine/clusters.cpp:184-191, 992-1058, 1378-1450, 1682-1718`;
//! `Sprite_DrawStrip`, `Render_Sprite`, `Ren_Mesh_Draw` in
//! `src/engine/renderer.cpp:4262-4300, 5673-5988`;
//! `View_RenderRoom` in `src/engine/framework.cpp:4570-4588`;
//! `Effect_Draw*` and `Fx_GlowDraw` in `src/truck/world_objects.cpp:596-642, 3387-3461`;
//! `Fx_GlareDraw` in `src/truck/effects.cpp:7501-7615`).

use std::collections::BTreeMap;

use openkor_formats::plm::Palette256;
use openkor_math::{Mat3x4, Vec3};

use crate::effects::{EffectHandle, EffectPool};
use crate::graph::{SceneGraph, SceneNodeKind};
use crate::ids::{BoundingSphere, ClusterId, NodeId};
use crate::lighting::{
    CompiledFogAmbient, SceneLightDesc, compile_fog_ambient, compile_scene_light_with_overrides,
};
use crate::material::{CompiledMaterialState, MaterialCaps, SceneCullMode, TextureSlotMeta};
use crate::overrides::LayeredOverrides;
use crate::visibility::{
    DrawPacketKind, FrustumClipFlags, PortalViewState, VisibilityFrame, view_sphere_clip,
};

/// Direct3D 7 primitive topologies matching `openkor-render::PrimitiveType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum ScenePrimitive {
    PointList = 1,
    TriangleList = 4,
}

/// 3D vertex layout isomorphic to `openkor-render::GpuVertex` (untransformed 3D pipeline).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneVertex3D {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    /// D3D7 `0xAARRGGBB` diffuse color.
    pub color: u32,
    /// D3D7 `0xAARRGGBB` specular color.
    pub specular: u32,
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
}

/// Cache key identifying a statically cacheable `.b3d` mesh draw (`Triangles` or `Polygons` face).
///
/// Captures every input that affects compiled vertex attributes or triangulation so `openkor-render`
/// can safely serve pre-baked GPU slabs and transparently fall back to dynamic compilation on any
/// divergence (such as dynamic weather palette mutations, `par_idx` skin changes, or instanced
/// meshes bound under a different lexical `VertexGroup`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StaticMeshKey {
    pub cluster: ClusterId,
    pub node: NodeId,
    /// Active lexical `VertexGroup` node providing vertex positions/normals/UVs.
    pub vertex_group: NodeId,
    /// `None` for `B3dMeshFaces::Triangles`; `Some(face_idx)` for `B3dMeshFaces::Polygons`.
    pub sub_face: Option<u32>,
    pub intensity_enabled: bool,
    /// `true` when compiled unlit vertices bake grayscale intensity `k` (`mp_color([1,1,1], k, 1.0)`)
    /// so live palette/material tint is applied on the GPU via [`SceneDrawBatch::unlit_tint_rgba`].
    pub palette_decoupled_unlit: bool,
    /// `None` for `StageTextureSource::None` (`[0.0, 0.0]`); `Some(coord_idx)` for static UV sampling.
    pub stage0_coord_idx: Option<u8>,
    /// `None` for `StageTextureSource::None` or GPU-computed `planar_refl_active` (`[0.0, 0.0]`);
    /// `Some(coord_idx)` for static UV sampling.
    pub stage1_coord_idx: Option<u8>,
}

/// Geometry payload of a [`SceneDrawBatch`]: either per-frame dynamic vertices/indices or a
/// lightweight [`StaticMeshKey`] reference resolved lazily from `SceneGraph` / GPU static slabs.
#[derive(Debug, Clone, PartialEq)]
pub enum SceneBatchGeometry {
    Dynamic {
        vertices: Vec<SceneVertex3D>,
        indices: Vec<u32>,
    },
    Static(StaticMeshKey),
}

/// Self-contained, deterministic 3D draw batch ready for `openkor-render` submission.
#[derive(Debug, Clone, PartialEq)]
pub struct SceneDrawBatch {
    pub cluster: ClusterId,
    pub node: Option<NodeId>,
    pub view_idx: usize,
    pub world_mat: Mat3x4,
    pub primitive: ScenePrimitive,
    pub cull_mode: SceneCullMode,
    pub material: CompiledMaterialState,
    pub fog_ambient: CompiledFogAmbient,
    pub lights: Vec<SceneLightDesc>,
    /// Optional per-batch sRGB RGBA tint (`[base_col.r, base_col.g, base_col.b, base_alpha]`)
    /// applied on the GPU for palette-decoupled unlit static meshes (`StaticMeshKey::palette_decoupled_unlit`).
    pub unlit_tint_rgba: Option<[f32; 4]>,
    pub geometry: SceneBatchGeometry,
}

impl SceneDrawBatch {
    /// Returns `true` if this batch contains no drawable geometry.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        match &self.geometry {
            SceneBatchGeometry::Dynamic { vertices, .. } => vertices.is_empty(),
            SceneBatchGeometry::Static(_) => false,
        }
    }

    /// Returns dynamic vertex/index slices when this batch carries inline dynamic geometry.
    #[must_use]
    pub fn dynamic_geometry(&self) -> Option<(&[SceneVertex3D], &[u32])> {
        match &self.geometry {
            SceneBatchGeometry::Dynamic { vertices, indices } => Some((vertices, indices)),
            SceneBatchGeometry::Static(_) => None,
        }
    }
}

/// Screen-space 2D sprite command produced by `Billboard` (kind 25) and `SpriteLod` (kind 30)
/// (`Render_Sprite`, `renderer.cpp:4262-4300`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sprite2DDrawCmd {
    pub cluster: ClusterId,
    pub node: NodeId,
    pub view_idx: usize,
    pub mask_or_bitmap_idx: usize,
    pub px: i32,
    pub py: i32,
    /// `0` for unscaled 1:1 blits; `16.16` fixed-point `(65536.0 / depth)` for perspective sprites.
    pub scale_fp16: i32,
}

/// Options controlling [`compile_scene_draws`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DrawCompileOptions {
    pub frame_time: f64,
    pub camera_world_pos: Vec3,
    pub camera_yaw: f32,
    /// `[RENDER] intensity` (`g_sc702e8c & 64`, defaults to `true` in retail `framework.cpp:4081`).
    /// When `false`, `VertexGroup` kind-2 normals bake fixed directional shading `RotX(pi/4)*RotZ(pi/6)`.
    pub intensity_enabled: bool,
    /// Sorted alpha pass (`MeshObject_Draw` `flags & 1`): reverses polygon face order (`scene.cpp:5096-5098`).
    pub sorted_pass: bool,
    pub material_caps: MaterialCaps,
    /// Optional live weather sky RGB (`WeatherSkyLighting::skyR/G/B`) for retail `Sky_LightColours`
    /// procedural tree tinting (`clamp(sky + 0.5 * (sun + amb), 0..1)`).
    pub sky_rgb: Option<[f32; 3]>,
    /// Wind sway multiplier applied to standing `$$TreeGenerator1` trees (`1.0` default).
    pub tree_wind_sway: f32,
    /// Deviation DEV-034: when `true` (Clustered Forward+ mode), `$$TreeGenerator1` trees emit
    /// lit batches (`lighting_enable = true`, `color_vertex = true`) carrying neutral vertical-AO
    /// vertex colors (`1.0 / 0.84 / 0.66`) instead of pre-baked `Sky_LightColours`.
    pub lit_procedural_trees: bool,
}

impl Default for DrawCompileOptions {
    fn default() -> Self {
        Self {
            frame_time: 0.0,
            camera_world_pos: Vec3::ZERO,
            camera_yaw: 0.0,
            intensity_enabled: true,
            sorted_pass: false,
            material_caps: MaterialCaps::default(),
            sky_rgb: None,
            tree_wind_sway: 1.0,
            lit_procedural_trees: false,
        }
    }
}

/// Retail `Sky_LightColours` (`src/engine/media.cpp:5426-5467`):
/// `clamp(sky + 0.5 * (sun + amb), 0.0, 1.0)` per RGB channel.
#[must_use]
pub fn compute_sky_light_rgb(sky_rgb: [f32; 3], sun_rgb: [f32; 3], amb_rgb: [f32; 3]) -> [f32; 3] {
    [
        (sky_rgb[0] + 0.5 * (sun_rgb[0] + amb_rgb[0])).clamp(0.0, 1.0),
        (sky_rgb[1] + 0.5 * (sun_rgb[1] + amb_rgb[1])).clamp(0.0, 1.0),
        (sky_rgb[2] + 0.5 * (sun_rgb[2] + amb_rgb[2])).clamp(0.0, 1.0),
    ]
}

/// Optional `Fx_GlowDraw` dust-puff quad override (`world_objects.cpp:3387-3461`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DustGlowParams {
    pub kind: u8,
    pub radius: f32,
    pub spin_rate: f32,
    pub spin_phase: f32,
    pub uv_radius_u: f32,
    pub uv_radius_v: f32,
}

/// Binding that associates an active [`EffectPool`] handle with its cluster material & draw flags.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectDrawBinding {
    pub handle: EffectHandle,
    pub cluster: ClusterId,
    pub material_idx: usize,
    /// `SpriteOutline` byte `+1` bit `0`: `true` keeps billboard Z-upright; `false` tilts perpendicular to view.
    pub camera_perpendicular: bool,
    pub mirror_parity: bool,
    pub view_idx: usize,
    pub fog_idx: usize,
    pub tint_palette_idx: Option<u8>,
    pub dust_glow: Option<DustGlowParams>,
}

/// Headlight / streetlamp cone glare emitter matching `EffGlow116` (`Fx_GlareDraw`, `effects.cpp:7527-7615`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GlareEmitterDesc {
    /// `0` = swirling flare, `1` = camera-angle skewed beam.
    pub kind: u8,
    pub cluster: ClusterId,
    pub material_idx: usize,
    pub view_idx: usize,
    pub fog_idx: usize,
    pub mirror_parity: bool,
    /// Previous/current glare draw position (`u56..u64`).
    pub eval_pos: Vec3,
    /// Lamp origin (`f104..f112`).
    pub anchor_pos: Vec3,
    pub sphere: BoundingSphere,
    pub spin_phase: f32,
    pub spin_rate: f32,
    pub dist_sq_far: f32,
    pub dist_sq_near: f32,
    pub size_far: f32,
    pub size_near: f32,
    pub offset_near: f32,
    pub offset_far: f32,
}

/// Output of [`compile_scene_draws`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CompiledSceneFrame {
    pub batches: Vec<SceneDrawBatch>,
    pub sprites_2d: Vec<Sprite2DDrawCmd>,
}

/// Sky-dome switch & world translation produced by [`compute_sky_placement`] (`View_RenderRoom`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkyPlacement {
    pub active_switch_slot: i32,
    pub world_translation: Vec3,
    pub far_z: f64,
    pub fog_enabled: bool,
}

/// Fill color source for top/bottom solid bands in [`BackdropStrip`] (`Backdrop_Draw`, `clusters.cpp:1708-1717`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackdropBandColor {
    /// Non-zero explicit color (`top != 0` / `bot != 0`).
    Explicit(i32),
    /// `top == 0`: sample texel `(0, 0)` of the backdrop bitmap.
    SampleTopLeft,
    /// `bot == 0`: sample texel `(0, height - 1)` of the backdrop bitmap.
    SampleBottomLeft,
}

/// Solid fill band `[left, top, right_inclusive, bottom_or_end]` above or below a [`BackdropStrip`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackdropFillBand {
    pub rect: [i32; 4],
    pub color: BackdropBandColor,
}

/// Wrapped source sub-rectangle blit `[src_x0, 0, src_x1_inclusive, tex_h]` at `(dst_x, dst_y)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackdropSliceCmd {
    pub src_rect: [i32; 4],
    pub dst_x: i32,
    pub dst_y: i32,
}

/// One horizon column strip emitted by [`compute_backdrop_strips`] (`Backdrop_Place` + `Backdrop_Draw`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackdropStrip {
    pub slices: Vec<BackdropSliceCmd>,
    pub top_band: Option<BackdropFillBand>,
    pub bottom_band: Option<BackdropFillBand>,
}

mod backdrop;
mod mesh;
mod sprites;
#[cfg(test)]
mod tests;

pub use backdrop::{compute_backdrop_strips, compute_sky_placement};
pub use mesh::{collect_cluster_static_mesh_keys, compile_static_mesh_into};
pub use sprites::{compile_procedural_tree_batch, compile_procedural_tree_batch_with_sway};

use mesh::{
    compile_mesh_packet, extract_vertex_group, fixed_vertex_light_dir, gather_packet_lights,
    model_eye,
};
use sprites::{
    SpriteMaterialMod, build_sprite_strip_batch, collect_lamp_glow_emitters,
    compile_people_billboard_batch, compile_procedural_tree_batch_inner,
    compile_unlit_point_material, compute_fx_glare_quad, compute_fx_glow_dust_quad,
    effect_bound_radius, eval_render_sprite, resolve_tree_material_idx, select_sprite_lod_image,
};

/// Compiles visible scene packets, active [`EffectPool`] particles, and [`GlareEmitterDesc`]
/// cone glares into deterministic headless 3D batches and 2D sprite commands without mutating
/// simulation state.
#[allow(clippy::too_many_arguments)]
pub fn compile_scene_draws<P, T, B>(
    graph: &SceneGraph,
    vis: &VisibilityFrame,
    effects: Option<&EffectPool>,
    effect_bindings: &[EffectDrawBinding],
    glares: &[GlareEmitterDesc],
    opts: &DrawCompileOptions,
    cluster_palette: P,
    tex_meta: T,
    bitmap_dims: B,
) -> CompiledSceneFrame
where
    P: FnMut(ClusterId) -> Palette256,
    T: FnMut(ClusterId, usize) -> TextureSlotMeta,
    B: FnMut(ClusterId, usize) -> Option<(i32, i32)>,
{
    compile_scene_draws_with_lights(
        graph,
        vis,
        effects,
        effect_bindings,
        glares,
        &[],
        opts,
        cluster_palette,
        tex_meta,
        bitmap_dims,
    )
}

/// Like [`compile_scene_draws`], additionally injecting external global [`SceneLightDesc`]s
/// (such as weather sun/moon lights, cross-cluster `COMMON.B3D` lights, or vehicle headlight
/// spotlights) into per-packet `light_reaches_sphere` + top-8 priority ranking.
#[allow(clippy::too_many_arguments)]
pub fn compile_scene_draws_with_lights<P, T, B>(
    graph: &SceneGraph,
    vis: &VisibilityFrame,
    effects: Option<&EffectPool>,
    effect_bindings: &[EffectDrawBinding],
    glares: &[GlareEmitterDesc],
    extra_global_lights: &[SceneLightDesc],
    opts: &DrawCompileOptions,
    cluster_palette: P,
    tex_meta: T,
    bitmap_dims: B,
) -> CompiledSceneFrame
where
    P: FnMut(ClusterId) -> Palette256,
    T: FnMut(ClusterId, usize) -> TextureSlotMeta,
    B: FnMut(ClusterId, usize) -> Option<(i32, i32)>,
{
    compile_scene_draws_with_tree_sway(
        graph,
        vis,
        effects,
        effect_bindings,
        glares,
        extra_global_lights,
        None,
        opts,
        cluster_palette,
        tex_meta,
        bitmap_dims,
    )
}

/// Like [`compile_scene_draws_with_lights`], additionally applying read-only presentation-side
/// per-tree `Sign_Swing` spring displacements (`tree_sway`) to visible `$$TreeGenerator1` trees.
#[allow(clippy::too_many_arguments)]
pub fn compile_scene_draws_with_tree_sway<P, T, B>(
    graph: &SceneGraph,
    vis: &VisibilityFrame,
    effects: Option<&EffectPool>,
    effect_bindings: &[EffectDrawBinding],
    glares: &[GlareEmitterDesc],
    extra_global_lights: &[SceneLightDesc],
    tree_sway: Option<&BTreeMap<NodeId, [f32; 2]>>,
    opts: &DrawCompileOptions,
    cluster_palette: P,
    tex_meta: T,
    bitmap_dims: B,
) -> CompiledSceneFrame
where
    P: FnMut(ClusterId) -> Palette256,
    T: FnMut(ClusterId, usize) -> TextureSlotMeta,
    B: FnMut(ClusterId, usize) -> Option<(i32, i32)>,
{
    compile_scene_draws_with_overrides(
        graph,
        LayeredOverrides::empty(),
        vis,
        effects,
        effect_bindings,
        glares,
        extra_global_lights,
        tree_sway,
        opts,
        cluster_palette,
        tex_meta,
        bitmap_dims,
    )
}

/// Like [`compile_scene_draws_with_tree_sway`], additionally honoring read-only
/// [`LayeredOverrides`] for lights and stage-0/stage-1 mesh cluster materials without mutating
/// [`SceneGraph`].
#[allow(clippy::too_many_arguments)]
pub fn compile_scene_draws_with_overrides<P, T, B>(
    graph: &SceneGraph,
    overrides: LayeredOverrides<'_>,
    vis: &VisibilityFrame,
    effects: Option<&EffectPool>,
    effect_bindings: &[EffectDrawBinding],
    glares: &[GlareEmitterDesc],
    extra_global_lights: &[SceneLightDesc],
    tree_sway: Option<&BTreeMap<NodeId, [f32; 2]>>,
    opts: &DrawCompileOptions,
    mut cluster_palette: P,
    mut tex_meta: T,
    mut bitmap_dims: B,
) -> CompiledSceneFrame
where
    P: FnMut(ClusterId) -> Palette256,
    T: FnMut(ClusterId, usize) -> TextureSlotMeta,
    B: FnMut(ClusterId, usize) -> Option<(i32, i32)>,
{
    let mut out = CompiledSceneFrame {
        batches: Vec::with_capacity(vis.packets.len()),
        sprites_2d: Vec::new(),
    };
    let default_root_view =
        PortalViewState::from_camera(&crate::visibility::VisibilityCamera::default());

    // Pre-compile global lights once (`CluNode_VPass` / `Sce_5f39a0`) plus external global lights.
    let mut global_compiled: Vec<SceneLightDesc> = vis
        .global_lights
        .iter()
        .filter_map(|inst| compile_scene_light_with_overrides(graph, overrides, inst))
        .collect();
    global_compiled.extend_from_slice(extra_global_lights);
    // Pre-compile lexically scoped local lights (`Sce_5f3920`).
    let scoped_compiled: Vec<Option<SceneLightDesc>> = vis
        .scoped_lights
        .iter()
        .map(|inst| compile_scene_light_with_overrides(graph, overrides, inst))
        .collect();

    let fixed_light_dir = fixed_vertex_light_dir();
    let mut callback_glares: Vec<GlareEmitterDesc> = Vec::new();
    // Per-call caches avoiding repeated 768-byte `Palette256` copies, fog-ambient conversions,
    // and O(materials) linear scans for `$$TreeGenerator1` variants across thousands of packets.
    let mut last_pal: Option<(ClusterId, Palette256)> = None;
    let mut last_fog: Option<(ClusterId, usize, CompiledFogAmbient)> = None;
    let mut tree_mat_cache: Vec<(ClusterId, [Option<Option<usize>>; 16])> = Vec::new();

    for pkt in &vis.packets {
        let Some(node) = graph.node(pkt.node) else {
            continue;
        };
        let Some(cluster) = graph.cluster(pkt.cluster) else {
            continue;
        };
        let view = vis.views.get(pkt.view_idx).unwrap_or(&default_root_view);
        let pal_ref = match &mut last_pal {
            Some((cid, pal)) if *cid == pkt.cluster => pal,
            slot => {
                *slot = Some((pkt.cluster, cluster_palette(pkt.cluster)));
                &slot.as_ref().expect("populated above").1
            }
        };
        let fog_ambient = match last_fog {
            Some((cid, fidx, fa)) if cid == pkt.cluster && fidx == pkt.fog_idx => fa,
            _ => {
                let fog_scope = vis.fog_scopes.get(pkt.fog_idx).copied().unwrap_or(
                    crate::visibility::ScopedFogAmbient {
                        fog_start: 200.0,
                        fog_end: 800.0,
                        fog_palette_idx: -1,
                        ambient: [0.5, 0.5, 0.5],
                    },
                );
                let fa = compile_fog_ambient(&fog_scope, pal_ref);
                last_fog = Some((pkt.cluster, pkt.fog_idx, fa));
                fa
            }
        };
        let room_env = pkt
            .room_env_idx
            .and_then(|ri| vis.room_envs.get(ri).copied());

        match (&pkt.kind, &node.kind) {
            (DrawPacketKind::Mesh, SceneNodeKind::Mesh { mat_idx, faces, .. }) => {
                let Some(vg_id) = pkt.active_vertex_group else {
                    continue;
                };
                let Some((vertex_kind, vg_verts)) = extract_vertex_group(graph, vg_id) else {
                    continue;
                };
                let active_lights = if global_compiled.is_empty() && pkt.local_light_count == 0 {
                    Vec::new()
                } else {
                    let world_sphere = BoundingSphere::new(
                        node.sphere.center.transform_point(&pkt.world_mat),
                        node.sphere.radius,
                    );
                    gather_packet_lights(
                        pkt,
                        world_sphere,
                        &global_compiled,
                        &scoped_compiled,
                        opts.camera_world_pos,
                        view.far_z,
                    )
                };
                let eye_in_model = model_eye(&pkt.world_mat, &view.cam_view_mat);
                let mvp_mat = pkt
                    .world_mat
                    .mul_mat(&view.cam_view_mat)
                    .mul_mat(&view.proj_mat);

                compile_mesh_packet(
                    pkt,
                    vg_id,
                    &cluster.materials,
                    overrides,
                    *mat_idx,
                    faces,
                    vertex_kind,
                    vg_verts,
                    fixed_light_dir,
                    eye_in_model,
                    &mvp_mat,
                    room_env,
                    pal_ref,
                    &fog_ambient,
                    &active_lights,
                    opts,
                    |tidx| tex_meta(pkt.cluster, tidx),
                    &mut out.batches,
                );
            }
            (DrawPacketKind::FlatFaceChain, SceneNodeKind::FlatFaceChain { pos, faces }) => {
                for ff in faces {
                    // `WireFaceHeader::auxIdx` (`SpriteOutline::aux32`, `framework.cpp:5420-5421`) holds the material index;
                    // `mat_idx` is the detail threshold (`32767`).
                    if ff.aux_idx < 0 || ff.xy.len() < 3 {
                        continue;
                    }
                    let has_uv = (ff.flags & 2) != 0;
                    let cam_perp = ((ff.flags >> 8) & 1) != 0;
                    let uv0: Vec<[f32; 2]> = if has_uv {
                        ff.uvs
                            .iter()
                            .map(|layers| layers.first().copied().unwrap_or([0.0, 0.0]))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    if let Some(batch) = build_sprite_strip_batch(
                        pkt.cluster,
                        Some(pkt.node),
                        pkt.view_idx,
                        pkt.world_mat,
                        *pos,
                        &ff.xy,
                        (!uv0.is_empty()).then_some(uv0.as_slice()),
                        has_uv,
                        cam_perp,
                        pkt.mirror_parity,
                        pkt.alpha,
                        pkt.noz_override,
                        SpriteMaterialMod::None,
                        &cluster.materials,
                        ff.aux_idx as usize,
                        view,
                        pal_ref,
                        &fog_ambient,
                        opts.material_caps,
                        |tidx| tex_meta(pkt.cluster, tidx),
                    ) {
                        out.batches.push(batch);
                    }
                }
            }
            (
                DrawPacketKind::Billboard,
                SceneNodeKind::Billboard {
                    mode,
                    align,
                    pos,
                    image_idx,
                },
            ) => {
                // `Sce_5fab50` -> `Draw_ListItem`: draws `mat.mask_idx` when `mat.flags & 16` is set.
                if *image_idx >= 0
                    && let Some(mat) = cluster.materials.get(*image_idx as usize)
                    && (mat.spec.flags & 16) != 0
                    && mat.spec.mask_idx >= 0
                {
                    let mask_i = mat.spec.mask_idx as usize;
                    if let Some((bw, bh)) = bitmap_dims(pkt.cluster, mask_i)
                        && let Some(cmd) = eval_render_sprite(
                            pkt.cluster,
                            pkt.node,
                            pkt.view_idx,
                            i32::from(*mode),
                            *align,
                            *pos,
                            mask_i,
                            bw,
                            bh,
                            view,
                        )
                    {
                        out.sprites_2d.push(cmd);
                    }
                }
            }
            (
                DrawPacketKind::SpriteLod,
                SceneNodeKind::SpriteLod {
                    pos4,
                    mode,
                    align,
                    draw_pos,
                    levels,
                },
            ) => {
                if let Some(mask_i) = select_sprite_lod_image(*pos4, levels, view)
                    && let Some((bw, bh)) = bitmap_dims(pkt.cluster, mask_i)
                    && let Some(cmd) = eval_render_sprite(
                        pkt.cluster,
                        pkt.node,
                        pkt.view_idx,
                        i32::from(*mode),
                        *align,
                        *draw_pos,
                        mask_i,
                        bw,
                        bh,
                        view,
                    )
                {
                    out.sprites_2d.push(cmd);
                }
            }
            (DrawPacketKind::PointCloud, SceneNodeKind::PointCloud { points }) => {
                if !points.is_empty()
                    && let Some(mat_state) = compile_unlit_point_material(&fog_ambient)
                {
                    let vertices: Vec<SceneVertex3D> = points
                        .iter()
                        .map(|&(p, col)| SceneVertex3D {
                            pos: [p.x, p.y, p.z],
                            normal: [0.0, 0.0, 1.0],
                            color: col as u32,
                            specular: 0xFF00_0000,
                            uv0: [0.0, 0.0],
                            uv1: [0.0, 0.0],
                        })
                        .collect();
                    out.batches.push(SceneDrawBatch {
                        cluster: pkt.cluster,
                        node: Some(pkt.node),
                        view_idx: pkt.view_idx,
                        world_mat: pkt.world_mat,
                        primitive: ScenePrimitive::PointList,
                        cull_mode: SceneCullMode::Cw,
                        material: mat_state,
                        fog_ambient,
                        lights: Vec::new(),
                        unlit_tint_rgba: None,
                        geometry: SceneBatchGeometry::Dynamic {
                            vertices,
                            indices: Vec::new(),
                        },
                    });
                }
            }
            (DrawPacketKind::ProceduralTree, SceneNodeKind::Callback { info, .. }) => {
                let flags = info.a as u32;
                let lv = (flags >> 4) & 15;
                let lv_idx = lv as usize;
                let mat_opt = if let Some((_, table)) = tree_mat_cache
                    .iter_mut()
                    .find(|(cid, _)| *cid == pkt.cluster)
                {
                    *table[lv_idx]
                        .get_or_insert_with(|| resolve_tree_material_idx(&cluster.materials, lv))
                } else {
                    let mut table = [None; 16];
                    let resolved = resolve_tree_material_idx(&cluster.materials, lv);
                    table[lv_idx] = Some(resolved);
                    tree_mat_cache.push((pkt.cluster, table));
                    resolved
                };
                if let Some(mat_idx) = mat_opt {
                    let extra_sway = tree_sway
                        .and_then(|m| m.get(&pkt.node).copied())
                        .unwrap_or([0.0, 0.0]);
                    if let Some(batch) = compile_procedural_tree_batch_inner(
                        pkt.cluster,
                        pkt.node,
                        pkt.view_idx,
                        pkt.world_mat,
                        node.sphere.center,
                        node.sphere.radius,
                        flags,
                        false,
                        pkt.alpha,
                        pkt.noz_override,
                        extra_sway,
                        &cluster.materials,
                        mat_idx,
                        view,
                        pal_ref,
                        &fog_ambient,
                        &global_compiled,
                        opts,
                        |tidx| tex_meta(pkt.cluster, tidx),
                    ) {
                        out.batches.push(batch);
                    }
                }
            }
            (DrawPacketKind::PeopleBillboard, SceneNodeKind::Callback { info, .. }) => {
                if let Some(batch) = compile_people_billboard_batch(
                    pkt,
                    node.sphere.center,
                    info,
                    &cluster.materials,
                    view,
                    pal_ref,
                    &fog_ambient,
                    opts,
                    |tidx| tex_meta(pkt.cluster, tidx),
                ) {
                    out.batches.push(batch);
                }
            }
            (DrawPacketKind::LampGlow, SceneNodeKind::Callback { info, .. }) => {
                collect_lamp_glow_emitters(
                    graph,
                    pkt,
                    node.sphere.center,
                    info,
                    opts.camera_world_pos,
                    &mut callback_glares,
                );
            }
            _ => {}
        }
    }

    // Compile active `EffectPool` particle quads (`Effect_Draw*` & `Fx_GlowDraw`).
    if let Some(pool) = effects {
        for bind in effect_bindings {
            let Some(inst) = pool.get(bind.handle) else {
                continue;
            };
            let Some(cluster) = graph.cluster(bind.cluster) else {
                continue;
            };
            let view = vis.views.get(bind.view_idx).unwrap_or(&default_root_view);
            let sphere = BoundingSphere::new(inst.sphere_pos, effect_bound_radius(&inst.quad));
            if view_sphere_clip(
                &view.mvp_mat,
                view.near_z,
                view.far_z,
                view.has_d3d_device,
                sphere,
            ) == FrustumClipFlags::OUTSIDE
            {
                continue;
            }
            let pal = cluster_palette(bind.cluster);
            let fog_scope = vis.fog_scopes.get(bind.fog_idx).copied().unwrap_or(
                crate::visibility::ScopedFogAmbient {
                    fog_start: 200.0,
                    fog_end: 800.0,
                    fog_palette_idx: -1,
                    ambient: [0.5, 0.5, 0.5],
                },
            );
            let fog_ambient = compile_fog_ambient(&fog_scope, &pal);

            let quad = match bind.dust_glow {
                Some(glow) => compute_fx_glow_dust_quad(
                    inst.pos,
                    opts.camera_world_pos,
                    opts.camera_yaw,
                    glow,
                ),
                None => inst.quad,
            };
            let xy = [
                [quad.x[0], quad.z[0]],
                [quad.x[1], quad.z[1]],
                [quad.x[2], quad.z[2]],
                [quad.x[3], quad.z[3]],
            ];
            let uvs = [
                [quad.u[0], quad.v[0]],
                [quad.u[1], quad.v[1]],
                [quad.u[2], quad.v[2]],
                [quad.u[3], quad.v[3]],
            ];
            if let Some(batch) = build_sprite_strip_batch(
                bind.cluster,
                None,
                bind.view_idx,
                view.model_mat,
                inst.pos,
                &xy,
                Some(&uvs),
                true,
                bind.camera_perpendicular,
                bind.mirror_parity ^ view.mirror_parity,
                255,
                false,
                SpriteMaterialMod::Effect {
                    mode: inst.fade_mode,
                    duration: inst.duration,
                    elapsed: inst.elapsed,
                    tint_palette_idx: bind.tint_palette_idx,
                },
                &cluster.materials,
                bind.material_idx,
                view,
                &pal,
                &fog_ambient,
                opts.material_caps,
                |tidx| tex_meta(bind.cluster, tidx),
            ) {
                out.batches.push(batch);
            }
        }
    }

    // Compile `Fx_GlareDraw` vehicle/streetlamp cone glares (`effects.cpp:7527-7615`).
    for glare in glares.iter().chain(callback_glares.iter()) {
        let Some(cluster) = graph.cluster(glare.cluster) else {
            continue;
        };
        let view = vis.views.get(glare.view_idx).unwrap_or(&default_root_view);
        if view_sphere_clip(
            &view.mvp_mat,
            view.near_z,
            view.far_z,
            view.has_d3d_device,
            glare.sphere,
        ) == FrustumClipFlags::OUTSIDE
        {
            continue;
        }
        let pal = cluster_palette(glare.cluster);
        let fog_scope = vis.fog_scopes.get(glare.fog_idx).copied().unwrap_or(
            crate::visibility::ScopedFogAmbient {
                fog_start: 200.0,
                fog_end: 800.0,
                fog_palette_idx: -1,
                ambient: [0.5, 0.5, 0.5],
            },
        );
        let fog_ambient = compile_fog_ambient(&fog_scope, &pal);
        let near_scale = if view.near_z.abs() > 1e-6 {
            view.near_z
        } else {
            1.0
        };
        let scaled_fog_start = fog_scope.fog_start / near_scale;
        let scaled_fog_end = fog_scope.fog_end / near_scale;
        let (draw_pos, xy, uvs, mat_alpha) = compute_fx_glare_quad(
            glare,
            opts.camera_world_pos,
            opts.camera_yaw,
            scaled_fog_start,
            scaled_fog_end,
        );
        if let Some(batch) = build_sprite_strip_batch(
            glare.cluster,
            None,
            glare.view_idx,
            view.model_mat,
            draw_pos,
            &xy,
            Some(&uvs),
            true,
            false,
            glare.mirror_parity ^ view.mirror_parity,
            255,
            false,
            SpriteMaterialMod::GlareAlpha(mat_alpha),
            &cluster.materials,
            glare.material_idx,
            view,
            &pal,
            &fog_ambient,
            opts.material_caps,
            |tidx| tex_meta(glare.cluster, tidx),
        ) {
            out.batches.push(batch);
        }
    }

    out
}
