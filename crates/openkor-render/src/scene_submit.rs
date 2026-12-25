//! Direct pure-Rust `openkor-scene` -> `openkor-render` frame submission: compiled 3D draw
//! batches, 2D sprites, `BACKFILES` horizon backdrops, sky domes, and rear-view mirrors.

use std::collections::BTreeMap;

use openkor_formats::plm::rgb565_to_rgb888;
use openkor_math::{Mat3x4, Vec3};
use openkor_scene::{
    BackdropBandColor, BackdropStrip, BoundingSphere, ClusterId, CompiledMaterialState,
    CompiledSceneFrame, DrawCompileOptions, EffectDrawBinding, EffectPool, GlareEmitterDesc,
    LayeredOverrides, MatrixApplyMode, NodeId, PortalViewState, SceneAddressMode,
    SceneBatchGeometry, SceneCompareFunc, SceneCullMode, SceneDrawBatch, SceneFilterMode,
    SceneGraph, SceneLightDesc, SceneLightType, SceneNodeKind, ScenePrimitive, SceneStageOp,
    SceneVertex3D, ScopedFogAmbient, ShadowCasterPacket, StageTextureSource, StaticMeshKey,
    VisibilityCamera, VisibilityFrame, build_d3d_camera_matrices, collect_visible,
    collect_visible_interpolated_with_overrides, compile_scene_draws_with_lights,
    compile_scene_draws_with_overrides, compile_static_mesh_into, compute_sky_placement,
    sphere_merge,
};
use openkor_vfs::Vfs;

use crate::engine::RenderEngine;
use crate::formats_upload::{SceneAssetBank, TextureAlphaKind};
use crate::pixels::unpack_d3d_argb;
use crate::semantic_material::{SemanticMaterial, SurfaceClass, SurfaceFlags};
use crate::shadows::light_horizontal_right;
use crate::types::{
    BlendFactor, ClearFlags, CompareFunc, CullMode, Draw2DBatchDesc, Draw3DState, FillMode,
    FilterMode, HudTransform, InstanceTransform, LightDesc, LightType, LogicalViewport,
    MAX_SHADER_LIGHTS, MaterialDesc, PbrTextureMaps, PixelViewport, PrimitiveType, Quad2DSource,
    RenderError, ScissorRect, ShadowDrawDesc, StageState, TexAddress, TextureId, Vertex2D,
    Vertex3D,
};

/// Maximum vertices packed into a single world-space merged dynamic `TriangleList` draw.
const MAX_MERGED_DYNAMIC_VERTICES: usize = 65_536;

#[inline]
const fn canonical_f32_bits(v: f32) -> u32 {
    if v.is_nan() {
        0x7fc0_0000
    } else if v == 0.0 {
        0
    } else {
        v.to_bits()
    }
}

#[inline]
fn canonical_f32_array<const N: usize>(arr: [f32; N]) -> [u32; N] {
    arr.map(canonical_f32_bits)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct PixelViewportKey {
    x: i32,
    y: i32,
    width: i32,
    height: i32,
    min_depth: u32,
    max_depth: u32,
}

impl PixelViewportKey {
    #[inline]
    fn from_vp(vp: &PixelViewport) -> Self {
        let PixelViewport {
            x,
            y,
            width,
            height,
            min_depth,
            max_depth,
        } = *vp;
        Self {
            x,
            y,
            width,
            height,
            min_depth: canonical_f32_bits(min_depth),
            max_depth: canonical_f32_bits(max_depth),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct LogicalViewportKey {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

impl LogicalViewportKey {
    #[inline]
    fn from_vp(vp: &LogicalViewport) -> Self {
        let LogicalViewport {
            x,
            y,
            width,
            height,
        } = *vp;
        Self {
            x: canonical_f32_bits(x),
            y: canonical_f32_bits(y),
            width: canonical_f32_bits(width),
            height: canonical_f32_bits(height),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct HudTransformKey {
    active: bool,
    apply_to_viewport: bool,
    src_anchor_x: u32,
    src_anchor_y: u32,
    dst_anchor_x: u32,
    dst_anchor_y: u32,
    scale_x: u32,
    scale_y: u32,
}

impl HudTransformKey {
    #[inline]
    fn from_xform(xf: &HudTransform) -> Self {
        let HudTransform {
            active,
            apply_to_viewport,
            src_anchor_x,
            src_anchor_y,
            dst_anchor_x,
            dst_anchor_y,
            scale_x,
            scale_y,
        } = *xf;
        Self {
            active,
            apply_to_viewport,
            src_anchor_x: canonical_f32_bits(src_anchor_x),
            src_anchor_y: canonical_f32_bits(src_anchor_y),
            dst_anchor_x: canonical_f32_bits(dst_anchor_x),
            dst_anchor_y: canonical_f32_bits(dst_anchor_y),
            scale_x: canonical_f32_bits(scale_x),
            scale_y: canonical_f32_bits(scale_y),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MaterialDescKey {
    diffuse: [u32; 4],
    ambient: [u32; 4],
    emissive: [u32; 4],
}

impl MaterialDescKey {
    #[inline]
    fn from_desc(m: &MaterialDesc) -> Self {
        let MaterialDesc {
            diffuse,
            ambient,
            emissive,
        } = *m;
        Self {
            diffuse: canonical_f32_array(diffuse),
            ambient: canonical_f32_array(ambient),
            emissive: canonical_f32_array(emissive),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct SemanticMaterialKey {
    class: SurfaceClass,
    flags: u32,
    roughness: u32,
    metallic: u32,
    clearcoat: u32,
    emissive_gain: u32,
}

impl SemanticMaterialKey {
    #[inline]
    fn from_mat(sem: &SemanticMaterial) -> Self {
        let SemanticMaterial {
            class,
            flags,
            roughness,
            metallic,
            clearcoat,
            emissive_gain,
        } = *sem;
        Self {
            class,
            flags,
            roughness: canonical_f32_bits(roughness),
            metallic: canonical_f32_bits(metallic),
            clearcoat: canonical_f32_bits(clearcoat),
            emissive_gain: canonical_f32_bits(emissive_gain),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct StageStateKey {
    texture: TextureId,
    color_op: u32,
    color_arg1: u32,
    color_arg2: u32,
    alpha_op: u32,
    alpha_arg1: u32,
    alpha_arg2: u32,
    tex_coord_index: u32,
    tex_transform_flags: u32,
    tex_matrix: [u32; 16],
    address_u: TexAddress,
    address_v: TexAddress,
    mag_filter: FilterMode,
    min_filter: FilterMode,
    mip_enabled: bool,
    planar_refl_active: bool,
    planar_refl_scale: [u32; 2],
}

impl StageStateKey {
    #[inline]
    fn from_stage(s: &StageState) -> Self {
        let StageState {
            texture,
            color_op,
            color_arg1,
            color_arg2,
            alpha_op,
            alpha_arg1,
            alpha_arg2,
            tex_coord_index,
            tex_transform_flags,
            tex_matrix,
            address_u,
            address_v,
            mag_filter,
            min_filter,
            mip_enabled,
            planar_refl_active,
            planar_refl_scale,
        } = *s;
        Self {
            texture,
            color_op,
            color_arg1,
            color_arg2,
            alpha_op,
            alpha_arg1,
            alpha_arg2,
            tex_coord_index,
            tex_transform_flags,
            tex_matrix: canonical_f32_array(tex_matrix),
            address_u,
            address_v,
            mag_filter,
            min_filter,
            mip_enabled,
            planar_refl_active,
            planar_refl_scale: canonical_f32_array(planar_refl_scale),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct LightDescKey {
    kind: LightType,
    position: [u32; 3],
    direction: [u32; 3],
    diffuse: [u32; 4],
    ambient: [u32; 4],
    attenuation: [u32; 3],
    range: u32,
    falloff: u32,
    theta: u32,
    phi: u32,
    grazing_lift: u32,
    shadow_slot: i32,
    shadow_strength: u32,
}

impl LightDescKey {
    #[inline]
    fn from_desc(l: &LightDesc) -> Self {
        let LightDesc {
            kind,
            position,
            direction,
            diffuse,
            ambient,
            attenuation,
            range,
            falloff,
            theta,
            phi,
            grazing_lift,
            shadow_slot,
            shadow_strength,
        } = *l;
        Self {
            kind,
            position: canonical_f32_array(position),
            direction: canonical_f32_array(direction),
            diffuse: canonical_f32_array(diffuse),
            ambient: canonical_f32_array(ambient),
            attenuation: canonical_f32_array(attenuation),
            range: canonical_f32_bits(range),
            falloff: canonical_f32_bits(falloff),
            theta: canonical_f32_bits(theta),
            phi: canonical_f32_bits(phi),
            grazing_lift: canonical_f32_bits(grazing_lift),
            shadow_slot,
            shadow_strength: canonical_f32_bits(shadow_strength),
        }
    }
}

/// Exhaustive total-order grouping key derived from [`Draw3DState`] (excluding only per-instance
/// `world_matrix` and `unlit_tint_rgba`, plus per-draw `lights` when the active render phase
/// ignores per-draw lights). High-selectivity material/texture fields are ordered first for fast
/// comparison short-circuiting, and `lights` stays an empty `Vec` (zero heap allocation) in
/// Prepass, Clustered Forward+, ForwardHemi, and unlit draws.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct Draw3DGroupKey {
    stages: [StageStateKey; crate::types::MAX_TEXTURE_STAGES],
    pbr_maps: PbrTextureMaps,
    semantic_material: SemanticMaterialKey,
    material: MaterialDescKey,
    tex_factor: [u32; 4],
    cull_mode: CullMode,
    alpha_blend_enable: bool,
    alpha_test_enable: bool,
    alpha_to_coverage: bool,
    z_enable: bool,
    z_write_enable: bool,
    z_func: CompareFunc,
    src_blend: BlendFactor,
    dst_blend: BlendFactor,
    alpha_func: CompareFunc,
    alpha_ref: u8,
    color_key_enable: bool,
    lighting_enable: bool,
    color_vertex: bool,
    diff_mat_src: u32,
    amb_mat_src: u32,
    emis_mat_src: u32,
    global_ambient: [u32; 4],
    fog_enable: bool,
    fog_mode: u32,
    fog_start: u32,
    fog_end: u32,
    fog_density: u32,
    fog_color: [u32; 4],
    specular_enable: bool,
    primitive: PrimitiveType,
    fill_mode: FillMode,
    is_rhw: bool,
    has_normal: bool,
    has_diffuse: bool,
    has_specular: bool,
    pixel_viewport: PixelViewportKey,
    logical_viewport: LogicalViewportKey,
    hud_xform: HudTransformKey,
    view_matrix: [u32; 16],
    proj_matrix: [u32; 16],
    lights: Vec<LightDescKey>,
}

impl Draw3DGroupKey {
    fn from_state(state: &Draw3DState, include_lights: bool) -> Self {
        let Draw3DState {
            primitive,
            is_rhw,
            has_normal,
            has_diffuse,
            has_specular,
            pixel_viewport,
            logical_viewport,
            hud_xform,
            world_matrix: _,
            view_matrix,
            proj_matrix,
            z_enable,
            z_write_enable,
            z_func,
            cull_mode,
            fill_mode,
            alpha_blend_enable,
            src_blend,
            dst_blend,
            alpha_test_enable,
            alpha_func,
            alpha_ref,
            color_key_enable,
            lighting_enable,
            color_vertex,
            diff_mat_src,
            amb_mat_src,
            emis_mat_src,
            global_ambient,
            material,
            light_count,
            lights,
            fog_enable,
            fog_mode,
            fog_start,
            fog_end,
            fog_density,
            fog_color,
            specular_enable,
            tex_factor,
            unlit_tint_rgba: _,
            semantic_material,
            alpha_to_coverage,
            pbr_maps,
            stages,
        } = state;

        let eff_light_count = if *lighting_enable && include_lights {
            (*light_count).min(MAX_SHADER_LIGHTS)
        } else {
            0
        };
        let light_keys = if eff_light_count == 0 {
            Vec::new()
        } else {
            lights
                .iter()
                .take(eff_light_count)
                .map(LightDescKey::from_desc)
                .collect()
        };

        Self {
            stages: [
                StageStateKey::from_stage(&stages[0]),
                StageStateKey::from_stage(&stages[1]),
            ],
            pbr_maps: *pbr_maps,
            semantic_material: SemanticMaterialKey::from_mat(semantic_material),
            material: MaterialDescKey::from_desc(material),
            tex_factor: canonical_f32_array(*tex_factor),
            cull_mode: *cull_mode,
            alpha_blend_enable: *alpha_blend_enable,
            alpha_test_enable: *alpha_test_enable,
            alpha_to_coverage: *alpha_to_coverage,
            z_enable: *z_enable,
            z_write_enable: *z_write_enable,
            z_func: *z_func,
            src_blend: *src_blend,
            dst_blend: *dst_blend,
            alpha_func: *alpha_func,
            alpha_ref: *alpha_ref,
            color_key_enable: *color_key_enable,
            lighting_enable: *lighting_enable,
            color_vertex: *color_vertex,
            diff_mat_src: *diff_mat_src,
            amb_mat_src: *amb_mat_src,
            emis_mat_src: *emis_mat_src,
            global_ambient: canonical_f32_array(*global_ambient),
            fog_enable: *fog_enable,
            fog_mode: *fog_mode,
            fog_start: canonical_f32_bits(*fog_start),
            fog_end: canonical_f32_bits(*fog_end),
            fog_density: canonical_f32_bits(*fog_density),
            fog_color: canonical_f32_array(*fog_color),
            specular_enable: *specular_enable,
            primitive: *primitive,
            fill_mode: *fill_mode,
            is_rhw: *is_rhw,
            has_normal: *has_normal,
            has_diffuse: *has_diffuse,
            has_specular: *has_specular,
            pixel_viewport: PixelViewportKey::from_vp(pixel_viewport),
            logical_viewport: LogicalViewportKey::from_vp(logical_viewport),
            hud_xform: HudTransformKey::from_xform(hud_xform),
            view_matrix: canonical_f32_array(*view_matrix),
            proj_matrix: canonical_f32_array(*proj_matrix),
            lights: light_keys,
        }
    }
}

/// Deterministic shadow caster consolidation key (excluding per-instance `world_matrix`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct ShadowGroupKey {
    cull_mode: CullMode,
    cutout_texture: Option<TextureId>,
    address_u: TexAddress,
    address_v: TexAddress,
}

#[inline]
fn is_dynamic_merge_eligible(
    batch: &SceneDrawBatch,
    state: &Draw3DState,
    pass: u8,
    desktop_prepass: bool,
) -> bool {
    batch.primitive == ScenePrimitive::TriangleList
        && !state.is_rhw
        && state.unlit_tint_rgba == [1.0, 1.0, 1.0, 1.0]
        && (pass != 0 || !desktop_prepass || state.light_count == 0)
}

#[inline]
fn transform_scene_vertex_to_world(v: &SceneVertex3D, world_mat: &Mat3x4) -> Vertex3D {
    let m = &world_mat.m;
    let wx = m[0] * v.pos[0] + m[3] * v.pos[1] + m[6] * v.pos[2] + m[9];
    let wy = m[1] * v.pos[0] + m[4] * v.pos[1] + m[7] * v.pos[2] + m[10];
    let wz = m[2] * v.pos[0] + m[5] * v.pos[1] + m[8] * v.pos[2] + m[11];
    let nx = m[0] * v.normal[0] + m[3] * v.normal[1] + m[6] * v.normal[2];
    let ny = m[1] * v.normal[0] + m[4] * v.normal[1] + m[7] * v.normal[2];
    let nz = m[2] * v.normal[0] + m[5] * v.normal[1] + m[8] * v.normal[2];
    let nlen = (nx * nx + ny * ny + nz * nz).sqrt();
    let world_n = if nlen > 1e-6 {
        [nx / nlen, ny / nlen, nz / nlen]
    } else {
        [0.0, 0.0, 1.0]
    };
    Vertex3D::from_d3d_argb([wx, wy, wz], world_n, v.color, v.uv0, v.uv1)
}

#[inline]
fn append_rebased_triangle_indices(
    out_indices: &mut Vec<u32>,
    base_vtx: u32,
    vertex_count: usize,
    indices: &[u32],
) {
    if indices.is_empty() {
        let tri_len = (vertex_count / 3) * 3;
        out_indices.reserve(tri_len);
        for i in 0..tri_len {
            out_indices.push(base_vtx + i as u32);
        }
    } else {
        let tri_len = (indices.len() / 3) * 3;
        out_indices.reserve(tri_len);
        for tri in indices[..tri_len].as_chunks::<3>().0 {
            if (tri[0] as usize) < vertex_count
                && (tri[1] as usize) < vertex_count
                && (tri[2] as usize) < vertex_count
            {
                out_indices.push(base_vtx + tri[0]);
                out_indices.push(base_vtx + tri[1]);
                out_indices.push(base_vtx + tri[2]);
            }
        }
    }
}

struct StaticDrawGroup {
    mesh_key: StaticMeshKey,
    state: Draw3DState,
    instances: Vec<InstanceTransform>,
}

struct DynamicDrawGroup {
    state: Draw3DState,
    batches: Vec<(usize, usize)>,
}

enum Pass0ZWriteSlot {
    Static(usize),
    DynMerged(usize),
    Single {
        frame_idx: usize,
        batch_idx: usize,
        state: Box<Draw3DState>,
    },
}

enum ConsecutiveRun {
    Empty,
    Static {
        key: (StaticMeshKey, Draw3DGroupKey),
        state: Box<Draw3DState>,
        instances: Vec<InstanceTransform>,
    },
    DynMerged {
        key: Draw3DGroupKey,
        state: Box<Draw3DState>,
        batches: Vec<(usize, usize)>,
    },
}

struct ShadowStaticGroup {
    mesh_key: StaticMeshKey,
    desc: ShadowDrawDesc,
    world_matrices: Vec<[f32; 16]>,
}

struct ShadowDynamicGroup {
    desc: ShadowDrawDesc,
    batches: Vec<(usize, usize)>,
}

/// Converts an `openkor-math` [`Mat3x4`] into a D3D7 / WGSL column-major 4×4 matrix
/// matching [`build_d3d_camera_matrices`] (`[m0,m1,m2,0, m3,m4,m5,0, m6,m7,m8,0, m9,m10,m11,1]`).
#[inline]
#[must_use]
pub const fn mat3x4_to_col_major_4x4(m: &Mat3x4) -> [f32; 16] {
    [
        m.m[0], m.m[1], m.m[2], 0.0, //
        m.m[3], m.m[4], m.m[5], 0.0, //
        m.m[6], m.m[7], m.m[8], 0.0, //
        m.m[9], m.m[10], m.m[11], 1.0,
    ]
}

/// Builds a retail Z-up perspective projection matrix (`CamNode_Apply` in `clusters.cpp:983-989`),
/// optionally applying Hor+ widescreen horizontal widening when `native_aspect` is `Some(aspect > 1.34)`.
#[must_use]
pub fn build_perspective_proj(
    fov_h: f32,
    fov_w: f32,
    mirror: bool,
    native_aspect: Option<f32>,
) -> Mat3x4 {
    let sx = if mirror { -2.0 } else { 2.0 } / fov_h.max(1e-4);
    let sy = 2.0 / fov_w.max(1e-4);
    let base = Mat3x4::from_array([
        sx, 0.0, 0.0, //
        0.0, 1.0, 0.0, //
        0.0, 0.0, sy, //
        0.0, 0.0, 0.0,
    ]);
    if mirror {
        base
    } else {
        build_d3d_camera_matrices(&Mat3x4::IDENTITY, &base, 1.0, native_aspect).1
    }
}

/// Builds a rear-view mirror [`VisibilityCamera`] from a forward camera pose (`Mirror_Draw` in
/// `world_objects.cpp:3845-3990`, `CamNode_Apply` in `clusters.cpp:983-989`):
/// rotates view `180°` around camera Z (`RotZ(pi)`), negates `proj_mat.m[0]` (`mirror_parity == true`),
/// uses mirror rect aspect (`fov_h = 1.0, fov_w = h / w`), seeds `fog_scope`, and sets `far_z`.
#[must_use]
pub fn build_mirror_camera(
    forward_view_mat: &Mat3x4,
    mirror_rect: ScissorRect,
    near_z: f64,
    far_z: f64,
    fog_scope: ScopedFogAmbient,
) -> VisibilityCamera {
    let mw = mirror_rect.width.max(1);
    let mh = mirror_rect.height.max(1);
    let rot_back = Mat3x4::rotation_z(core::f32::consts::PI);
    // In row-vector Z-up space (`p_cam = p_world * cam_view`), rotating the camera 180 deg around Z
    // post-multiplies `cam_view` by `RotZ(pi)`.
    let mirror_view = forward_view_mat.mul_mat(&rot_back);
    let fov_h = 1.0_f32;
    let fov_w = (mh as f32) / (mw as f32);
    let proj_mat = build_perspective_proj(fov_h, fov_w, true, None);
    VisibilityCamera {
        view_mat: mirror_view,
        proj_mat,
        viewport_width: mw as i32,
        viewport_height: mh as i32,
        near_z,
        far_z,
        has_d3d_device: true,
        fog_start: fog_scope.fog_start,
        fog_end: fog_scope.fog_end,
        fog_palette_idx: fog_scope.fog_palette_idx,
        ambient: fog_scope.ambient,
        ..VisibilityCamera::default()
    }
}

/// Target window rectangle and render flags for [`SceneSubmitter::submit_compiled_frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameRenderParams {
    /// Destination pixel rectangle `[min_x, min_y, max_x, max_y]`.
    pub win_rect: [i32; 4],
    /// Logical coordinate space `(width, height)` for 2D sprites and backdrops.
    pub logical_size: (u32, u32),
    /// Render 3D triangles in wireframe when supported by the active `wgpu` adapter.
    pub wireframe: bool,
    /// Force fog off (used by sky-dome passes and viewer inspection toggles).
    pub fog_override_disabled: bool,
    /// Stamps [`crate::semantic_material::SurfaceFlags::IS_SKY`] on all submitted draws so
    /// sky-dome / celestial / horizon-dome passes stay isolated from world clustered lighting.
    pub is_sky_pass: bool,
    /// Strips [`crate::semantic_material::SurfaceFlags::RECEIVES_SHADOW`] on all submitted draws
    /// (used by camera/cab-local 3D passes like the interior cabin and chase-cam mini-panel so
    /// world-space CSM maps near `(0, 0, 0)` never project onto local-space geometry).
    pub disable_shadows: bool,
    /// Deviation DEV-050: optional per-pass multiplier/gate for sidecar `PBR_MAP_EMISSIVE` maps.
    /// `None` preserves default material emissive gain; `Some(g)` with `g <= 1e-4` clears
    /// `PBR_MAP_EMISSIVE` cleanly (preventing `scene_3d.wgsl` from treating `0.0` as `1.0`),
    /// while positive values clamp `semantic_material.emissive_gain` into `1e-3..=8.0`.
    pub emissive_gain_override: Option<f32>,
}

impl FrameRenderParams {
    #[must_use]
    pub const fn full_target(width: u32, height: u32) -> Self {
        Self {
            win_rect: [0, 0, width as i32, height as i32],
            logical_size: (width, height),
            wireframe: false,
            fog_override_disabled: false,
            is_sky_pass: false,
            disable_shadows: false,
            emissive_gain_override: None,
        }
    }
}

/// Grid resolution of a projected curved retail cylinder rain-glass mesh (`DEV-050`).
pub const CYLINDER_GLASS_COLS: usize = 32;
pub const CYLINDER_GLASS_ROWS: usize = 8;

/// Cached vertex sample for a curved retail cylinder rain-glass mesh (`DEV-050`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurvedCylinderGlassSample {
    /// Curved vertex position in glass-local space (`cab_to_glass * cyl_cab`).
    pub pos_local: Vec3,
    /// Curved vertex position in cab-root space (`cab * (cab_radius * 1.02 / range)`),
    /// used per frame to evaluate dynamic `env_kind == 3` refraction `uv1`.
    pub pos_cab: Vec3,
    /// Glass-local surface normal.
    pub normal: Vec3,
    /// Preserved Stage-0 droplet/wiper UV (`glass.txr`).
    pub uv0: [f32; 2],
}

/// Precomputed `32×8` curved cylindrical rain-glass mesh for a retail `CABINES.B3D` cabin (`DEV-050`).
#[derive(Debug, Clone, PartialEq)]
pub struct CurvedCylinderGlass {
    /// Non-degenerate `GlassSpace -> Cab` matrix (row 1 restored if retail `front` was zero).
    pub restored_glass_to_cab: Mat3x4,
    /// `33 × 9 = 297` curved vertices ordered row-major.
    pub samples: Vec<CurvedCylinderGlassSample>,
    /// `32 × 8 × 6 = 1536` triangle indices matching retail 1-sided fan winding.
    pub indices: Vec<u32>,
}

/// Restores a degenerate retail `*GlassSpace` matrix whose `front` row (`m[3..6]`) is zero
/// (as in retail `ZilGlassSpace`, `DafGlassSpace`, and `GazelGlassSpace`) using
/// `front = up.cross(right).normalized()` (`DEV-050`). Returns `None` if the restored matrix
/// remains singular or non-finite.
#[must_use]
pub fn restore_retail_glass_space(glass_to_cab: Mat3x4) -> Option<Mat3x4> {
    let mut m = glass_to_cab;
    if m.m.iter().any(|v| !v.is_finite()) {
        return None;
    }
    if m.determinant().abs() <= 1e-6 {
        let right = Vec3::new(m.m[0], m.m[1], m.m[2]);
        let up = Vec3::new(m.m[6], m.m[7], m.m[8]);
        let front = up.cross(right);
        let len = front.length();
        if !len.is_finite() || len <= 1e-6 {
            return None;
        }
        let fnrm = front * (1.0_f32 / (len as f32));
        m.m[3] = fnrm.x;
        m.m[4] = fnrm.y;
        m.m[5] = fnrm.z;
    }
    if !m.determinant().is_finite() || m.determinant().abs() <= 1e-6 {
        return None;
    }
    Some(m)
}

/// Projects a 4-vertex retail `CABINES.B3D` `Glass` quad along eye-origin rays onto a `32×8`
/// cylindrical grid at `cab_radius * 1.02` (`DEV-050`, read-only parity with `InitCylinderGlass`).
///
/// Each input vertex is `(local_pos, uv0)`. Returns `None` if `cab_radius` is non-positive,
/// the 4 vertices do not form a valid UV rectangle, `glass_to_cab` cannot be inverted, or any
/// projected sample falls on the cylinder axis (`hypot(cab.x, cab.y) <= 0.01`).
#[must_use]
pub fn build_curved_cylinder_glass(
    quad_verts: [(Vec3, [f32; 2]); 4],
    glass_to_cab: Mat3x4,
    cab_radius: f32,
) -> Option<CurvedCylinderGlass> {
    if !cab_radius.is_finite() || cab_radius <= 0.05 {
        return None;
    }
    let restored = restore_retail_glass_space(glass_to_cab)?;
    let cab_to_glass = restored.inverse();
    if cab_to_glass.m.iter().any(|v| !v.is_finite()) {
        return None;
    }

    let mut u_min = quad_verts[0].1[0];
    let mut u_max = u_min;
    let mut v_min = quad_verts[0].1[1];
    let mut v_max = v_min;
    for &(pos, uv) in &quad_verts {
        if !pos.x.is_finite()
            || !pos.y.is_finite()
            || !pos.z.is_finite()
            || !uv[0].is_finite()
            || !uv[1].is_finite()
        {
            return None;
        }
        u_min = u_min.min(uv[0]);
        u_max = u_max.max(uv[0]);
        v_min = v_min.min(uv[1]);
        v_max = v_max.max(uv[1]);
    }
    if (u_max - u_min).abs() < 1e-4 || (v_max - v_min).abs() < 1e-4 {
        return None;
    }

    // Classify the 4 corners into `[0]=(u0,v0), [1]=(u1,v0), [2]=(u0,v1), [3]=(u1,v1)`.
    let mut corners = [Vec3::ZERO; 4];
    let mut found = [false; 4];
    for &(pos, uv) in &quad_verts {
        let col = if (uv[0] - u_min).abs() < 1e-4 {
            0usize
        } else if (uv[0] - u_max).abs() < 1e-4 {
            1usize
        } else {
            return None;
        };
        let row = if (uv[1] - v_min).abs() < 1e-4 {
            0usize
        } else if (uv[1] - v_max).abs() < 1e-4 {
            1usize
        } else {
            return None;
        };
        let slot = row * 2 + col;
        if found[slot] {
            return None;
        }
        found[slot] = true;
        corners[slot] = pos;
    }

    let normal_raw = (corners[2] - corners[0]).cross(corners[1] - corners[0]);
    let normal_len = normal_raw.length();
    let normal = if normal_len.is_finite() && normal_len > 1e-6 {
        normal_raw * (1.0_f32 / (normal_len as f32))
    } else {
        Vec3::new(0.0, -1.0, 0.0)
    };

    let target_r = cab_radius * 1.02;
    let mut samples = Vec::with_capacity((CYLINDER_GLASS_COLS + 1) * (CYLINDER_GLASS_ROWS + 1));
    for row in 0..=CYLINDER_GLASS_ROWS {
        let b = (row as f32) / (CYLINDER_GLASS_ROWS as f32);
        let one_minus_b = 1.0 - b;
        for col in 0..=CYLINDER_GLASS_COLS {
            let a = (col as f32) / (CYLINDER_GLASS_COLS as f32);
            let one_minus_a = 1.0 - a;
            let top = corners[0] * one_minus_a + corners[1] * a;
            let bot = corners[2] * one_minus_a + corners[3] * a;
            let plane = top * one_minus_b + bot * b;
            let cab = plane.transform_point(&restored);
            let range = cab.x.hypot(cab.y);
            if !range.is_finite() || range <= 0.01 {
                return None;
            }
            let pos_cab = cab * (target_r / range);
            let pos_local = pos_cab.transform_point(&cab_to_glass);
            if !pos_local.x.is_finite()
                || !pos_local.y.is_finite()
                || !pos_local.z.is_finite()
                || !pos_cab.x.is_finite()
                || !pos_cab.y.is_finite()
                || !pos_cab.z.is_finite()
            {
                return None;
            }
            samples.push(CurvedCylinderGlassSample {
                pos_local,
                pos_cab,
                normal,
                uv0: [u_min + (u_max - u_min) * a, v_min + (v_max - v_min) * b],
            });
        }
    }

    let stride = (CYLINDER_GLASS_COLS + 1) as u32;
    let mut indices = Vec::with_capacity(CYLINDER_GLASS_COLS * CYLINDER_GLASS_ROWS * 6);
    for row in 0..(CYLINDER_GLASS_ROWS as u32) {
        for col in 0..(CYLINDER_GLASS_COLS as u32) {
            let c00 = row * stride + col;
            let c10 = c00 + 1;
            let c01 = c00 + stride;
            let c11 = c01 + 1;
            // Matches retail `Glass` 1-sided fan winding `(0, 1, 2), (0, 2, 3)`.
            indices.extend_from_slice(&[c00, c01, c11, c00, c11, c10]);
        }
    }

    Some(CurvedCylinderGlass {
        restored_glass_to_cab: restored,
        samples,
        indices,
    })
}

/// Evaluates per-frame `SceneVertex3D` vertices for a cached [`CurvedCylinderGlass`] (`DEV-050`),
/// computing Stage-1 `uv1` dynamically with retail `env_kind == 3` refraction (`glass_env.txr`)
/// from `cab_view_proj = cab_view_mat * proj_mat`.
#[must_use]
pub fn eval_curved_cylinder_glass_vertices(
    glass: &CurvedCylinderGlass,
    cab_view_proj: &Mat3x4,
    diffuse_argb: u32,
) -> Vec<SceneVertex3D> {
    const TC_INV_7_F32: f32 = f32::from_bits(0x3e12_4925);
    const TC_QUARTER_F32: f32 = f32::from_bits(0x3e80_0000);
    const TC_FLAT_V_BIAS: f64 = f64::from_bits(0x3fe3_3333_3333_3333);

    let mut out = Vec::with_capacity(glass.samples.len());
    for s in &glass.samples {
        let p = s.pos_cab.transform_point(cab_view_proj);
        let u1 = (f64::from(p.x) * f64::from(TC_INV_7_F32) + 0.5) as f32;
        let v1 = (TC_FLAT_V_BIAS - f64::from(p.z) * f64::from(TC_QUARTER_F32)) as f32;
        out.push(SceneVertex3D {
            pos: [s.pos_local.x, s.pos_local.y, s.pos_local.z],
            normal: [s.normal.x, s.normal.y, s.normal.z],
            color: diffuse_argb,
            specular: 0,
            uv0: s.uv0,
            uv1: [u1, v1],
        });
    }
    out
}

/// Draw submission counters returned by [`SceneSubmitter::submit_compiled_frame`] and
/// [`SceneSubmitter::submit_compiled_frames_masked`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SceneSubmitStats {
    /// Post-consolidation GPU 3D draw calls submitted.
    pub batches_submitted: usize,
    pub triangles_submitted: usize,
    pub points_submitted: usize,
    pub sprites_submitted: usize,
    /// Number of static GPU draw calls emitted with `>= 2` hardware instances.
    pub instanced_batches: usize,
    /// Total static instances drawn across those instanced draw calls.
    pub total_instances: usize,
    /// Extra dynamic batches eliminated by world-space `TriangleList` consolidation.
    pub dynamic_batches_merged: usize,
}

impl SceneSubmitStats {
    /// Total raw pre-consolidation batches represented by this submission:
    /// `batches_submitted + (total_instances - instanced_batches) + dynamic_batches_merged`.
    #[inline]
    #[must_use]
    pub const fn accounted_raw_batches(&self) -> usize {
        self.batches_submitted
            + self.total_instances.saturating_sub(self.instanced_batches)
            + self.dynamic_batches_merged
    }

    /// Accumulates another [`SceneSubmitStats`] into `self`.
    #[inline]
    pub fn add_assign(&mut self, other: Self) {
        self.batches_submitted += other.batches_submitted;
        self.triangles_submitted += other.triangles_submitted;
        self.points_submitted += other.points_submitted;
        self.sprites_submitted += other.sprites_submitted;
        self.instanced_batches += other.instanced_batches;
        self.total_instances += other.total_instances;
        self.dynamic_batches_merged += other.dynamic_batches_merged;
    }
}

/// Partition mask for [`SceneSubmitter::submit_compiled_frame_masked`], enabling single-compile
/// scene reuse across Desktop Prepass (`PrepassOpaque`), Pass 5 (`MainOpaque`, plus `BlendedZWriters`
/// at `1×` MSAA), and Pass 7 `PostSsr1x` (`msaa > 1` `BlendedZWriters` + `SoftTransparent`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitPassMask {
    /// Submit all 3 passes + 2D billboard sprites (unchanged single-pass TBDR / mirror / probe path).
    All,
    /// Strictly non-blended Z-writing pass-0 opaque & A2C/color-key cutouts (`!blend_enable && z_write_enable`).
    PrepassOpaque,
    /// Non-blended pass-0 opaque & A2C/color-key cutouts matching `PrepassOpaque` (plus any non-Z-writing opaque pass-0 batches).
    MainOpaque,
    /// Z-enabled blended/translucent emissive lamp & marker glares (`common_SizeLight`,
    /// `mat_lg_head`/`stop`/`rvrs`, `effect_CopGlow*`, streetlamp `$$StaticGlow`/`$$DynamicGlow`)
    /// drawn in Pass 5 right after `MainOpaque` and BEFORE Pass 6 SSR so wet puddles reflect them.
    PreSsrEmissive,
    /// Blended Z-writing batches (`1×` `OpaqueCutout`, `SolidHighAlpha`, back-to-front sorted `$$People`).
    BlendedZWriters,
    /// Non-Z-writing pass-1 soft transparents (water, glass, decals, `mat_store_sh`, LOD crossfades),
    /// pass-2 `!z_enable` overlays, and `frame.sprites_2d`.
    SoftTransparent,
}

#[derive(Default)]
struct Pass0Scratch {
    static_map: BTreeMap<(StaticMeshKey, Draw3DGroupKey), usize>,
    static_groups: Vec<StaticDrawGroup>,
    dyn_map: BTreeMap<Draw3DGroupKey, usize>,
    dyn_groups: Vec<DynamicDrawGroup>,
    zwrite_order: Vec<Pass0ZWriteSlot>,
    nozw_batches: Vec<(usize, usize, Draw3DState)>,
    inst_vec_pool: Vec<Vec<InstanceTransform>>,
    batch_vec_pool: Vec<Vec<(usize, usize)>>,
}

impl Pass0Scratch {
    fn recycle(&mut self) {
        self.static_map.clear();
        for mut g in self.static_groups.drain(..) {
            g.instances.clear();
            if self.inst_vec_pool.len() < 512 {
                self.inst_vec_pool.push(g.instances);
            }
        }
        self.dyn_map.clear();
        for mut g in self.dyn_groups.drain(..) {
            g.batches.clear();
            if self.batch_vec_pool.len() < 256 {
                self.batch_vec_pool.push(g.batches);
            }
        }
        self.zwrite_order.clear();
        self.nozw_batches.clear();
    }
}

#[derive(Default)]
struct ShadowScratch {
    static_map: BTreeMap<(StaticMeshKey, ShadowGroupKey), usize>,
    static_groups: Vec<ShadowStaticGroup>,
    dyn_map: BTreeMap<ShadowGroupKey, usize>,
    dyn_groups: Vec<ShadowDynamicGroup>,
    mat_vec_pool: Vec<Vec<[f32; 16]>>,
    batch_vec_pool: Vec<Vec<(usize, usize)>>,
}

impl ShadowScratch {
    fn recycle(&mut self) {
        self.static_map.clear();
        for mut g in self.static_groups.drain(..) {
            g.world_matrices.clear();
            if self.mat_vec_pool.len() < 512 {
                self.mat_vec_pool.push(g.world_matrices);
            }
        }
        self.dyn_map.clear();
        for mut g in self.dyn_groups.drain(..) {
            g.batches.clear();
            if self.batch_vec_pool.len() < 256 {
                self.batch_vec_pool.push(g.batches);
            }
        }
    }
}

/// Pure-Rust `openkor-scene` -> `openkor-render` submitter owning reusable vertex and grouping
/// scratch buffers to avoid per-batch and per-pass heap allocations in steady-state rendering.
#[derive(Default)]
pub struct SceneSubmitter {
    scratch_verts: Vec<Vertex3D>,
    scratch_scene_verts: Vec<SceneVertex3D>,
    scratch_indices: Vec<u32>,
    scratch_quads: Vec<Vertex2D>,
    scratch_people_order: Vec<(usize, usize, f32)>,
    pass0_scratch: Pass0Scratch,
    shadow_scratch: ShadowScratch,
    #[cfg(test)]
    pub(crate) force_dynamic_static_meshes: bool,
}

impl SceneSubmitter {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Submits all compiled 3D batches and 2D billboard sprites in `frame` into `engine`.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_compiled_frame(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        vis: &VisibilityFrame,
        frame: &CompiledSceneFrame,
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
    ) -> Result<SceneSubmitStats, RenderError> {
        self.submit_compiled_frame_masked(
            engine,
            assets,
            graph,
            vis,
            frame,
            params,
            vfs,
            SubmitPassMask::All,
        )
    }

    /// Submits a filtered partition (`mask`) of a pre-compiled `frame` so Desktop Prepass, Pass 5
    /// Opaque, and Pass 7 `PostSsr1x` share one CPU scene compilation without 3× traversal.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_compiled_frame_masked(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        vis: &VisibilityFrame,
        frame: &CompiledSceneFrame,
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
        mask: SubmitPassMask,
    ) -> Result<SceneSubmitStats, RenderError> {
        self.submit_compiled_frames_masked(
            engine,
            assets,
            graph,
            &[(vis, frame)],
            params,
            vfs,
            mask,
        )
    }

    /// Submits a filtered partition (`mask`) across multiple pre-compiled `(vis, frame)` pairs
    /// (e.g., visible rooms, falling trees, or world vehicles), deterministically consolidating
    /// repeated `Static` meshes into hardware-instanced draw calls and matching `Dynamic`
    /// `TriangleList` batches into merged world-space draws.
    ///
    /// Reorder-independent grouping is strictly limited to Pass 0 Z-writers
    /// (`pass == 0 && state.z_write_enable`); `!z_write_enable` Pass 0 decals, all Pass 1
    /// transparents (including back-to-front sorted `$$People`), and all Pass 2 overlays strictly
    /// preserve draw order and coalesce only consecutive identical runs.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_compiled_frames_masked(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        frames: &[(&VisibilityFrame, &CompiledSceneFrame)],
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
        mask: SubmitPassMask,
    ) -> Result<SceneSubmitStats, RenderError> {
        let mut stats = SceneSubmitStats::default();
        if frames.is_empty() {
            return Ok(stats);
        }
        let default_root = PortalViewState::from_camera(&VisibilityCamera::default());
        let msaa_samples = engine.msaa_samples();
        let desktop_prepass = engine.desktop_prepass_active();

        let classify_pass0_blended = |assets: &SceneAssetBank, batch: &SceneDrawBatch| -> bool {
            if !batch.material.alpha_blend_enable {
                return false;
            }
            if is_opaque_stage1_reflection_batch(assets, batch) {
                return false;
            }
            let sem = assets.semantic_material(batch.cluster, batch.material.resolved_material_idx);
            let eff_a2c = msaa_samples > 1
                && is_opaque_cutout_batch(assets, graph, batch)
                && sem.wants_alpha_to_coverage();
            !eff_a2c
        };
        let is_solid_high_alpha_zwriter =
            |assets: &SceneAssetBank, batch: &SceneDrawBatch| -> bool {
                batch.material.z_write_enable
                    && batch.material.diffuse[3] >= 0.99
                    && match batch.material.stages[0].source {
                        StageTextureSource::ClusterTexture { tex_idx, .. } => {
                            assets.tex_alpha_kind(batch.cluster, tex_idx)
                                == TextureAlphaKind::SolidHighAlpha
                        }
                        _ => false,
                    }
            };
        let is_pre_ssr_emissive = |assets: &SceneAssetBank, batch: &SceneDrawBatch| -> bool {
            let sem = assets.semantic_material(batch.cluster, batch.material.resolved_material_idx);
            (sem.flags & crate::SurfaceFlags::EMISSIVE) != 0
                && !is_people_billboard_batch(graph, batch)
        };

        // Submit in 3 deterministic passes:
        //  0. Z-buffered opaque & solid alpha-cutout (`Argb4444AlphaKind::OpaqueCutout`, e.g.
        //     `For22_01/02` forest walls, `fon*.txr` distant tree/mountain lines, fences, wires) —
        //     world roads (including `mat_road*` with opaque `Rgb565` stage 0 and `Argb4444` stage-1
        //     reflection blend), terrain, walls, hoods, and cutout silhouettes. Preserves
        //     `z_write_enable` (with retail `alpha > 15/255` alpha-test on `OpaqueCutout`) so closer
        //     roads/forest walls write depth before distant rooms, water, and Pass-5 vehicles render.
        //  1. Z-buffered translucent (forcing `z_write_enable = false` except solid high-alpha
        //     facades like `mat_store_h2` and back-to-front sorted `$$People`) — building shadows
        //     (`mat_store_sh`), wall decals, water (`mat_water`/`mat_river_*`), glass, and LOD
        //     cross-fades so they blend over Pass-0 geometry without writing Z first.
        //  2. Non-Z-buffered painter's-order (`!z_enable`) — sky dome (`gr_main`), 3D cab interior
        //     (`ZilCab`), and `noz_*` overlays in exact batch order so opaque & alpha layers
        //     (e.g. `RD_body` vs `CabZil_15` vs `CabZil_Rule`) never scramble across each other.
        for pass in 0u8..3u8 {
            let run_pass = match mask {
                SubmitPassMask::All => true,
                SubmitPassMask::PrepassOpaque | SubmitPassMask::MainOpaque => pass == 0,
                SubmitPassMask::PreSsrEmissive | SubmitPassMask::BlendedZWriters => {
                    pass == 0 || pass == 1
                }
                SubmitPassMask::SoftTransparent => true,
            };
            if !run_pass {
                continue;
            }
            self.scratch_people_order.clear();

            if pass == 0 {
                let mut scratch = std::mem::take(&mut self.pass0_scratch);
                scratch.recycle();

                for (frame_idx, &(vis, frame)) in frames.iter().enumerate() {
                    let root_view = vis.views.first().unwrap_or(&default_root);
                    for (batch_idx, batch) in frame.batches.iter().enumerate() {
                        if batch.is_empty()
                            || !batch.material.z_enable
                            || is_translucent_pass_batch(assets, graph, batch)
                        {
                            continue;
                        }
                        if mask != SubmitPassMask::All {
                            let include = match mask {
                                SubmitPassMask::PrepassOpaque => {
                                    batch.material.z_write_enable
                                        && !classify_pass0_blended(assets, batch)
                                }
                                SubmitPassMask::MainOpaque => {
                                    !classify_pass0_blended(assets, batch)
                                }
                                SubmitPassMask::PreSsrEmissive => {
                                    classify_pass0_blended(assets, batch)
                                        && is_pre_ssr_emissive(assets, batch)
                                }
                                SubmitPassMask::BlendedZWriters => {
                                    batch.material.z_write_enable
                                        && classify_pass0_blended(assets, batch)
                                        && !is_pre_ssr_emissive(assets, batch)
                                }
                                SubmitPassMask::SoftTransparent => {
                                    !batch.material.z_write_enable
                                        && classify_pass0_blended(assets, batch)
                                        && !is_pre_ssr_emissive(assets, batch)
                                }
                                SubmitPassMask::All => true,
                            };
                            if !include {
                                continue;
                            }
                        }

                        let state = self.prepare_pass_draw_state(
                            engine, assets, graph, vis, root_view, batch, 0, false, params, vfs,
                        );
                        if !state.z_write_enable {
                            scratch.nozw_batches.push((frame_idx, batch_idx, state));
                            continue;
                        }

                        let is_sky = (state.semantic_material.flags & SurfaceFlags::IS_SKY) != 0;
                        let include_lights = engine.uses_per_draw_lights(is_sky);
                        let state_key = Draw3DGroupKey::from_state(&state, include_lights);

                        match &batch.geometry {
                            SceneBatchGeometry::Static(mesh_key) => {
                                let inst = InstanceTransform {
                                    world_matrix: state.world_matrix,
                                    tint_rgba: state.unlit_tint_rgba,
                                };
                                let map_key = (*mesh_key, state_key);
                                if let Some(&idx) = scratch.static_map.get(&map_key) {
                                    scratch.static_groups[idx].instances.push(inst);
                                } else {
                                    let idx = scratch.static_groups.len();
                                    scratch.static_map.insert(map_key, idx);
                                    let mut instances = scratch
                                        .inst_vec_pool
                                        .pop()
                                        .unwrap_or_else(|| Vec::with_capacity(1));
                                    instances.push(inst);
                                    scratch.static_groups.push(StaticDrawGroup {
                                        mesh_key: *mesh_key,
                                        state,
                                        instances,
                                    });
                                    scratch.zwrite_order.push(Pass0ZWriteSlot::Static(idx));
                                }
                            }
                            SceneBatchGeometry::Dynamic { .. } => {
                                if is_dynamic_merge_eligible(batch, &state, 0, desktop_prepass) {
                                    if let Some(&idx) = scratch.dyn_map.get(&state_key) {
                                        scratch.dyn_groups[idx]
                                            .batches
                                            .push((frame_idx, batch_idx));
                                    } else {
                                        let idx = scratch.dyn_groups.len();
                                        scratch.dyn_map.insert(state_key, idx);
                                        let mut batches = scratch
                                            .batch_vec_pool
                                            .pop()
                                            .unwrap_or_else(|| Vec::with_capacity(1));
                                        batches.push((frame_idx, batch_idx));
                                        scratch
                                            .dyn_groups
                                            .push(DynamicDrawGroup { state, batches });
                                        scratch.zwrite_order.push(Pass0ZWriteSlot::DynMerged(idx));
                                    }
                                } else {
                                    scratch.zwrite_order.push(Pass0ZWriteSlot::Single {
                                        frame_idx,
                                        batch_idx,
                                        state: Box::new(state),
                                    });
                                }
                            }
                        }
                    }
                }

                // 1. Emit all Pass 0 Z-writing groups in deterministic first-seen order,
                //    then 2. `!z_write_enable` Pass 0 batches strictly AFTER Z-writers.
                let pass0_res = (|| -> Result<(), RenderError> {
                    for slot in scratch.zwrite_order.drain(..) {
                        match slot {
                            Pass0ZWriteSlot::Static(idx) => {
                                let group = &scratch.static_groups[idx];
                                self.emit_static_group(
                                    engine,
                                    assets,
                                    graph,
                                    group.mesh_key,
                                    &group.state,
                                    &group.instances,
                                    &mut stats,
                                )?;
                            }
                            Pass0ZWriteSlot::DynMerged(idx) => {
                                let group = &scratch.dyn_groups[idx];
                                self.emit_dynamic_group(
                                    engine,
                                    frames,
                                    &group.state,
                                    &group.batches,
                                    &mut stats,
                                )?;
                            }
                            Pass0ZWriteSlot::Single {
                                frame_idx,
                                batch_idx,
                                state,
                            } => {
                                self.emit_single_dynamic_batch(
                                    engine,
                                    &frames[frame_idx].1.batches[batch_idx],
                                    &state,
                                    &mut stats,
                                )?;
                            }
                        }
                    }

                    let mut run = ConsecutiveRun::Empty;
                    for (frame_idx, batch_idx, state) in scratch.nozw_batches.drain(..) {
                        let batch = &frames[frame_idx].1.batches[batch_idx];
                        self.push_order_preserving_batch(
                            engine,
                            assets,
                            graph,
                            frames,
                            frame_idx,
                            batch_idx,
                            batch,
                            state,
                            0,
                            desktop_prepass,
                            &mut run,
                            &mut stats,
                        )?;
                    }
                    self.flush_consecutive_run(engine, assets, graph, frames, &mut run, &mut stats)
                })();
                scratch.recycle();
                self.pass0_scratch = scratch;
                pass0_res?;
                continue;
            }

            // Pass 1 (Z-buffered translucent) and Pass 2 (!z_enable overlays): strictly preserve
            // submission order, coalescing only consecutive identical runs.
            let mut run = ConsecutiveRun::Empty;
            for (frame_idx, &(vis, frame)) in frames.iter().enumerate() {
                let root_view = vis.views.first().unwrap_or(&default_root);
                for (batch_idx, batch) in frame.batches.iter().enumerate() {
                    if batch.is_empty() {
                        continue;
                    }
                    let matches_pass = match pass {
                        1 => {
                            batch.material.z_enable
                                && is_translucent_pass_batch(assets, graph, batch)
                        }
                        _ => !batch.material.z_enable,
                    };
                    if !matches_pass {
                        continue;
                    }
                    if mask != SubmitPassMask::All {
                        let include = match (mask, pass) {
                            (SubmitPassMask::PreSsrEmissive, 1) => {
                                is_pre_ssr_emissive(assets, batch)
                                    && !is_solid_high_alpha_zwriter(assets, batch)
                            }
                            (SubmitPassMask::BlendedZWriters, 1) => {
                                let is_people = is_people_billboard_batch(graph, batch);
                                (is_people && batch.material.z_write_enable)
                                    || (!is_people && is_solid_high_alpha_zwriter(assets, batch))
                            }
                            (SubmitPassMask::SoftTransparent, 1) => {
                                let is_people = is_people_billboard_batch(graph, batch);
                                if is_people {
                                    !batch.material.z_write_enable
                                } else {
                                    !is_solid_high_alpha_zwriter(assets, batch)
                                        && !is_pre_ssr_emissive(assets, batch)
                                }
                            }
                            (SubmitPassMask::SoftTransparent, 2) => true,
                            _ => false,
                        };
                        if !include {
                            continue;
                        }
                    }
                    // Defer `$$People` cutout billboards in Pass 1 so we can sort them globally
                    // back-to-front across all frames and preserve retail Z-write + alpha-test
                    // (`ALPHAREF = 15, GREATER`, `renderer.cpp:2421-2423`, `Eff_DrawDecals`
                    // `effects.cpp:3718`).
                    if pass == 1 && is_people_billboard_batch(graph, batch) {
                        let view = vis.views.get(batch.view_idx).unwrap_or(root_view);
                        self.scratch_people_order.push((
                            frame_idx,
                            batch_idx,
                            batch_view_depth(batch, view),
                        ));
                        continue;
                    }
                    let state = self.prepare_pass_draw_state(
                        engine, assets, graph, vis, root_view, batch, pass, false, params, vfs,
                    );
                    self.push_order_preserving_batch(
                        engine,
                        assets,
                        graph,
                        frames,
                        frame_idx,
                        batch_idx,
                        batch,
                        state,
                        pass,
                        desktop_prepass,
                        &mut run,
                        &mut stats,
                    )?;
                }
            }
            self.flush_consecutive_run(engine, assets, graph, frames, &mut run, &mut stats)?;

            if pass == 1 && !self.scratch_people_order.is_empty() {
                self.scratch_people_order.sort_by(|a, b| {
                    b.2.total_cmp(&a.2)
                        .then_with(|| a.0.cmp(&b.0))
                        .then_with(|| a.1.cmp(&b.1))
                });
                let people_order = std::mem::take(&mut self.scratch_people_order);
                let res = (|| -> Result<(), RenderError> {
                    let mut people_run = ConsecutiveRun::Empty;
                    for &(frame_idx, batch_idx, _) in &people_order {
                        let (vis, frame) = frames[frame_idx];
                        let root_view = vis.views.first().unwrap_or(&default_root);
                        let batch = &frame.batches[batch_idx];
                        let state = self.prepare_pass_draw_state(
                            engine, assets, graph, vis, root_view, batch, 1, true, params, vfs,
                        );
                        self.push_order_preserving_batch(
                            engine,
                            assets,
                            graph,
                            frames,
                            frame_idx,
                            batch_idx,
                            batch,
                            state,
                            1,
                            desktop_prepass,
                            &mut people_run,
                            &mut stats,
                        )?;
                    }
                    self.flush_consecutive_run(
                        engine,
                        assets,
                        graph,
                        frames,
                        &mut people_run,
                        &mut stats,
                    )
                })();
                self.scratch_people_order = people_order;
                res?;
            }
        }

        // Submit 2D billboard sprites unscaled (`w x h` at `(px, py)` with `color_key = true`,
        // matching `Gfx_DrawImage` hardware surface blits). Express coordinates relative to
        // `out_box` so sprites inside narrowed portal viewports align 1:1 with 3D geometry.
        if matches!(mask, SubmitPassMask::All | SubmitPassMask::SoftTransparent) {
            for &(vis, frame) in frames {
                let root_view = vis.views.first().unwrap_or(&default_root);
                for spr in &frame.sprites_2d {
                    let Ok(mask_tex) =
                        assets.get_or_upload_mask(engine, spr.cluster, spr.mask_or_bitmap_idx, vfs)
                    else {
                        continue;
                    };
                    let view = vis.views.get(spr.view_idx).unwrap_or(root_view);
                    let dev_vp = select_batch_device_viewport(view, root_view, params.win_rect);
                    let out_box = rect_to_scissor(dev_vp.rect);
                    if out_box.width == 0 || out_box.height == 0 {
                        continue;
                    }
                    let x0 = (spr.px + params.win_rect[0] - out_box.x as i32) as f32;
                    let y0 = (spr.py + params.win_rect[1] - out_box.y as i32) as f32;
                    let x1 = x0 + mask_tex.width as f32;
                    let y1 = y0 + mask_tex.height as f32;
                    self.scratch_quads.clear();
                    push_2d_quad(
                        &mut self.scratch_quads,
                        x0,
                        y0,
                        x1,
                        y1,
                        [0.0, 0.0, 1.0, 1.0],
                        [1.0, 1.0, 1.0, 1.0],
                    );
                    engine.draw_2d_quads(
                        &Draw2DBatchDesc {
                            source: Quad2DSource::Texture(mask_tex.texture),
                            filter: FilterMode::Nearest,
                            color_key: true,
                            sharp_2d: false,
                            output_box: out_box,
                            logical_width: out_box.width,
                            logical_height: out_box.height,
                        },
                        &self.scratch_quads,
                    );
                    stats.sprites_submitted += 1;
                }
            }
        }

        Ok(stats)
    }

    /// Submits all shadow-casting 3D triangle batches in `frame` into the active CSM or spotlight
    /// shadow pass (single-frame wrapper over [`Self::submit_compiled_shadow_frames`]).
    pub fn submit_compiled_shadow_frame(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        frame: &CompiledSceneFrame,
        vfs: Option<&dyn Vfs>,
    ) -> Result<usize, RenderError> {
        self.submit_compiled_shadow_frames(engine, assets, graph, &[frame], vfs)
    }

    /// Submits all shadow-casting 3D triangle batches across `frames` into the active CSM or
    /// spotlight shadow pass, deterministically instancing repeated static meshes via
    /// [`RenderEngine::draw_shadow_3d_static_instanced`] and merging matching dynamic
    /// `TriangleList` casters (such as `$$TreeGenerator1` trees) in world space.
    pub fn submit_compiled_shadow_frames(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        frames: &[&CompiledSceneFrame],
        vfs: Option<&dyn Vfs>,
    ) -> Result<usize, RenderError> {
        if frames.is_empty() {
            return Ok(0);
        }

        let mut scratch = std::mem::take(&mut self.shadow_scratch);
        scratch.recycle();

        for (frame_idx, frame) in frames.iter().enumerate() {
            for (batch_idx, batch) in frame.batches.iter().enumerate() {
                if batch.is_empty()
                    || batch.primitive != ScenePrimitive::TriangleList
                    || !batch.material.z_enable
                {
                    continue;
                }
                let sem =
                    assets.semantic_material(batch.cluster, batch.material.resolved_material_idx);
                if (sem.flags & SurfaceFlags::CASTS_SHADOW) == 0
                    || (sem.flags & (SurfaceFlags::IS_SKY | SurfaceFlags::IS_DECAL)) != 0
                {
                    continue;
                }

                let is_people = is_people_billboard_batch(graph, batch);
                let is_foliage = sem.class == SurfaceClass::Foliage;
                let has_color_key = matches!(
                    batch.material.stages[0].source,
                    StageTextureSource::ClusterTexture {
                        color_key: Some(_),
                        ..
                    }
                );
                let stage0_alpha_kind = match batch.material.stages[0].source {
                    StageTextureSource::ClusterTexture { tex_idx, .. } => {
                        Some(assets.tex_alpha_kind(batch.cluster, tex_idx))
                    }
                    _ => None,
                };

                let needs_cutout = if is_translucent_pass_batch(assets, graph, batch) {
                    if is_people || is_foliage {
                        true
                    } else if batch.material.z_write_enable
                        && batch.material.diffuse[3] >= 0.99
                        && stage0_alpha_kind == Some(TextureAlphaKind::SolidHighAlpha)
                    {
                        false
                    } else {
                        continue;
                    }
                } else {
                    has_color_key || is_opaque_cutout_batch(assets, graph, batch)
                };

                let cutout_texture = if needs_cutout {
                    let tid = resolve_stage_texture(
                        engine,
                        assets,
                        graph,
                        batch.cluster,
                        batch.material.stages[0].source,
                        vfs,
                    );
                    (tid != TextureId::INVALID).then_some(tid)
                } else {
                    None
                };

                let cull_mode = map_cull(batch.cull_mode);
                let address_u = map_address(batch.material.stages[0].address_mode_u);
                let address_v = map_address(batch.material.stages[0].address_mode_v);
                let world_matrix = mat3x4_to_col_major_4x4(&batch.world_mat);
                let s_key = ShadowGroupKey {
                    cull_mode,
                    cutout_texture,
                    address_u,
                    address_v,
                };
                let desc = ShadowDrawDesc {
                    world_matrix,
                    cull_mode,
                    cutout_texture,
                    address_u,
                    address_v,
                    ..ShadowDrawDesc::default()
                };

                match &batch.geometry {
                    SceneBatchGeometry::Static(mesh_key) => {
                        let map_key = (*mesh_key, s_key);
                        if let Some(&idx) = scratch.static_map.get(&map_key) {
                            scratch.static_groups[idx].world_matrices.push(world_matrix);
                        } else {
                            let idx = scratch.static_groups.len();
                            scratch.static_map.insert(map_key, idx);
                            let mut world_matrices = scratch
                                .mat_vec_pool
                                .pop()
                                .unwrap_or_else(|| Vec::with_capacity(1));
                            world_matrices.push(world_matrix);
                            scratch.static_groups.push(ShadowStaticGroup {
                                mesh_key: *mesh_key,
                                desc,
                                world_matrices,
                            });
                        }
                    }
                    SceneBatchGeometry::Dynamic { .. } => {
                        if let Some(&idx) = scratch.dyn_map.get(&s_key) {
                            scratch.dyn_groups[idx].batches.push((frame_idx, batch_idx));
                        } else {
                            let idx = scratch.dyn_groups.len();
                            scratch.dyn_map.insert(s_key, idx);
                            let mut batches = scratch
                                .batch_vec_pool
                                .pop()
                                .unwrap_or_else(|| Vec::with_capacity(1));
                            batches.push((frame_idx, batch_idx));
                            scratch
                                .dyn_groups
                                .push(ShadowDynamicGroup { desc, batches });
                        }
                    }
                }
            }
        }

        let shadow_res = (|| -> Result<usize, RenderError> {
            let mut batches_submitted = 0usize;

            #[cfg(test)]
            let skip_static = self.force_dynamic_static_meshes;
            #[cfg(not(test))]
            let skip_static = false;

            for group in &scratch.static_groups {
                if !skip_static
                    && let Some((buf, first_index, index_count)) =
                        assets.lookup_or_bake_static_mesh(engine, graph, group.mesh_key)
                {
                    engine.draw_shadow_3d_static_instanced(
                        &group.desc,
                        buf,
                        first_index,
                        index_count,
                        &group.world_matrices,
                    )?;
                    batches_submitted += 1;
                } else {
                    let palette = assets.palette_for_cluster(group.mesh_key.cluster);
                    if !compile_static_mesh_into(
                        graph,
                        group.mesh_key,
                        &palette,
                        &mut self.scratch_scene_verts,
                        &mut self.scratch_indices,
                    ) {
                        continue;
                    }
                    self.scratch_verts.clear();
                    self.scratch_verts.reserve(self.scratch_scene_verts.len());
                    for v in &self.scratch_scene_verts {
                        self.scratch_verts.push(Vertex3D::from_d3d_argb(
                            v.pos, v.normal, v.color, v.uv0, v.uv1,
                        ));
                    }
                    let idx_opt = (!self.scratch_indices.is_empty())
                        .then_some(self.scratch_indices.as_slice());
                    for &world_matrix in &group.world_matrices {
                        let desc = ShadowDrawDesc {
                            world_matrix,
                            ..group.desc
                        };
                        engine.draw_shadow_3d(&desc, &self.scratch_verts, idx_opt);
                        batches_submitted += 1;
                    }
                }
            }

            for group in &scratch.dyn_groups {
                if group.batches.len() == 1 {
                    let (frame_idx, batch_idx) = group.batches[0];
                    let batch = &frames[frame_idx].batches[batch_idx];
                    if let SceneBatchGeometry::Dynamic { vertices, indices } = &batch.geometry {
                        self.scratch_verts.clear();
                        self.scratch_verts.reserve(vertices.len());
                        for v in vertices {
                            self.scratch_verts.push(Vertex3D::from_d3d_argb(
                                v.pos, v.normal, v.color, v.uv0, v.uv1,
                            ));
                        }
                        let idx_opt = (!indices.is_empty()).then_some(indices.as_slice());
                        engine.draw_shadow_3d(&group.desc, &self.scratch_verts, idx_opt);
                        batches_submitted += 1;
                    }
                    continue;
                }

                let merged_desc = ShadowDrawDesc {
                    world_matrix: StageState::identity_matrix(),
                    ..group.desc
                };
                self.scratch_verts.clear();
                self.scratch_indices.clear();
                for &(frame_idx, batch_idx) in &group.batches {
                    let batch = &frames[frame_idx].batches[batch_idx];
                    let SceneBatchGeometry::Dynamic { vertices, indices } = &batch.geometry else {
                        continue;
                    };
                    if !self.scratch_verts.is_empty()
                        && self.scratch_verts.len() + vertices.len() > MAX_MERGED_DYNAMIC_VERTICES
                    {
                        if !self.scratch_indices.is_empty() {
                            engine.draw_shadow_3d(
                                &merged_desc,
                                &self.scratch_verts,
                                Some(&self.scratch_indices),
                            );
                            batches_submitted += 1;
                        }
                        self.scratch_verts.clear();
                        self.scratch_indices.clear();
                    }
                    let base_vtx = self.scratch_verts.len() as u32;
                    self.scratch_verts.reserve(vertices.len());
                    for v in vertices {
                        self.scratch_verts
                            .push(transform_scene_vertex_to_world(v, &batch.world_mat));
                    }
                    append_rebased_triangle_indices(
                        &mut self.scratch_indices,
                        base_vtx,
                        vertices.len(),
                        indices,
                    );
                }
                if !self.scratch_indices.is_empty() {
                    engine.draw_shadow_3d(
                        &merged_desc,
                        &self.scratch_verts,
                        Some(&self.scratch_indices),
                    );
                    batches_submitted += 1;
                }
            }

            Ok(batches_submitted)
        })();
        scratch.recycle();
        self.shadow_scratch = scratch;
        shadow_res
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_pass_draw_state(
        &self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        vis: &VisibilityFrame,
        root_view: &PortalViewState,
        batch: &SceneDrawBatch,
        pass: u8,
        is_people_cutout: bool,
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
    ) -> Draw3DState {
        let view = vis.views.get(batch.view_idx).unwrap_or(root_view);
        // Retail `Render_SetDeviceView` (`renderer.cpp:3430, 4153-4244`) is only called
        // from `Camera_Set`; `Render_PortalView` narrows the portal frustum on CPU for
        // sphere/portal culling without GPU-scissoring normal room portals (which caused
        // vertical wall slits at narrow/short retail portals in `ae`/`ca`/`da`/`ab`/`db`).
        // Compare `view.mirror_parity != root_view.mirror_parity` so normal room portals
        // inside rear-view mirrors (where `root_view.mirror_parity == true`) also stay
        // un-scissored while in-world planar mirrors still clip to their mirror quad.
        let dev_vp = select_batch_device_viewport(view, root_view, params.win_rect);
        let (view_4x4, _) =
            build_d3d_camera_matrices(&view.cam_view_mat, &view.proj_mat, view.near_z, None);

        let mut state = self
            .build_batch_draw_state(engine, assets, graph, batch, &dev_vp, view_4x4, params, vfs);
        if pass == 0 && is_opaque_stage1_reflection_batch(assets, batch) {
            // Retail `mat_road*` + `mat_refl_road` (and opaque stage-1 reflective car bodies) carry
            // `alpha_blend_enable = true` solely from the `Argb4444` stage-1 reflection map while
            // outputting alpha == 1.0 everywhere (`Rgb565` stage 0 + alpha-preserving stage 1).
            // Disable hardware blending so they enter Pass 3 Prepass and Pass 5 SSR-active opaque
            // cleanly with zero blend overhead.
            state.alpha_blend_enable = false;
        }
        if pass == 0
            && batch.material.alpha_blend_enable
            && is_opaque_cutout_batch(assets, graph, batch)
        {
            // Exact retail global D3D7 alpha-test (`renderer.cpp:2421-2423`: `ALPHATESTENABLE=1`,
            // `ALPHAREF=15`, `GREATER`) so solid `Argb4444` forest/horizon/fence cutouts write depth
            // on opaque silhouettes while discarding transparent sky holes (or using MSAA A2C at >1x).
            state.alpha_test_enable = true;
            state.alpha_func = CompareFunc::Greater;
            state.alpha_ref = 15;
            state.alpha_to_coverage = state.semantic_material.wants_alpha_to_coverage();
        } else if pass == 1 {
            if is_people_cutout {
                // Retail `Eff_DrawDecals` (`effects.cpp:3718`) + global D3D7 alpha-test
                // (`renderer.cpp:2421-2423`: `ALPHATESTENABLE=1, ALPHAREF=15, GREATER`):
                // discard transparent background while writing opaque silhouette depth so
                // overlapping people and later Pass-5 vehicles/leaves occlude accurately.
                state.z_write_enable = batch.material.z_write_enable;
                state.alpha_test_enable = true;
                state.alpha_func = CompareFunc::Greater;
                state.alpha_ref = 15;
            } else {
                // Retail `Material_Select` (`renderer.cpp:4801-4812`) keeps `ZWRITEENABLE = 1`
                // unless explicit `nozw` (`flags & 0x40000`). Preserve depth writes for solid
                // high-alpha `Argb4444` architectural facades (e.g. `mat_store_h2` `alpha >= 12/15`)
                // so trees/vehicles in later rooms never bleed through illuminated glass buildings,
                // while keeping `z_write_enable = false` for soft shadows/cutouts (`mat_store_sh`)
                // and LOD cross-fades (`diffuse[3] < 0.99`).
                let preserve_solid_zwrite = batch.material.z_write_enable
                    && batch.material.diffuse[3] >= 0.99
                    && match batch.material.stages[0].source {
                        StageTextureSource::ClusterTexture { tex_idx, .. } => {
                            assets.tex_alpha_kind(batch.cluster, tex_idx)
                                == TextureAlphaKind::SolidHighAlpha
                        }
                        _ => false,
                    };
                if !preserve_solid_zwrite {
                    state.z_write_enable = false;
                }
            }
        }
        state
    }

    #[allow(clippy::too_many_arguments)]
    fn push_order_preserving_batch(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        frames: &[(&VisibilityFrame, &CompiledSceneFrame)],
        frame_idx: usize,
        batch_idx: usize,
        batch: &SceneDrawBatch,
        state: Draw3DState,
        pass: u8,
        desktop_prepass: bool,
        run: &mut ConsecutiveRun,
        stats: &mut SceneSubmitStats,
    ) -> Result<(), RenderError> {
        let is_sky = (state.semantic_material.flags & SurfaceFlags::IS_SKY) != 0;
        let include_lights = engine.uses_per_draw_lights(is_sky);
        let state_key = Draw3DGroupKey::from_state(&state, include_lights);

        match &batch.geometry {
            SceneBatchGeometry::Static(mesh_key) => {
                let inst = InstanceTransform {
                    world_matrix: state.world_matrix,
                    tint_rgba: state.unlit_tint_rgba,
                };
                let full_key = (*mesh_key, state_key);
                if let ConsecutiveRun::Static { key, instances, .. } = run
                    && *key == full_key
                {
                    instances.push(inst);
                    return Ok(());
                }
                self.flush_consecutive_run(engine, assets, graph, frames, run, stats)?;
                *run = ConsecutiveRun::Static {
                    key: full_key,
                    state: Box::new(state),
                    instances: vec![inst],
                };
            }
            SceneBatchGeometry::Dynamic { .. } => {
                if is_dynamic_merge_eligible(batch, &state, pass, desktop_prepass) {
                    if let ConsecutiveRun::DynMerged { key, batches, .. } = run
                        && *key == state_key
                    {
                        batches.push((frame_idx, batch_idx));
                        return Ok(());
                    }
                    self.flush_consecutive_run(engine, assets, graph, frames, run, stats)?;
                    *run = ConsecutiveRun::DynMerged {
                        key: state_key,
                        state: Box::new(state),
                        batches: vec![(frame_idx, batch_idx)],
                    };
                } else {
                    self.flush_consecutive_run(engine, assets, graph, frames, run, stats)?;
                    self.emit_single_dynamic_batch(engine, batch, &state, stats)?;
                }
            }
        }
        Ok(())
    }

    fn flush_consecutive_run(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        frames: &[(&VisibilityFrame, &CompiledSceneFrame)],
        run: &mut ConsecutiveRun,
        stats: &mut SceneSubmitStats,
    ) -> Result<(), RenderError> {
        match std::mem::replace(run, ConsecutiveRun::Empty) {
            ConsecutiveRun::Empty => Ok(()),
            ConsecutiveRun::Static {
                key,
                state,
                instances,
            } => self.emit_static_group(engine, assets, graph, key.0, &state, &instances, stats),
            ConsecutiveRun::DynMerged { state, batches, .. } => {
                self.emit_dynamic_group(engine, frames, &state, &batches, stats)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_static_group(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        key: StaticMeshKey,
        state: &Draw3DState,
        instances: &[InstanceTransform],
        stats: &mut SceneSubmitStats,
    ) -> Result<(), RenderError> {
        let inst_count = instances.len();
        if inst_count == 0 {
            return Ok(());
        }

        #[cfg(test)]
        let skip_static = self.force_dynamic_static_meshes;
        #[cfg(not(test))]
        let skip_static = false;

        if !skip_static
            && let Some((buf, first_index, index_count)) =
                assets.lookup_or_bake_static_mesh(engine, graph, key)
        {
            engine.draw_3d_static_instanced(state, buf, first_index, index_count, instances)?;
            stats.batches_submitted += 1;
            if inst_count > 1 {
                stats.instanced_batches += 1;
                stats.total_instances += inst_count;
            }
            stats.triangles_submitted += ((index_count as usize) / 3) * inst_count;
        } else {
            let palette = assets.palette_for_cluster(key.cluster);
            if !compile_static_mesh_into(
                graph,
                key,
                &palette,
                &mut self.scratch_scene_verts,
                &mut self.scratch_indices,
            ) {
                return Ok(());
            }
            self.scratch_verts.clear();
            self.scratch_verts.reserve(self.scratch_scene_verts.len());
            for v in &self.scratch_scene_verts {
                self.scratch_verts.push(Vertex3D::from_d3d_argb(
                    v.pos, v.normal, v.color, v.uv0, v.uv1,
                ));
            }
            let idx_opt =
                (!self.scratch_indices.is_empty()).then_some(self.scratch_indices.as_slice());
            engine.draw_3d_instanced(state, &self.scratch_verts, idx_opt, instances)?;
            stats.batches_submitted += 1;
            if inst_count > 1 {
                stats.instanced_batches += 1;
                stats.total_instances += inst_count;
            }
            let n = idx_opt.map_or(self.scratch_verts.len(), <[u32]>::len);
            stats.triangles_submitted += (n / 3) * inst_count;
        }
        Ok(())
    }

    fn emit_single_dynamic_batch(
        &mut self,
        engine: &mut RenderEngine,
        batch: &SceneDrawBatch,
        state: &Draw3DState,
        stats: &mut SceneSubmitStats,
    ) -> Result<(), RenderError> {
        let SceneBatchGeometry::Dynamic { vertices, indices } = &batch.geometry else {
            return Ok(());
        };
        self.scratch_verts.clear();
        self.scratch_verts.reserve(vertices.len());
        for v in vertices {
            self.scratch_verts.push(Vertex3D::from_d3d_argb(
                v.pos, v.normal, v.color, v.uv0, v.uv1,
            ));
        }

        let idx_opt = (!indices.is_empty()).then_some(indices.as_slice());
        engine.draw_3d(state, &self.scratch_verts, idx_opt)?;

        stats.batches_submitted += 1;
        match batch.primitive {
            ScenePrimitive::PointList => stats.points_submitted += self.scratch_verts.len(),
            ScenePrimitive::TriangleList => {
                let n = idx_opt.map_or(self.scratch_verts.len(), <[u32]>::len);
                stats.triangles_submitted += n / 3;
            }
        }
        Ok(())
    }

    fn emit_dynamic_group(
        &mut self,
        engine: &mut RenderEngine,
        frames: &[(&VisibilityFrame, &CompiledSceneFrame)],
        state: &Draw3DState,
        group_batches: &[(usize, usize)],
        stats: &mut SceneSubmitStats,
    ) -> Result<(), RenderError> {
        let raw_count = group_batches.len();
        if raw_count == 0 {
            return Ok(());
        }
        if raw_count == 1 {
            let (frame_idx, batch_idx) = group_batches[0];
            return self.emit_single_dynamic_batch(
                engine,
                &frames[frame_idx].1.batches[batch_idx],
                state,
                stats,
            );
        }

        let mut merged_state = state.clone();
        merged_state.world_matrix = StageState::identity_matrix();
        let mut draws_emitted = 0usize;
        self.scratch_verts.clear();
        self.scratch_indices.clear();

        for &(frame_idx, batch_idx) in group_batches {
            let batch = &frames[frame_idx].1.batches[batch_idx];
            let SceneBatchGeometry::Dynamic { vertices, indices } = &batch.geometry else {
                continue;
            };
            if !self.scratch_verts.is_empty()
                && self.scratch_verts.len() + vertices.len() > MAX_MERGED_DYNAMIC_VERTICES
            {
                if !self.scratch_indices.is_empty() {
                    engine.draw_3d(
                        &merged_state,
                        &self.scratch_verts,
                        Some(&self.scratch_indices),
                    )?;
                    draws_emitted += 1;
                    stats.triangles_submitted += self.scratch_indices.len() / 3;
                }
                self.scratch_verts.clear();
                self.scratch_indices.clear();
            }
            let base_vtx = self.scratch_verts.len() as u32;
            self.scratch_verts.reserve(vertices.len());
            for v in vertices {
                self.scratch_verts
                    .push(transform_scene_vertex_to_world(v, &batch.world_mat));
            }
            append_rebased_triangle_indices(
                &mut self.scratch_indices,
                base_vtx,
                vertices.len(),
                indices,
            );
        }

        if !self.scratch_indices.is_empty() {
            engine.draw_3d(
                &merged_state,
                &self.scratch_verts,
                Some(&self.scratch_indices),
            )?;
            draws_emitted += 1;
            stats.triangles_submitted += self.scratch_indices.len() / 3;
        }

        stats.batches_submitted += draws_emitted;
        stats.dynamic_batches_merged += raw_count.saturating_sub(draws_emitted);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_batch_draw_state(
        &self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        batch: &SceneDrawBatch,
        dev_vp: &openkor_scene::DeviceViewportProjection,
        view_4x4: [f32; 16],
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
    ) -> Draw3DState {
        let lit = batch.material.lighting_enable;
        let mut st = Draw3DState {
            primitive: match batch.primitive {
                ScenePrimitive::PointList => PrimitiveType::PointList,
                ScenePrimitive::TriangleList => PrimitiveType::TriangleList,
            },
            is_rhw: false,
            has_normal: lit,
            has_diffuse: true,
            has_specular: false,
            pixel_viewport: PixelViewport {
                x: dev_vp.rect[0],
                y: dev_vp.rect[1],
                width: dev_vp.rect[2],
                height: dev_vp.rect[3],
                min_depth: 0.0,
                max_depth: 1.0,
            },
            logical_viewport: LogicalViewport::new(
                0.0,
                0.0,
                params.logical_size.0.max(1) as f32,
                params.logical_size.1.max(1) as f32,
            ),
            world_matrix: mat3x4_to_col_major_4x4(&batch.world_mat),
            view_matrix: view_4x4,
            proj_matrix: dev_vp.proj_4x4,
            z_enable: batch.material.z_enable,
            z_write_enable: batch.material.z_write_enable,
            z_func: map_compare(batch.material.z_func),
            cull_mode: map_cull(batch.cull_mode),
            fill_mode: if params.wireframe {
                FillMode::Wireframe
            } else {
                FillMode::Solid
            },
            alpha_blend_enable: batch.material.alpha_blend_enable,
            src_blend: BlendFactor::SrcAlpha,
            dst_blend: BlendFactor::InvSrcAlpha,
            alpha_test_enable: false,
            alpha_func: CompareFunc::Always,
            alpha_ref: 0,
            color_key_enable: true,
            lighting_enable: lit,
            color_vertex: batch.material.color_vertex,
            diff_mat_src: u32::from(batch.material.color_vertex),
            amb_mat_src: u32::from(batch.material.color_vertex),
            emis_mat_src: 0,
            global_ambient: unpack_d3d_argb(batch.fog_ambient.ambient_color_argb),
            material: MaterialDesc {
                diffuse: batch.material.diffuse,
                ambient: batch.material.ambient,
                emissive: [0.0, 0.0, 0.0, 0.0],
            },
            fog_enable: !params.fog_override_disabled && batch.material.fog_enable,
            fog_mode: batch.fog_ambient.fog_mode,
            fog_start: batch.fog_ambient.fog_start,
            fog_end: batch.fog_ambient.fog_end,
            fog_density: 1.0,
            fog_color: unpack_d3d_argb(batch.fog_ambient.fog_color_argb | 0xFF00_0000),
            specular_enable: false,
            tex_factor: unpack_d3d_argb(batch.material.texture_factor),
            unlit_tint_rgba: batch.unlit_tint_rgba.unwrap_or([1.0, 1.0, 1.0, 1.0]),
            semantic_material: {
                let mut sem =
                    assets.semantic_material(batch.cluster, batch.material.resolved_material_idx);
                if params.is_sky_pass {
                    sem.flags |= SurfaceFlags::IS_SKY;
                }
                if params.disable_shadows {
                    sem.flags &= !SurfaceFlags::RECEIVES_SHADOW;
                }
                sem
            },
            ..Draw3DState::default()
        };

        if lit {
            let count = batch.lights.len().min(MAX_SHADER_LIGHTS);
            st.light_count = count;
            for (dst, src) in st.lights.iter_mut().zip(batch.lights.iter().take(count)) {
                *dst = map_scene_light(src);
            }
        }

        apply_compiled_material_to_draw_state(
            &mut st,
            engine,
            assets,
            graph,
            batch.cluster,
            &batch.material,
            params.fog_override_disabled,
            vfs,
        );

        // Deviation DEV-050: optional per-pass emissive gain override/gate for sidecar PBR maps.
        if let Some(gain) = params.emissive_gain_override
            && (st.pbr_maps.mask & crate::PBR_MAP_EMISSIVE) != 0
        {
            if !gain.is_finite() || gain <= 1e-4 {
                // `scene_3d.wgsl` maps `emissive_gain <= 0.0 -> 1.0`, so clear the emissive bit
                // cleanly whenever backlighting is off.
                st.pbr_maps.mask &= !crate::PBR_MAP_EMISSIVE;
            } else {
                st.semantic_material.emissive_gain = gain.clamp(1e-3, 8.0);
            }
        }

        st
    }

    /// Lowers [`BackdropStrip`] slices and top/bottom solid fill bands (`BACKFILES` `.txr`)
    /// into [`RenderEngine::draw_2d_quads`], honoring exact `draw_compile.rs` inclusive/exclusive bounds.
    #[allow(clippy::too_many_arguments)]
    pub fn submit_backdrop(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        cluster: ClusterId,
        back_idx: usize,
        strips: &[BackdropStrip],
        logical_size: (u32, u32),
        output_box: ScissorRect,
        vfs: Option<&dyn Vfs>,
    ) -> Result<(), RenderError> {
        if strips.is_empty() || output_box.width == 0 || output_box.height == 0 {
            return Ok(());
        }
        let back = assets.get_or_upload_backdrop(engine, cluster, back_idx, vfs)?;
        let tw = back.width.max(1) as f32;
        let th = back.height.max(1) as f32;
        let (log_w, log_h) = (logical_size.0.max(1), logical_size.1.max(1));

        // 1. Solid top & bottom bands (`Quad2DSource::Solid`).
        self.scratch_quads.clear();
        for strip in strips {
            if let Some(band) = strip.top_band {
                let [x0, y0, x1_incl, y1_incl] = band.rect;
                if x1_incl >= x0 && y1_incl >= y0 {
                    let color = resolve_backdrop_band_color(
                        band.color,
                        back.top_left_rgb,
                        back.bottom_left_rgb,
                    );
                    push_2d_quad(
                        &mut self.scratch_quads,
                        x0 as f32,
                        y0 as f32,
                        (x1_incl + 1) as f32,
                        (y1_incl + 1) as f32,
                        [0.0, 0.0, 1.0, 1.0],
                        color,
                    );
                }
            }
            if let Some(band) = strip.bottom_band {
                let [x0, y0, x1_incl, y1_excl] = band.rect;
                if x1_incl >= x0 && y1_excl > y0 {
                    let color = resolve_backdrop_band_color(
                        band.color,
                        back.top_left_rgb,
                        back.bottom_left_rgb,
                    );
                    push_2d_quad(
                        &mut self.scratch_quads,
                        x0 as f32,
                        y0 as f32,
                        (x1_incl + 1) as f32,
                        y1_excl as f32,
                        [0.0, 0.0, 1.0, 1.0],
                        color,
                    );
                }
            }
        }
        if !self.scratch_quads.is_empty() {
            engine.draw_2d_quads(
                &Draw2DBatchDesc {
                    source: Quad2DSource::Solid,
                    filter: FilterMode::Nearest,
                    color_key: false,
                    sharp_2d: false,
                    output_box,
                    logical_width: log_w,
                    logical_height: log_h,
                },
                &self.scratch_quads,
            );
        }

        // 2. Wrapped horizon texture slices (`src_rect = [sx0, sy0, sx1_incl, sy1_excl]`).
        self.scratch_quads.clear();
        for strip in strips {
            for slice in &strip.slices {
                let [sx0, sy0, sx1_incl, sy1_excl] = slice.src_rect;
                let w = sx1_incl - sx0 + 1;
                let h = sy1_excl - sy0;
                if w <= 0 || h <= 0 {
                    continue;
                }
                let x0 = slice.dst_x as f32;
                let y0 = slice.dst_y as f32;
                let u0 = (sx0 as f32) / tw;
                let v0 = (sy0 as f32) / th;
                let u1 = ((sx1_incl + 1) as f32) / tw;
                let v1 = (sy1_excl as f32) / th;
                push_2d_quad(
                    &mut self.scratch_quads,
                    x0,
                    y0,
                    x0 + w as f32,
                    y0 + h as f32,
                    [u0, v0, u1, v1],
                    [1.0, 1.0, 1.0, 1.0],
                );
            }
        }
        if !self.scratch_quads.is_empty() {
            engine.draw_2d_quads(
                &Draw2DBatchDesc {
                    source: Quad2DSource::Texture(back.texture),
                    filter: FilterMode::Linear,
                    color_key: false,
                    sharp_2d: false,
                    output_box,
                    logical_width: log_w,
                    logical_height: log_h,
                },
                &self.scratch_quads,
            );
        }

        Ok(())
    }

    /// Updates `SkyDomeSpace` translation and `SkyDomeKey` switch slot via [`compute_sky_placement`]
    /// and renders the sky-dome subtree with `far_z = 30000.0` and fog disabled.
    #[allow(clippy::too_many_arguments)]
    pub fn render_sky_pass(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &mut SceneGraph,
        sky_root: NodeId,
        sky_space: Option<NodeId>,
        sky_key: Option<NodeId>,
        camera: &VisibilityCamera,
        camera_world_pos: Vec3,
        camera_sky_idx: i32,
        room_sky_override: Option<i32>,
        opts: &DrawCompileOptions,
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
    ) -> Result<SceneSubmitStats, RenderError> {
        self.render_sky_pass_with_parallax(
            engine,
            assets,
            graph,
            sky_root,
            sky_space,
            sky_key,
            camera,
            camera_world_pos,
            camera_sky_idx,
            room_sky_override,
            0.0,
            1.0,
            opts,
            params,
            vfs,
        )
    }

    /// Same as [`Self::render_sky_pass`], honoring `TRUCK.INI` `skyzb` / `skyfun` (`0.0` / `0.997`)
    /// vertical sky-dome Z-parallax (`View_RenderRoom`, `framework.cpp:4570`).
    #[allow(clippy::too_many_arguments)]
    pub fn render_sky_pass_with_parallax(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &mut SceneGraph,
        sky_root: NodeId,
        sky_space: Option<NodeId>,
        sky_key: Option<NodeId>,
        camera: &VisibilityCamera,
        camera_world_pos: Vec3,
        camera_sky_idx: i32,
        room_sky_override: Option<i32>,
        sky_zb: f32,
        sky_fun: f32,
        opts: &DrawCompileOptions,
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
    ) -> Result<SceneSubmitStats, RenderError> {
        let placement = compute_sky_placement(
            camera_world_pos,
            camera_sky_idx,
            room_sky_override,
            f64::from(sky_zb),
            f64::from(sky_fun),
        );
        let prev_space_mat = sky_space.and_then(|id| graph.node_local_matrix(id));
        let prev_key_slot = sky_key.map(|id| (id, graph.selected_switch(id)));
        if let Some(space_id) = sky_space {
            let _ = graph.apply_matrix(
                space_id,
                Mat3x4::translation(placement.world_translation),
                MatrixApplyMode::Overwrite,
                true,
            );
        }
        if let Some(key_id) = sky_key {
            let _ = graph.select_switch(key_id, placement.active_switch_slot);
        }

        let sky_cam = VisibilityCamera {
            far_z: placement.far_z,
            ..*camera
        };
        let vis = collect_visible(graph, sky_root, &sky_cam);
        let mut compiled = compile_scene_draws_with_lights(
            graph,
            &vis,
            None,
            &[],
            &[],
            &[],
            opts,
            |c| assets.palette_for_cluster(c),
            |c, idx| assets.tex_meta(c, idx),
            |c, idx| assets.mask_dims(c, idx),
        );
        // `gr_main` lists `fon_main` (near horizon mountains) before `link_sky_main` (clouds,
        // sun/moon, base sky dome), all with `z_enable = false`; reversing submits them in
        // back-to-front painter's order (sky dome -> sun/moon -> clouds -> horizon mountains).
        compiled.batches.reverse();
        let sky_params = FrameRenderParams {
            fog_override_disabled: !placement.fog_enabled,
            is_sky_pass: true,
            ..*params
        };
        let result =
            self.submit_compiled_frame(engine, assets, graph, &vis, &compiled, &sky_params, vfs);
        // Clear depth after sky dome (`fon_main` r=25m, `sky_tex` r=125m) so the close backdrop
        // geometry never occludes world rooms, terrain, or vehicles rendered in subsequent passes.
        if result.is_ok() {
            engine.clear(ClearFlags::DEPTH, [0.0, 0.0, 0.0, 0.0], 1.0, None);
        }

        if let (Some(space_id), Some(prev_mat)) = (sky_space, prev_space_mat) {
            let _ = graph.apply_matrix(space_id, prev_mat, MatrixApplyMode::Overwrite, true);
        }
        if let Some((key_id, prev_slot)) = prev_key_slot {
            let _ = graph.restore_switch_slot(key_id, prev_slot);
        }
        result
    }

    /// Read-only variant of [`Self::render_sky_pass_with_parallax`] using [`SceneOverrides`]
    /// layered over `base_overrides` with zero `&mut SceneGraph` mutations.
    #[allow(clippy::too_many_arguments)]
    pub fn render_sky_pass_with_overrides(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        base_overrides: LayeredOverrides<'_>,
        sky_root: NodeId,
        sky_space: Option<NodeId>,
        sky_key: Option<NodeId>,
        camera: &VisibilityCamera,
        camera_world_pos: Vec3,
        camera_sky_idx: i32,
        room_sky_override: Option<i32>,
        sky_zb: f32,
        sky_fun: f32,
        opts: &DrawCompileOptions,
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
    ) -> Result<SceneSubmitStats, RenderError> {
        self.render_sky_pass_with_overrides_opts(
            engine,
            assets,
            graph,
            base_overrides,
            sky_root,
            sky_space,
            sky_key,
            camera,
            camera_world_pos,
            camera_sky_idx,
            room_sky_override,
            sky_zb,
            sky_fun,
            opts,
            params,
            vfs,
            false,
        )
    }

    /// Like [`Self::render_sky_pass_with_overrides`], with `skip_post_depth_clear`: when `true`
    /// (Desktop Prepass active), forces `z_enable = false` and `z_write_enable = false` on all
    /// compiled sky batches (`sky_tex`, `fon_main`, `gr_mount`, `sun_g0`) and skips the post-sky
    /// `ClearFlags::DEPTH` so Pass 3 Prepass depth remains intact for Pass 5 depth-equal draws.
    #[allow(clippy::too_many_arguments)]
    pub fn render_sky_pass_with_overrides_opts(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        base_overrides: LayeredOverrides<'_>,
        sky_root: NodeId,
        sky_space: Option<NodeId>,
        sky_key: Option<NodeId>,
        camera: &VisibilityCamera,
        camera_world_pos: Vec3,
        camera_sky_idx: i32,
        room_sky_override: Option<i32>,
        sky_zb: f32,
        sky_fun: f32,
        opts: &DrawCompileOptions,
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
        skip_post_depth_clear: bool,
    ) -> Result<SceneSubmitStats, RenderError> {
        let placement = compute_sky_placement(
            camera_world_pos,
            camera_sky_idx,
            room_sky_override,
            f64::from(sky_zb),
            f64::from(sky_fun),
        );
        let mut sky_ov = base_overrides.top_ref().cloned().unwrap_or_default();
        if let Some(space_id) = sky_space {
            sky_ov.set_matrix(
                graph,
                space_id,
                Mat3x4::translation(placement.world_translation),
            );
        }
        if let Some(key_id) = sky_key {
            sky_ov.set_switch(graph, key_id, placement.active_switch_slot);
        }
        let layered = LayeredOverrides::layered(base_overrides.base_ref(), &sky_ov);

        let sky_cam = VisibilityCamera {
            far_z: placement.far_z,
            ..*camera
        };
        let vis =
            collect_visible_interpolated_with_overrides(graph, layered, sky_root, &sky_cam, 1.0);
        let mut compiled = compile_scene_draws_with_overrides(
            graph,
            layered,
            &vis,
            None,
            &[],
            &[],
            &[],
            None,
            opts,
            |c| assets.palette_for_cluster(c),
            |c, idx| assets.tex_meta(c, idx),
            |c, idx| assets.mask_dims(c, idx),
        );
        compiled.batches.reverse();
        if skip_post_depth_clear {
            for batch in &mut compiled.batches {
                batch.material.z_enable = false;
                batch.material.z_write_enable = false;
            }
        }
        let sky_params = FrameRenderParams {
            fog_override_disabled: !placement.fog_enabled,
            is_sky_pass: true,
            ..*params
        };
        let result =
            self.submit_compiled_frame(engine, assets, graph, &vis, &compiled, &sky_params, vfs);
        if result.is_ok() && !skip_post_depth_clear {
            engine.clear(ClearFlags::DEPTH, [0.0, 0.0, 0.0, 0.0], 1.0, None);
        }
        result
    }

    /// Renders a rear-view mirror sub-viewport pass: clears `ClearFlags::COLOR_AND_DEPTH` strictly
    /// inside `mirror_rect`, builds the backward negative-X mirror camera (`native_aspect = None`,
    /// preserving `fog_scope`), and compiles + submits the mirrored world pass.
    #[allow(clippy::too_many_arguments)]
    pub fn render_mirror_pass(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        root: NodeId,
        forward_view_mat: &Mat3x4,
        mirror_rect: ScissorRect,
        clear_color: [f32; 4],
        fog_scope: ScopedFogAmbient,
        effects: Option<&EffectPool>,
        effect_bindings: &[EffectDrawBinding],
        glares: &[GlareEmitterDesc],
        extra_global_lights: &[SceneLightDesc],
        opts: &DrawCompileOptions,
        wireframe: bool,
        fog_override_disabled: bool,
        vfs: Option<&dyn Vfs>,
    ) -> Result<SceneSubmitStats, RenderError> {
        if mirror_rect.width == 0 || mirror_rect.height == 0 {
            return Ok(SceneSubmitStats::default());
        }
        engine.clear(
            ClearFlags::COLOR_AND_DEPTH,
            clear_color,
            1.0,
            Some(mirror_rect),
        );

        let mirror_cam = build_mirror_camera(forward_view_mat, mirror_rect, 1.0, 200.0, fog_scope);
        let vis = collect_visible(graph, root, &mirror_cam);
        let compiled = compile_scene_draws_with_lights(
            graph,
            &vis,
            effects,
            effect_bindings,
            glares,
            extra_global_lights,
            opts,
            |c| assets.palette_for_cluster(c),
            |c, idx| assets.tex_meta(c, idx),
            |c, idx| assets.mask_dims(c, idx),
        );
        let params = FrameRenderParams {
            win_rect: [
                mirror_rect.x as i32,
                mirror_rect.y as i32,
                (mirror_rect.x + mirror_rect.width) as i32,
                (mirror_rect.y + mirror_rect.height) as i32,
            ],
            logical_size: (mirror_rect.width, mirror_rect.height),
            wireframe,
            fog_override_disabled,
            is_sky_pass: false,
            disable_shadows: false,
            emissive_gain_override: None,
        };
        self.submit_compiled_frame(engine, assets, graph, &vis, &compiled, &params, vfs)
    }
}

/// Builds a synthetic upright [`PortalViewState`] facing the horizontal projection of `light_dir`
/// so upright billboard shadow casters (`$$TreeGenerator1` crowns and `$$People`) orient their
/// planes perpendicular to the horizontal light ray instead of edge-on to the sun.
#[must_use]
pub fn build_light_aligned_view_state(light_dir: Vec3) -> PortalViewState {
    let right = light_horizontal_right(light_dir);
    let fwd_raw = Vec3::new(light_dir.x, light_dir.y, 0.0);
    let fwd = if fwd_raw.length_sq() > 1e-6 {
        fwd_raw.normalized()
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let cam_view_mat = Mat3x4::from_array([
        right.x, fwd.x, 0.0, //
        right.y, fwd.y, 0.0, //
        0.0, 0.0, 1.0, //
        0.0, 0.0, 0.0,
    ]);
    PortalViewState::from_camera(&VisibilityCamera {
        view_mat: cam_view_mat,
        ..VisibilityCamera::default()
    })
}

/// Converts a slice of [`ShadowCasterPacket`]s into a [`VisibilityFrame`] keyed to `light_view`
/// so [`compile_scene_draws_with_overrides`] can compile opaque meshes, static slabs, and
/// light-aligned `$$TreeGenerator1` / `$$People` cutouts for a CSM shadow cascade.
#[must_use]
pub fn shadow_casters_to_visibility_frame(
    packets: &[ShadowCasterPacket],
    light_view: PortalViewState,
) -> VisibilityFrame {
    let mut vis = VisibilityFrame {
        packets: Vec::with_capacity(packets.len()),
        views: vec![light_view],
        fog_scopes: vec![ScopedFogAmbient {
            fog_start: 1000.0,
            fog_end: 2000.0,
            fog_palette_idx: -1,
            ambient: [1.0, 1.0, 1.0],
        }],
        ..VisibilityFrame::default()
    };
    for pkt in packets {
        vis.packets.push(openkor_scene::DrawPacket {
            node: pkt.node,
            cluster: pkt.cluster,
            kind: pkt.kind,
            world_mat: pkt.world_mat,
            clip_flags: openkor_scene::FrustumClipFlags::INSIDE,
            alpha: 255,
            mirror_parity: false,
            active_vertex_group: pkt.active_vertex_group,
            view_idx: 0,
            fog_idx: 0,
            noz_override: false,
            room_env_idx: None,
            local_light_indices: [0; openkor_scene::MAX_SCOPED_PACKET_LIGHTS],
            local_light_count: 0,
        });
    }
    vis
}

/// Read-only tight geometry bounding sphere of a room/subtree, merging only visible
/// `Mesh` / `VertexGroup` / `FlatFaceChain` nodes with non-zero radius so origin-centered
/// `(0,0,0,0)` sentinel helpers do not distort room bounds.
#[must_use]
pub fn room_geometry_bounds(graph: &SceneGraph, root: NodeId) -> Option<BoundingSphere> {
    let mut stack = vec![root];
    let mut merged: Option<BoundingSphere> = None;
    let mut visited = 0usize;
    while let Some(id) = stack.pop() {
        visited += 1;
        if visited > 16_384 {
            break;
        }
        let Some(node) = graph.node(id) else {
            continue;
        };
        if !node.alive {
            continue;
        }
        if matches!(
            node.kind,
            SceneNodeKind::Mesh { .. }
                | SceneNodeKind::VertexGroup1 { .. }
                | SceneNodeKind::VertexGroup2 { .. }
                | SceneNodeKind::FlatFaceChain { .. }
        ) && node.sphere.radius > 0.01
        {
            merged = Some(match merged {
                Some(acc) => sphere_merge(acc, node.sphere),
                None => node.sphere,
            });
        }
        for slot in &node.slots {
            for &child in slot {
                // Do not cross portals into sibling rooms when measuring one room's bounds.
                if let Some(cn) = graph.node(child)
                    && !matches!(cn.kind, SceneNodeKind::Portal(_))
                {
                    stack.push(child);
                }
            }
        }
    }
    merged
}

/// Selects the tightest enclosing/nearest room in `cluster` for world position `pos`
/// (preferring rooms whose geometry sphere contains `pos` with smallest radius).
#[must_use]
pub fn find_best_rooms_for_point(
    graph: &SceneGraph,
    cluster: ClusterId,
    pos: Vec3,
    limit: usize,
) -> Vec<(NodeId, BoundingSphere)> {
    let mut ranked: Vec<(bool, f64, f64, NodeId, BoundingSphere)> = graph
        .rooms()
        .iter()
        .copied()
        .filter(|&id| {
            graph
                .node(id)
                .is_some_and(|n| n.alive && n.cluster == cluster)
        })
        .filter_map(|id| {
            let sph = room_geometry_bounds(graph, id)?;
            let d = (sph.center - pos).length();
            let r = f64::from(sph.radius);
            let inside = d <= r;
            let primary = if inside { r } else { d - r };
            Some((inside, primary, d, id, sph))
        })
        .collect();
    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.2.total_cmp(&b.2))
    });
    ranked
        .into_iter()
        .take(limit)
        .map(|(_, _, _, id, sph)| (id, sph))
        .collect()
}

/// Applies a [`CompiledMaterialState`] (material colors, depth/blend/fog, `tex_factor`,
/// and both texture stages) onto a [`Draw3DState`], shared by `scene_submit` and `world_emitters`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_compiled_material_to_draw_state(
    st: &mut Draw3DState,
    engine: &mut RenderEngine,
    assets: &mut SceneAssetBank,
    graph: &SceneGraph,
    cluster: ClusterId,
    mat: &CompiledMaterialState,
    fog_override_disabled: bool,
    vfs: Option<&dyn Vfs>,
) {
    st.material.diffuse = mat.diffuse;
    st.material.ambient = mat.ambient;
    st.alpha_blend_enable = mat.alpha_blend_enable;
    st.fog_enable = !fog_override_disabled && mat.fog_enable;
    st.z_enable = mat.z_enable;
    st.z_write_enable = mat.z_write_enable;
    st.z_func = map_compare(mat.z_func);
    st.tex_factor = unpack_d3d_argb(mat.texture_factor);
    st.pbr_maps = if engine.pbr_sidecars_active() {
        match mat.stages[0].source {
            StageTextureSource::ClusterTexture { tex_idx, .. } => {
                assets.get_or_upload_pbr_sidecars(engine, cluster, tex_idx, vfs)
            }
            _ => PbrTextureMaps::default(),
        }
    } else {
        PbrTextureMaps::default()
    };
    for s in 0..2 {
        let src = &mat.stages[s];
        let tex_id = resolve_stage_texture(engine, assets, graph, cluster, src.source, vfs);
        // Enable trilinear + anisotropic sampling whenever `SceneAssetBank` auto-generated a full
        // GPU mip chain for an opaque non-colorkey texture (retail road `.txr` headers store
        // `mip_count == 1`, which otherwise left `mip_enabled = false` and `anisotropy = 1`).
        let auto_mip = engine
            .texture_info(tex_id)
            .is_some_and(|(_, _, mips, has_ckey)| mips > 1 && !has_ckey);
        st.stages[s] = StageState {
            texture: tex_id,
            color_op: src.color_op as u32,
            color_arg1: src.color_arg1,
            color_arg2: src.color_arg2,
            alpha_op: src.alpha_op as u32,
            alpha_arg1: src.alpha_arg1,
            alpha_arg2: src.alpha_arg2,
            tex_coord_index: s as u32,
            tex_transform_flags: 0,
            tex_matrix: StageState::identity_matrix(),
            address_u: map_address(src.address_mode_u),
            address_v: map_address(src.address_mode_v),
            mag_filter: map_filter(src.filter),
            min_filter: map_filter(src.filter),
            mip_enabled: src.mipmap_enable || auto_mip,
            planar_refl_active: src.planar_refl_active,
            planar_refl_scale: src.planar_refl_scale,
        };
    }
}

/// Converts a [`SceneLightDesc`] from `openkor-scene` into an `openkor-render` [`LightDesc`].
#[inline]
#[must_use]
pub fn map_scene_light(src: &SceneLightDesc) -> LightDesc {
    LightDesc {
        kind: match src.light_type {
            SceneLightType::Point => LightType::Point,
            SceneLightType::Spot => LightType::Spot,
            SceneLightType::Directional => LightType::Directional,
        },
        position: [src.position.x, src.position.y, src.position.z],
        direction: [src.direction.x, src.direction.y, src.direction.z],
        diffuse: src.diffuse,
        ambient: src.ambient,
        attenuation: src.attenuation,
        range: src.range,
        falloff: src.falloff,
        theta: src.theta,
        phi: src.phi,
        grazing_lift: 0.0,
        shadow_slot: -1,
        shadow_strength: 0.0,
    }
}

fn resolve_stage_texture(
    engine: &mut RenderEngine,
    assets: &mut SceneAssetBank,
    graph: &SceneGraph,
    batch_cluster: ClusterId,
    source: StageTextureSource,
    vfs: Option<&dyn Vfs>,
) -> TextureId {
    match source {
        StageTextureSource::None => TextureId::INVALID,
        StageTextureSource::ClusterTexture { tex_idx, color_key } => {
            match assets.get_or_upload_texture(engine, batch_cluster, tex_idx, color_key, vfs) {
                Ok(id) => id,
                Err(err) => {
                    log::debug!(
                        "openkor-render: missing texture ({batch_cluster:?}, slot={tex_idx}, ck={color_key:?}): {err}"
                    );
                    TextureId::INVALID
                }
            }
        }
        StageTextureSource::RoomEnvLightmap {
            cluster,
            material_idx,
        } => {
            let tex_idx = graph
                .cluster(cluster)
                .and_then(|c| c.materials.get(material_idx))
                .and_then(|m| (m.spec.tex_idx >= 0).then_some(m.spec.tex_idx as usize));
            let Some(tid) = tex_idx else {
                return TextureId::INVALID;
            };
            assets
                .get_or_upload_texture(engine, cluster, tid, None, vfs)
                .unwrap_or(TextureId::INVALID)
        }
    }
}

fn resolve_backdrop_band_color(
    color: BackdropBandColor,
    top_left_rgb: [u8; 3],
    bottom_left_rgb: [u8; 3],
) -> [f32; 4] {
    let rgb = match color {
        BackdropBandColor::Explicit(raw) => rgb565_to_rgb888(raw as u16),
        BackdropBandColor::SampleTopLeft => top_left_rgb,
        BackdropBandColor::SampleBottomLeft => bottom_left_rgb,
    };
    [
        f32::from(rgb[0]) * (1.0 / 255.0),
        f32::from(rgb[1]) * (1.0 / 255.0),
        f32::from(rgb[2]) * (1.0 / 255.0),
        1.0,
    ]
}

fn push_2d_quad(
    out: &mut Vec<Vertex2D>,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    uv: [f32; 4],
    color: [f32; 4],
) {
    let mk = |x: f32, y: f32, u: f32, v: f32| {
        Vertex2D::from_f32_color([x, y], [u, v], color, [0.0, 0.0, 1.0, 1.0])
    };
    let tl = mk(x0, y0, uv[0], uv[1]);
    let tr = mk(x1, y0, uv[2], uv[1]);
    let bl = mk(x0, y1, uv[0], uv[3]);
    let br = mk(x1, y1, uv[2], uv[3]);
    out.extend_from_slice(&[tl, tr, bl, bl, tr, br]);
}

#[inline]
fn select_batch_device_viewport(
    view: &PortalViewState,
    root_view: &PortalViewState,
    win_rect: [i32; 4],
) -> openkor_scene::DeviceViewportProjection {
    if view.mirror_parity != root_view.mirror_parity {
        view.to_device_viewport(root_view, win_rect)
    } else {
        root_view.to_device_viewport(root_view, win_rect)
    }
}

#[inline]
fn rect_to_scissor(r: [i32; 4]) -> ScissorRect {
    let x = r[0].max(0) as u32;
    let y = r[1].max(0) as u32;
    let w = r[2].max(0) as u32;
    let h = r[3].max(0) as u32;
    ScissorRect {
        x,
        y,
        width: w,
        height: h,
    }
}

#[inline]
const fn map_compare(f: SceneCompareFunc) -> CompareFunc {
    match f {
        SceneCompareFunc::LessEqual => CompareFunc::LessEqual,
        SceneCompareFunc::Always => CompareFunc::Always,
    }
}

#[inline]
const fn map_cull(c: SceneCullMode) -> CullMode {
    match c {
        SceneCullMode::None => CullMode::None,
        SceneCullMode::Cw => CullMode::Cw,
        SceneCullMode::Ccw => CullMode::Ccw,
    }
}

#[inline]
const fn map_address(a: SceneAddressMode) -> TexAddress {
    match a {
        SceneAddressMode::Wrap => TexAddress::Wrap,
        SceneAddressMode::Clamp => TexAddress::Clamp,
    }
}

/// Returns `true` for Z-writing opaque-interior `Argb4444` silhouette cutouts (such as
/// `For22_01/02` forest walls, `fon*.txr` distant horizon strips, fences, and wires) that must
/// render in Pass 0 with retail alpha-test (`> 15/255`) and depth writes so farther rooms and
/// vehicles never bleed in front of closer forest walls, while excluding `$$People` billboards
/// (sorted back-to-front in Pass 1), LOD cross-fades (`diffuse[3] < 0.99`), and `nozw` materials.
#[inline]
fn is_opaque_cutout_batch(
    assets: &SceneAssetBank,
    graph: &SceneGraph,
    batch: &SceneDrawBatch,
) -> bool {
    batch.material.z_write_enable
        && batch.material.diffuse[3] >= 0.99
        && !is_people_billboard_batch(graph, batch)
        && match batch.material.stages[0].source {
            StageTextureSource::ClusterTexture { tex_idx, .. } => {
                assets.tex_alpha_kind(batch.cluster, tex_idx) == TextureAlphaKind::OpaqueCutout
            }
            StageTextureSource::RoomEnvLightmap { .. } | StageTextureSource::None => false,
        }
}

/// Returns `true` when `batch` is a 100% opaque surface (opaque `Rgb565` stage 0, `diffuse.a >= 0.99`,
/// and stage 1 reflection preserving stage-0/diffuse alpha `1.0`) whose retail `alpha_blend_enable`
/// flag was only triggered by an attached `Argb4444` stage-1 reflection texture (e.g. `mat_road*` +
/// `mat_refl_road` in rain).
#[inline]
fn is_opaque_stage1_reflection_batch(assets: &SceneAssetBank, batch: &SceneDrawBatch) -> bool {
    if !batch.material.alpha_blend_enable || batch.material.diffuse[3] < 0.99 {
        return false;
    }
    let stage0_opaque_tex = match batch.material.stages[0].source {
        StageTextureSource::ClusterTexture { tex_idx, .. } => !assets
            .tex_meta(batch.cluster, tex_idx)
            .format
            .has_alpha_channel(),
        StageTextureSource::RoomEnvLightmap { .. } | StageTextureSource::None => false,
    };
    let st1 = &batch.material.stages[1];
    let stage1_reflection_preserves_alpha = matches!(
        st1.color_op,
        SceneStageOp::BlendTextureAlpha | SceneStageOp::BlendFactorAlpha
    ) && (st1.alpha_op == SceneStageOp::SelectArg2
        || (st1.alpha_op == SceneStageOp::SelectArg1 && st1.alpha_arg1 == 1));
    stage0_opaque_tex && stage1_reflection_preserves_alpha
}

/// Returns `true` when a Z-enabled batch is genuinely translucent and belongs in Pass 1
/// (`z_write_enable = false`), versus an opaque surface whose `alpha_blend_enable` was only
/// set by an attached `Argb4444` stage-1 reflection map (`mat_road*` + `mat_refl_road`, where
/// stage 0 is opaque `Rgb565` and stage 1 preserves stage-0/diffuse alpha `1.0`) or a solid
/// `Argb4444` silhouette cutout (`For22_01/02`, `fon*.txr`, fences, wires).
#[inline]
pub(crate) fn is_translucent_pass_batch(
    assets: &SceneAssetBank,
    graph: &SceneGraph,
    batch: &SceneDrawBatch,
) -> bool {
    if !batch.material.alpha_blend_enable {
        return false;
    }
    if batch.material.diffuse[3] < 0.99 {
        return true;
    }
    if is_opaque_cutout_batch(assets, graph, batch) {
        return false;
    }
    !is_opaque_stage1_reflection_batch(assets, batch)
}

#[inline]
fn is_people_billboard_batch(graph: &SceneGraph, batch: &SceneDrawBatch) -> bool {
    batch.node.and_then(|nid| graph.node(nid)).is_some_and(
        |n| matches!(&n.kind, SceneNodeKind::Callback { test_fn, .. } if test_fn == "$$People"),
    )
}

#[inline]
fn batch_view_depth(batch: &SceneDrawBatch, view: &PortalViewState) -> f32 {
    let Some((vertices, _)) = batch.dynamic_geometry() else {
        return 0.0;
    };
    if vertices.is_empty() {
        return 0.0;
    }
    let inv = 1.0 / (vertices.len() as f32);
    let mut cx = 0.0f32;
    let mut cy = 0.0f32;
    let mut cz = 0.0f32;
    for v in vertices {
        cx += v.pos[0];
        cy += v.pos[1];
        cz += v.pos[2];
    }
    let w = Vec3::new(cx * inv, cy * inv, cz * inv).transform_point(&batch.world_mat);
    let c = &view.cam_view_mat.m;
    w.x * c[1] + w.y * c[4] + w.z * c[7] + c[10]
}

#[inline]
const fn map_filter(f: SceneFilterMode) -> FilterMode {
    match f {
        SceneFilterMode::Nearest => FilterMode::Nearest,
        SceneFilterMode::Linear => FilterMode::Linear,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mat3x4_and_mirror_camera_preserve_column_major_and_mirror_parity() {
        let m = Mat3x4::translation(Vec3::new(10.0, 20.0, 30.0));
        let cm = mat3x4_to_col_major_4x4(&m);
        assert_eq!(cm[12..16], [10.0, 20.0, 30.0, 1.0]);

        let rect = ScissorRect {
            x: 10,
            y: 5,
            width: 160,
            height: 64,
        };
        let mc = build_mirror_camera(
            &Mat3x4::IDENTITY,
            rect,
            1.0,
            200.0,
            ScopedFogAmbient {
                fog_start: 100.0,
                fog_end: 500.0,
                fog_palette_idx: 8,
                ambient: [0.3, 0.3, 0.3],
            },
        );
        assert!(mc.proj_mat.m[0] < 0.0, "mirror must negate proj_mat.m[0]");
        let pv = PortalViewState::from_camera(&mc);
        assert!(pv.mirror_parity);
        // Point `(0, -10, 0)` behind identity camera must land at `+Y = +10` in mirror view!
        let p_back = Vec3::new(0.0, -10.0, 0.0).transform_point(&mc.view_mat);
        assert!((p_back.y - 10.0).abs() < 1e-4, "p_back={p_back:?}");
    }

    #[test]
    fn translucent_pass_classification_keeps_reflective_roads_opaque() {
        let assets = SceneAssetBank::new();
        let graph = SceneGraph::new();
        let cl = ClusterId(0);
        // Cluster 0 has no registered `.res`, so `assets.tex_meta` returns default `Rgb565` (opaque).
        let stage_disabled = openkor_scene::CompiledStageState {
            source: StageTextureSource::None,
            material_idx: None,
            coord_index: 0,
            color_op: SceneStageOp::Disable,
            color_arg1: 2,
            color_arg2: 1,
            alpha_op: SceneStageOp::Disable,
            alpha_arg1: 2,
            alpha_arg2: 1,
            address_mode_u: SceneAddressMode::Wrap,
            address_mode_v: SceneAddressMode::Wrap,
            filter: SceneFilterMode::Linear,
            mipmap_enable: false,
            planar_refl_active: false,
            planar_refl_scale: [1.0, 1.0],
            force_wave_uv: false,
        };
        let mut road = SceneDrawBatch {
            cluster: cl,
            node: Some(NodeId(0)),
            view_idx: 0,
            world_mat: Mat3x4::IDENTITY,
            primitive: ScenePrimitive::TriangleList,
            cull_mode: SceneCullMode::Ccw,
            unlit_tint_rgba: None,
            material: CompiledMaterialState {
                resolved_material_idx: 0,
                diffuse: [1.0, 1.0, 1.0, 1.0],
                ambient: [1.0, 1.0, 1.0, 1.0],
                specular: [0.0; 4],
                power: 0.0,
                lighting_enable: true,
                color_vertex: false,
                alpha_blend_enable: true,
                fog_enable: true,
                z_enable: true,
                z_write_enable: true,
                z_func: SceneCompareFunc::LessEqual,
                texture_factor: 0xFFFF_FFFF,
                stages: [stage_disabled, stage_disabled],
            },
            fog_ambient: openkor_scene::CompiledFogAmbient {
                fog_enable: false,
                fog_mode: 0,
                fog_start: 0.0,
                fog_end: 1.0,
                fog_color_argb: 0,
                ambient_color_argb: 0,
            },
            lights: Vec::new(),
            geometry: SceneBatchGeometry::Dynamic {
                vertices: Vec::new(),
                indices: Vec::new(),
            },
        };
        road.material.stages[0].source = StageTextureSource::ClusterTexture {
            tex_idx: 0,
            color_key: None,
        };
        road.material.stages[1].source = StageTextureSource::ClusterTexture {
            tex_idx: 1,
            color_key: None,
        };
        road.material.stages[1].color_op = SceneStageOp::BlendTextureAlpha;
        road.material.stages[1].alpha_op = SceneStageOp::SelectArg2;
        assert!(
            !is_translucent_pass_batch(&assets, &graph, &road),
            "opaque Rgb565 road with stage-1 reflection must stay in Pass 0 with Z-write enabled"
        );

        // Building shadow (`mat_store_sh`) / LOD fade with diffuse alpha < 1 stays in Pass 1.
        let mut shadow = road.clone();
        shadow.material.diffuse[3] = 0.5;
        assert!(
            is_translucent_pass_batch(&assets, &graph, &shadow),
            "translucent diffuse alpha < 1 must route to Pass 1 with Z-write disabled"
        );

        // Single-stage alpha-blended surface (e.g. glass/water) stays in Pass 1.
        let mut water = road;
        water.material.stages[1].color_op = SceneStageOp::Disable;
        assert!(
            is_translucent_pass_batch(&assets, &graph, &water),
            "single-stage alpha-blended water/glass must route to Pass 1"
        );
    }

    #[test]
    fn portal_viewport_selection_keeps_normal_portals_full_under_main_and_mirror_cameras() {
        let win = [0, 0, 1280, 720];
        let main_cam = VisibilityCamera {
            viewport_width: 1280,
            viewport_height: 720,
            ..VisibilityCamera::default()
        };
        let main_root = PortalViewState::from_camera(&main_cam);
        let mut narrow_normal = main_root;
        narrow_normal.narrowed_portal = true;
        narrow_normal.viewport = [100 << 20, 100 << 20, 120 << 20, 120 << 20];
        let mut narrow_planar_mirror = narrow_normal;
        narrow_planar_mirror.mirror_parity = !main_root.mirror_parity;

        assert_eq!(
            select_batch_device_viewport(&narrow_normal, &main_root, win).rect,
            [0, 0, 1280, 720]
        );
        assert_eq!(
            select_batch_device_viewport(&narrow_planar_mirror, &main_root, win).rect,
            narrow_planar_mirror
                .to_device_viewport(&main_root, win)
                .rect
        );

        // Rear-view mirror root has `mirror_parity == true`; a normal portal inside it inherits
        // `true` and must still use the full mirror rect, while an in-world planar mirror flips
        // parity to `false` and scissors to the portal rect.
        let mut rv_root = main_root;
        rv_root.mirror_parity = true;
        let mut rv_normal_portal = narrow_normal;
        rv_normal_portal.mirror_parity = true;
        let mut rv_inworld_mirror = narrow_normal;
        rv_inworld_mirror.mirror_parity = false;

        assert_eq!(
            select_batch_device_viewport(&rv_normal_portal, &rv_root, win).rect,
            [0, 0, 1280, 720]
        );
        assert_eq!(
            select_batch_device_viewport(&rv_inworld_mirror, &rv_root, win).rect,
            rv_inworld_mirror.to_device_viewport(&rv_root, win).rect
        );
    }

    #[test]
    fn people_billboards_sort_back_to_front_and_write_cutout_depth() {
        let _gpu_guard = crate::LIB_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut g = SceneGraph::new();
        let clu = g.add_empty_cluster("test_people");
        let mk_people_node = |g: &mut SceneGraph, name: &str| {
            g.insert_node(openkor_scene::SceneNode {
                id: NodeId(0),
                cluster: clu,
                alive: true,
                name: name.into(),
                raw_kind: 18,
                flags: 0,
                sphere: BoundingSphere::new(Vec3::ZERO, 2.0),
                parent: None,
                slots: Vec::new(),
                kind: SceneNodeKind::Callback {
                    test_fn: "$$People".into(),
                    event_fn: None,
                    target_ref: None,
                    target_node: None,
                    info: openkor_formats::b3d::B3dInts3 {
                        a: 0,
                        b: 0,
                        values: Vec::new(),
                    },
                },
            })
        };
        let near_node = mk_people_node(&mut g, "p_near");
        let far_node = mk_people_node(&mut g, "p_far");

        let cam = VisibilityCamera {
            viewport_width: 64,
            viewport_height: 64,
            near_z: 0.5,
            far_z: 100.0,
            ..VisibilityCamera::default()
        };
        let root_view = PortalViewState::from_camera(&cam);
        let vis = VisibilityFrame {
            views: vec![root_view],
            ..VisibilityFrame::default()
        };

        let stage_disabled = openkor_scene::CompiledStageState {
            source: StageTextureSource::None,
            material_idx: None,
            coord_index: 0,
            color_op: SceneStageOp::Disable,
            color_arg1: 0,
            color_arg2: 0,
            alpha_op: SceneStageOp::Disable,
            alpha_arg1: 0,
            alpha_arg2: 0,
            address_mode_u: SceneAddressMode::Clamp,
            address_mode_v: SceneAddressMode::Clamp,
            filter: SceneFilterMode::Linear,
            mipmap_enable: false,
            planar_refl_active: false,
            planar_refl_scale: [1.0, 1.0],
            force_wave_uv: false,
        };
        let mk_quad = |node: NodeId, y: f32, half: f32, argb: u32| SceneDrawBatch {
            cluster: clu,
            node: Some(node),
            view_idx: 0,
            world_mat: Mat3x4::IDENTITY,
            primitive: ScenePrimitive::TriangleList,
            cull_mode: SceneCullMode::None,
            unlit_tint_rgba: None,
            material: CompiledMaterialState {
                resolved_material_idx: 0,
                diffuse: [1.0, 1.0, 1.0, 1.0],
                ambient: [1.0, 1.0, 1.0, 1.0],
                specular: [0.0; 4],
                power: 0.0,
                lighting_enable: false,
                color_vertex: true,
                alpha_blend_enable: true,
                fog_enable: false,
                z_enable: true,
                z_write_enable: true,
                z_func: SceneCompareFunc::LessEqual,
                texture_factor: 0xFFFF_FFFF,
                stages: [stage_disabled, stage_disabled],
            },
            fog_ambient: openkor_scene::CompiledFogAmbient {
                fog_enable: false,
                fog_mode: 0,
                fog_start: 0.0,
                fog_end: 100.0,
                fog_color_argb: 0,
                ambient_color_argb: 0xFFFF_FFFF,
            },
            lights: Vec::new(),
            geometry: SceneBatchGeometry::Dynamic {
                vertices: vec![
                    openkor_scene::SceneVertex3D {
                        pos: [-half, y, -half],
                        normal: [0.0, -1.0, 0.0],
                        color: argb,
                        specular: 0,
                        uv0: [0.0, 1.0],
                        uv1: [0.0, 1.0],
                    },
                    openkor_scene::SceneVertex3D {
                        pos: [half, y, -half],
                        normal: [0.0, -1.0, 0.0],
                        color: argb,
                        specular: 0,
                        uv0: [1.0, 1.0],
                        uv1: [1.0, 1.0],
                    },
                    openkor_scene::SceneVertex3D {
                        pos: [half, y, half],
                        normal: [0.0, -1.0, 0.0],
                        color: argb,
                        specular: 0,
                        uv0: [1.0, 0.0],
                        uv1: [1.0, 0.0],
                    },
                    openkor_scene::SceneVertex3D {
                        pos: [-half, y, half],
                        normal: [0.0, -1.0, 0.0],
                        color: argb,
                        specular: 0,
                        uv0: [0.0, 0.0],
                        uv1: [0.0, 0.0],
                    },
                ],
                indices: vec![0, 1, 2, 0, 2, 3],
            },
        };

        // Submit nearer RED person BEFORE farther BLUE person in `frame.batches`.
        let near_red = mk_quad(near_node, 5.0, 1.5, 0xFFFF_0000);
        let far_blue = mk_quad(far_node, 10.0, 3.0, 0xFF00_00FF);
        assert!(batch_view_depth(&near_red, &root_view) < batch_view_depth(&far_blue, &root_view));
        let frame = CompiledSceneFrame {
            batches: vec![near_red, far_blue],
            sprites_2d: Vec::new(),
        };

        let mut engine = RenderEngine::new_offscreen(crate::RenderConfig {
            width: 64,
            height: 64,
            ..Default::default()
        })
        .expect("offscreen engine");
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        let mut assets = SceneAssetBank::new();
        let mut submitter = SceneSubmitter::new();
        let params = FrameRenderParams::full_target(64, 64);
        submitter
            .submit_compiled_frame(&mut engine, &mut assets, &g, &vis, &frame, &params, None)
            .unwrap();

        // Draw a Pass-5 GREEN quad at y=7.0 (behind near RED person at y=5.0) with Z-test enabled.
        let dev_vp = select_batch_device_viewport(&root_view, &root_view, params.win_rect);
        let (view_4x4, _) =
            build_d3d_camera_matrices(&root_view.cam_view_mat, &root_view.proj_mat, 0.5, None);
        let green_state = Draw3DState {
            pixel_viewport: PixelViewport {
                x: dev_vp.rect[0],
                y: dev_vp.rect[1],
                width: dev_vp.rect[2] - dev_vp.rect[0],
                height: dev_vp.rect[3] - dev_vp.rect[1],
                min_depth: 0.0,
                max_depth: 1.0,
            },
            world_matrix: mat3x4_to_col_major_4x4(&Mat3x4::IDENTITY),
            view_matrix: view_4x4,
            proj_matrix: dev_vp.proj_4x4,
            z_enable: true,
            z_write_enable: false,
            z_func: CompareFunc::LessEqual,
            cull_mode: CullMode::None,
            lighting_enable: false,
            color_vertex: true,
            diff_mat_src: 1,
            ..Default::default()
        };
        let green_verts = [
            Vertex3D::new(
                [-2.0, 7.0, -2.0],
                [0.0, 0.0, 1.0],
                [0, 255, 0, 255],
                [0.0, 0.0],
                [0.0, 0.0],
            ),
            Vertex3D::new(
                [2.0, 7.0, -2.0],
                [0.0, 0.0, 1.0],
                [0, 255, 0, 255],
                [0.0, 0.0],
                [0.0, 0.0],
            ),
            Vertex3D::new(
                [2.0, 7.0, 2.0],
                [0.0, 0.0, 1.0],
                [0, 255, 0, 255],
                [0.0, 0.0],
                [0.0, 0.0],
            ),
            Vertex3D::new(
                [-2.0, 7.0, 2.0],
                [0.0, 0.0, 1.0],
                [0, 255, 0, 255],
                [0.0, 0.0],
                [0.0, 0.0],
            ),
        ];
        engine
            .draw_3d(&green_state, &green_verts, Some(&[0, 1, 2, 0, 2, 3]))
            .unwrap();

        let mut rgba = vec![0u8; 64 * 64 * 4];
        engine
            .readback(
                crate::types::ReadbackSource::Scene,
                None,
                &mut rgba,
                64,
                64,
                64 * 4,
                crate::types::ReadbackFormat::Rgba8,
            )
            .unwrap();
        let center = (32 * 64 + 32) * 4;
        assert!(
            rgba[center] > 200 && rgba[center + 1] < 20 && rgba[center + 2] < 20,
            "closer RED person must occlude both farther BLUE person and behind-person Pass-5 GREEN quad, got {:?}",
            &rgba[center..center + 4]
        );
    }

    #[test]
    fn argb4444_opaque_cutout_forest_writes_depth_and_occludes_distant_forest() {
        let _gpu_guard = crate::LIB_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut g = SceneGraph::new();
        let clu = g.add_empty_cluster("test_forest_cutout");

        // Build a synthetic 2x16 ARGB4444 `.txr` with `PFRM` chunk:
        // row 0 = alpha 0/15, row 1 = alpha 1/15 (17/255), rows 2..16 = alpha 15/15 (14/15 = 93%
        // >= 85% -> `OpaqueCutout`). With `Linear` filtering, sampling between row 0 and row 1
        // yields `0 < alpha < 15/255`, proving `ALPHAREF = 15` (not `shaders.rs`'s `> 0.0`
        // fallback) discards the low-alpha fringe without writing depth.
        let build_cutout_txr = |solid_px: u16| -> Vec<u8> {
            let w = 2u16;
            let h = 16u16;
            let mut buf = vec![0u8; 18];
            buf[0] = 12; // id_len = LOFF chunk (12 bytes)
            buf[2] = 2; // uncompressed true-color
            buf[12..14].copy_from_slice(&w.to_le_bytes());
            buf[14..16].copy_from_slice(&h.to_le_bytes());
            buf[16] = 16; // bpp = 16
            buf[17] = 0x20; // top-left origin so v=0 is top transparent row, v=1 is bottom solid rows
            let loff = 18u32 + 12 + u32::from(w) * u32::from(h) * 2;
            buf.extend_from_slice(b"LOFF\x04\x00\x00\x00");
            buf.extend_from_slice(&loff.to_le_bytes());
            for y in 0..h {
                let px = match y {
                    0 => 0x0000u16,
                    1 => 0x1000u16 | (solid_px & 0x0FFF),
                    _ => solid_px,
                };
                for _ in 0..w {
                    buf.extend_from_slice(&px.to_le_bytes());
                }
            }
            // Append retail `PFRM` chunk declaring ARGB4444 masks (R=0x0F00, G=0x00F0, B=0x000F, A=0xF000).
            buf.extend_from_slice(b"PFRM");
            buf.extend_from_slice(&16u32.to_le_bytes());
            for mask in [0x0F00u32, 0x00F0, 0x000F, 0xF000] {
                buf.extend_from_slice(&mask.to_le_bytes());
            }
            buf
        };
        let near_txr = build_cutout_txr(0xF0F0); // solid green, top 1/8 transparent
        let far_txr = build_cutout_txr(0xFAAA); // solid fogged gray, top 1/8 transparent
        let mut pack_bytes = Vec::new();
        let r0 = 0..near_txr.len();
        pack_bytes.extend_from_slice(&near_txr);
        let r1 = pack_bytes.len()..pack_bytes.len() + far_txr.len();
        pack_bytes.extend_from_slice(&far_txr);

        let res = openkor_formats::scene_res::SceneResFile {
            mode: openkor_formats::scene_res::SceneResMode::Binary,
            colors: Vec::new(),
            effects: Vec::new(),
            sound_files: Vec::new(),
            sounds: Vec::new(),
            mask_files: Vec::new(),
            texture_files: vec![
                openkor_formats::scene_res::TextureFileEntry {
                    name: "txr\\For22_01.txr".into(),
                    noload: false,
                    memfix: false,
                    bumpcoord: false,
                    extra_param: 0,
                    payload: Some(r0),
                },
                openkor_formats::scene_res::TextureFileEntry {
                    name: "txr\\For22_02.txr".into(),
                    noload: false,
                    memfix: false,
                    bumpcoord: false,
                    extra_param: 0,
                    payload: Some(r1),
                },
            ],
            materials: Vec::new(),
            palette_files: Vec::new(),
            back_files: Vec::new(),
        };
        let mut assets = SceneAssetBank::new();
        assets.register_cluster_res(clu, res, pack_bytes, "ENV", None, false);
        assert_eq!(
            assets.tex_alpha_kind(clu, 0),
            TextureAlphaKind::OpaqueCutout
        );

        let cam = VisibilityCamera {
            viewport_width: 64,
            viewport_height: 64,
            near_z: 0.5,
            far_z: 100.0,
            ..VisibilityCamera::default()
        };
        let root_view = PortalViewState::from_camera(&cam);
        let vis = VisibilityFrame {
            views: vec![root_view],
            ..VisibilityFrame::default()
        };

        let stage_disabled = openkor_scene::CompiledStageState::default();
        let mk_forest_batch = |tex_idx: usize, y: f32, half: f32| {
            let mut st0 = stage_disabled;
            st0.source = StageTextureSource::ClusterTexture {
                tex_idx,
                color_key: None,
            };
            st0.color_op = SceneStageOp::Modulate;
            st0.color_arg1 = 2;
            st0.color_arg2 = 0;
            st0.alpha_op = SceneStageOp::Modulate;
            st0.alpha_arg1 = 2;
            st0.alpha_arg2 = 0;
            st0.address_mode_u = SceneAddressMode::Clamp;
            st0.address_mode_v = SceneAddressMode::Clamp;
            st0.filter = SceneFilterMode::Linear;
            SceneDrawBatch {
                cluster: clu,
                node: None,
                view_idx: 0,
                world_mat: Mat3x4::IDENTITY,
                primitive: ScenePrimitive::TriangleList,
                cull_mode: SceneCullMode::None,
                unlit_tint_rgba: None,
                material: CompiledMaterialState {
                    resolved_material_idx: tex_idx,
                    diffuse: [1.0, 1.0, 1.0, 1.0],
                    ambient: [1.0, 1.0, 1.0, 1.0],
                    specular: [0.0; 4],
                    power: 0.0,
                    lighting_enable: false,
                    color_vertex: true,
                    alpha_blend_enable: true,
                    fog_enable: false,
                    z_enable: true,
                    z_write_enable: true,
                    z_func: SceneCompareFunc::LessEqual,
                    texture_factor: 0xFFFF_FFFF,
                    stages: [st0, stage_disabled],
                },
                fog_ambient: openkor_scene::CompiledFogAmbient {
                    fog_enable: false,
                    fog_mode: 0,
                    fog_start: 0.0,
                    fog_end: 100.0,
                    fog_color_argb: 0,
                    ambient_color_argb: 0xFFFF_FFFF,
                },
                lights: Vec::new(),
                geometry: SceneBatchGeometry::Dynamic {
                    vertices: vec![
                        openkor_scene::SceneVertex3D {
                            pos: [-half, y, -half],
                            normal: [0.0, -1.0, 0.0],
                            color: 0xFFFF_FFFF,
                            specular: 0,
                            uv0: [0.0, 1.0],
                            uv1: [0.0, 1.0],
                        },
                        openkor_scene::SceneVertex3D {
                            pos: [half, y, -half],
                            normal: [0.0, -1.0, 0.0],
                            color: 0xFFFF_FFFF,
                            specular: 0,
                            uv0: [1.0, 1.0],
                            uv1: [1.0, 1.0],
                        },
                        openkor_scene::SceneVertex3D {
                            pos: [half, y, half],
                            normal: [0.0, -1.0, 0.0],
                            color: 0xFFFF_FFFF,
                            specular: 0,
                            uv0: [1.0, 0.0],
                            uv1: [1.0, 0.0],
                        },
                        openkor_scene::SceneVertex3D {
                            pos: [-half, y, half],
                            normal: [0.0, -1.0, 0.0],
                            color: 0xFFFF_FFFF,
                            specular: 0,
                            uv0: [0.0, 0.0],
                            uv1: [0.0, 0.0],
                        },
                    ],
                    indices: vec![0, 1, 2, 0, 2, 3],
                },
            }
        };

        // Submit NEAR green forest BEFORE FAR fogged-gray forest (matching front-to-back room
        // traversal order in `ce.b3d`). Shift far quad slightly higher so its solid bottom shows
        // behind the near quad's transparent top cutout strip.
        let near_forest = mk_forest_batch(0, 5.0, 3.0);
        let mut far_forest = mk_forest_batch(1, 20.0, 24.0);
        if let SceneBatchGeometry::Dynamic { vertices, .. } = &mut far_forest.geometry {
            for v in vertices {
                v.pos[2] += 10.0;
            }
        }
        assert!(!is_translucent_pass_batch(&assets, &g, &near_forest));

        // LOD cross-fade (`diffuse[3] < 0.99`), `nozw` (`!z_write_enable`), and `$$People`
        // billboards using `OpaqueCutout` textures must all stay in Pass 1.
        let mut lod_fade = near_forest.clone();
        lod_fade.material.diffuse[3] = 0.5;
        assert!(is_translucent_pass_batch(&assets, &g, &lod_fade));
        let mut nozw = near_forest.clone();
        nozw.material.z_write_enable = false;
        assert!(is_translucent_pass_batch(&assets, &g, &nozw));
        let people_node = g.insert_node(openkor_scene::SceneNode {
            id: NodeId(0),
            cluster: clu,
            alive: true,
            name: "p_cutout".into(),
            raw_kind: 18,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 2.0),
            parent: None,
            slots: Vec::new(),
            kind: SceneNodeKind::Callback {
                test_fn: "$$People".into(),
                event_fn: None,
                target_ref: None,
                target_node: None,
                info: openkor_formats::b3d::B3dInts3 {
                    a: 0,
                    b: 0,
                    values: Vec::new(),
                },
            },
        });
        let mut people_cutout = near_forest.clone();
        people_cutout.node = Some(people_node);
        assert!(
            is_translucent_pass_batch(&assets, &g, &people_cutout),
            "$$People billboards with OpaqueCutout textures must remain in Pass 1 for Z-sorting"
        );

        let frame = CompiledSceneFrame {
            batches: vec![near_forest, far_forest],
            sprites_2d: Vec::new(),
        };
        let mut engine = RenderEngine::new_offscreen(crate::RenderConfig {
            width: 64,
            height: 64,
            ..Default::default()
        })
        .expect("offscreen engine");
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        let mut submitter = SceneSubmitter::new();
        let params = FrameRenderParams::full_target(64, 64);
        submitter
            .submit_compiled_frame(&mut engine, &mut assets, &g, &vis, &frame, &params, None)
            .unwrap();

        let mut rgba = vec![0u8; 64 * 64 * 4];
        engine
            .readback(
                crate::types::ReadbackSource::Scene,
                None,
                &mut rgba,
                64,
                64,
                64 * 4,
                crate::types::ReadbackFormat::Rgba8,
            )
            .unwrap();

        // Center pixel lies inside near green forest solid area -> far gray forest must be occluded!
        let center = (32 * 64 + 32) * 4;
        assert!(
            rgba[center] < 20 && rgba[center + 1] > 200 && rgba[center + 2] < 20,
            "near ARGB4444 cutout forest must occlude far forest behind it, got {:?}",
            &rgba[center..center + 4]
        );

        // Top row of near quad (`y=15`, inside near quad's transparent `alpha=0` top 1/8 band)
        // must discard without writing depth so the far gray forest shows through!
        let cutout_gap = (15 * 64 + 32) * 4;
        assert!(
            rgba[cutout_gap] > 140 && rgba[cutout_gap + 1] > 140 && rgba[cutout_gap + 2] > 140,
            "transparent sky band of near cutout forest must not block far forest, got {:?}",
            &rgba[cutout_gap..cutout_gap + 4]
        );
    }

    #[test]
    fn argb8888_pass_routing_matches_argb4444_cutout_soft_and_stage1_reflection() {
        use openkor_formats::scene_res::{SceneResFile, SceneResMode, TextureFileEntry};

        let make_tga32 = |alphas: &[u8]| -> Vec<u8> {
            let mut buf = vec![0u8; 18];
            buf[2] = 2;
            buf[12] = alphas.len() as u8;
            buf[14] = 1;
            buf[16] = 32;
            buf[17] = 0x28;
            for &a in alphas {
                buf.extend_from_slice(&[0x20, 0x40, 0x80, a]);
            }
            buf
        };
        let make_tga24 = |n: usize| -> Vec<u8> {
            let mut buf = vec![0u8; 18];
            buf[2] = 2;
            buf[12] = n as u8;
            buf[14] = 1;
            buf[16] = 24;
            buf[17] = 0x20;
            buf.extend(std::iter::repeat_n([0x20, 0x40, 0x80], n).flatten());
            buf
        };

        let mut pack_bytes = Vec::new();
        let mut push_blob = |blob: &[u8]| -> std::ops::Range<usize> {
            let start = pack_bytes.len();
            pack_bytes.extend_from_slice(blob);
            start..pack_bytes.len()
        };
        let r_cutout = push_blob(&make_tga32(&[0, 0, 255, 255, 255, 255, 255, 255, 255, 255]));
        let r_soft = push_blob(&make_tga32(&[0, 100, 140, 200]));
        let r_opaque24 = push_blob(&make_tga24(4));

        let g = SceneGraph::new();
        let clu = ClusterId(0);
        let mk_entry = |name: &str, payload| TextureFileEntry {
            name: name.into(),
            noload: false,
            memfix: false,
            bumpcoord: false,
            extra_param: 0,
            payload: Some(payload),
        };
        let res = SceneResFile {
            mode: SceneResMode::Binary,
            colors: Vec::new(),
            effects: Vec::new(),
            sound_files: Vec::new(),
            sounds: Vec::new(),
            mask_files: Vec::new(),
            texture_files: vec![
                mk_entry("cutout32.txr", r_cutout),
                mk_entry("soft32.txr", r_soft),
                mk_entry("opaque24.txr", r_opaque24),
            ],
            materials: Vec::new(),
            palette_files: Vec::new(),
            back_files: Vec::new(),
        };
        let mut assets = SceneAssetBank::new();
        assets.register_cluster_res(clu, res, pack_bytes, "ENV", None, false);

        assert_eq!(
            assets.tex_alpha_kind(clu, 0),
            TextureAlphaKind::OpaqueCutout
        );
        assert_eq!(
            assets.tex_alpha_kind(clu, 1),
            TextureAlphaKind::SoftTranslucent
        );

        let mk_batch = |tex0: usize, with_refl_stage1: bool| {
            let st0 = openkor_scene::CompiledStageState {
                source: StageTextureSource::ClusterTexture {
                    tex_idx: tex0,
                    color_key: None,
                },
                color_op: SceneStageOp::Modulate,
                ..openkor_scene::CompiledStageState::default()
            };
            let mut st1 = openkor_scene::CompiledStageState::default();
            if with_refl_stage1 {
                st1.source = StageTextureSource::ClusterTexture {
                    tex_idx: 1,
                    color_key: None,
                };
                st1.color_op = SceneStageOp::BlendTextureAlpha;
                st1.alpha_op = SceneStageOp::SelectArg2;
            }
            SceneDrawBatch {
                cluster: clu,
                node: None,
                view_idx: 0,
                world_mat: Mat3x4::IDENTITY,
                primitive: ScenePrimitive::TriangleList,
                cull_mode: SceneCullMode::None,
                unlit_tint_rgba: None,
                material: CompiledMaterialState {
                    resolved_material_idx: 0,
                    diffuse: [1.0, 1.0, 1.0, 1.0],
                    ambient: [0.0; 4],
                    specular: [0.0; 4],
                    power: 0.0,
                    lighting_enable: false,
                    color_vertex: true,
                    alpha_blend_enable: true,
                    fog_enable: false,
                    z_enable: true,
                    z_write_enable: true,
                    z_func: SceneCompareFunc::LessEqual,
                    texture_factor: 0xFFFF_FFFF,
                    stages: [st0, st1],
                },
                fog_ambient: openkor_scene::CompiledFogAmbient {
                    fog_enable: false,
                    fog_mode: 3,
                    fog_color_argb: 0,
                    fog_start: 0.0,
                    fog_end: 100.0,
                    ambient_color_argb: 0xFFFF_FFFF,
                },
                lights: Vec::new(),
                geometry: SceneBatchGeometry::Dynamic {
                    vertices: Vec::new(),
                    indices: Vec::new(),
                },
            }
        };

        // 32-bit Argb8888 cutout routes to Pass 0 (opaque cutout with alpha-test).
        assert!(!is_translucent_pass_batch(&assets, &g, &mk_batch(0, false)));
        // 32-bit Argb8888 soft translucent routes to Pass 1 even when paired with stage-1 reflection.
        assert!(is_translucent_pass_batch(&assets, &g, &mk_batch(1, true)));
        // Opaque 24-bit Xrgb8888 with stage-1 Argb8888 reflection stays in Pass 0.
        assert!(!is_translucent_pass_batch(&assets, &g, &mk_batch(2, true)));
    }

    #[test]
    fn static_slab_matches_dynamic_staging_pixel_for_pixel_and_terrain_slab_reuploads() {
        let _guard = crate::LIB_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let game_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !game_dir.join("ENV/ap.b3d").exists() || !game_dir.join("ENV/aa.b3d").exists() {
            return;
        }
        let fs = openkor_vfs::HostFs::with_root(&game_dir);

        let mut g = SceneGraph::new();
        let common_c = g
            .mount_cluster_from_vfs(
                &fs,
                "common",
                "COMMON/COMMON.B3D",
                Some("COMMON/COMMON.RES"),
                Some("COMMON/COMMON.OVL"),
            )
            .expect("common.b3d");
        let ap_c = g
            .mount_cluster_from_vfs(&fs, "ap", "ENV/ap.b3d", Some("ENV/ap.res"), None)
            .expect("ap.b3d");
        let aa_c = g
            .mount_cluster_from_vfs(&fs, "aa", "ENV/aa.b3d", Some("ENV/aa.res"), None)
            .expect("aa.b3d");
        let trucks_c = g
            .mount_cluster_from_vfs(
                &fs,
                "trucks",
                "COMMON/trucks.b3d",
                Some("COMMON/trucks.res"),
                None,
            )
            .expect("trucks.b3d");
        g.resolve_links();

        let mut engine = RenderEngine::new_offscreen(crate::RenderConfig {
            width: 160,
            height: 120,
            ..crate::RenderConfig::default()
        })
        .expect("offscreen engine");
        let mut assets = SceneAssetBank::new();
        assets
            .register_cluster_from_vfs(common_c, &fs, "COMMON/common.res", true)
            .expect("common.res");
        assets
            .register_cluster_from_vfs(ap_c, &fs, "ENV/ap.res", false)
            .expect("ap.res");
        assets
            .register_cluster_from_vfs(aa_c, &fs, "ENV/aa.res", false)
            .expect("aa.res");
        assets
            .register_cluster_from_vfs(trucks_c, &fs, "COMMON/trucks.res", false)
            .expect("trucks.res");

        let cam_room = g.find_by_name("room_ap_044").expect("room_ap_044");
        let b = room_geometry_bounds(&g, cam_room).expect("bounds");
        let center = Vec3::new(b.center.x, b.center.y, b.center.z + 4.0);
        let cam = VisibilityCamera {
            view_mat: Mat3x4::translation(Vec3::new(-center.x, -center.y, -center.z)),
            proj_mat: build_perspective_proj(1.2, 0.9, false, Some(160.0 / 120.0)),
            viewport_width: 160,
            viewport_height: 120,
            near_z: 0.5,
            far_z: 600.0,
            has_d3d_device: true,
            ..VisibilityCamera::default()
        };
        let vis = collect_visible(&g, cam_room, &cam);
        let compiled = compile_scene_draws_with_lights(
            &g,
            &vis,
            None,
            &[],
            &[],
            &[],
            &DrawCompileOptions {
                camera_world_pos: center,
                ..DrawCompileOptions::default()
            },
            |cid| assets.palette_for_cluster(cid),
            |cid, tidx| assets.tex_meta(cid, tidx),
            |cid, midx| assets.mask_dims(cid, midx),
        );
        assert!(
            compiled
                .batches
                .iter()
                .any(|b| matches!(b.geometry, SceneBatchGeometry::Static(_))),
            "ENV/ap must emit Static batches"
        );

        let params = FrameRenderParams::full_target(160, 120);
        let mut sub_static = SceneSubmitter::new();
        let mut sub_dyn = SceneSubmitter::new();
        sub_dyn.force_dynamic_static_meshes = true;

        // Render with static GPU slabs.
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.1, 0.2, 0.3, 1.0], 1.0, None);
        let st_static = sub_static
            .submit_compiled_frame(
                &mut engine,
                &mut assets,
                &g,
                &vis,
                &compiled,
                &params,
                Some(&fs),
            )
            .expect("static submit");
        assert!(st_static.triangles_submitted > 0);
        assert!(assets.cached_static_slab_buffer_count() >= 1);
        let mut rgba_static = vec![0u8; 160 * 120 * 4];
        engine
            .readback(
                crate::ReadbackSource::Scene,
                None,
                &mut rgba_static,
                160,
                120,
                160 * 4,
                crate::ReadbackFormat::Rgba8,
            )
            .expect("readback static");

        // Render identically via forced dynamic staging — must match pixel-for-pixel!
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.1, 0.2, 0.3, 1.0], 1.0, None);
        let st_dyn = sub_dyn
            .submit_compiled_frame(
                &mut engine,
                &mut assets,
                &g,
                &vis,
                &compiled,
                &params,
                Some(&fs),
            )
            .expect("dynamic submit");
        assert_eq!(st_static.triangles_submitted, st_dyn.triangles_submitted);
        let mut rgba_dyn = vec![0u8; 160 * 120 * 4];
        engine
            .readback(
                crate::ReadbackSource::Scene,
                None,
                &mut rgba_dyn,
                160,
                120,
                160 * 4,
                crate::ReadbackFormat::Rgba8,
            )
            .expect("readback dynamic");
        let diff_px = rgba_static
            .as_chunks::<4>()
            .0
            .iter()
            .zip(rgba_dyn.as_chunks::<4>().0.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            diff_px, 0,
            "static GPU slab must match dynamic staging pixel-for-pixel on ENV/ap"
        );

        // Unloading ap_c must destroy its static slab buffers with zero leaks.
        assets.unload_cluster(&mut engine, ap_c);
        assert_eq!(assets.cached_static_slab_buffer_count(), 0);
        assert_eq!(engine.active_static_buffer_count(), 0);

        // Also verify pixel-for-pixel parity on COMMON/TRUCKS.B3D with both `intensity_enabled: true`
        // and `intensity_enabled: false` (exercising fixed vertex lighting in static slabs).
        let truck_root = g
            .nodes()
            .iter()
            .filter(|n| n.alive && n.cluster == trucks_c)
            .find_map(|n| n.name.strip_suffix("BoothSpace"))
            .and_then(|prefix| g.find_by_name(prefix));
        assert!(
            truck_root.is_some(),
            "COMMON/TRUCKS.B3D must contain at least one vehicle root"
        );
        if let Some(root) = truck_root {
            let truck_cam = VisibilityCamera {
                view_mat: Mat3x4::translation(Vec3::new(0.0, 12.0, -2.5)),
                proj_mat: build_perspective_proj(1.2, 0.9, false, Some(160.0 / 120.0)),
                viewport_width: 160,
                viewport_height: 120,
                near_z: 0.5,
                far_z: 200.0,
                has_d3d_device: true,
                ..VisibilityCamera::default()
            };
            let truck_vis = collect_visible(&g, root, &truck_cam);
            for intensity_enabled in [true, false] {
                let truck_compiled = compile_scene_draws_with_lights(
                    &g,
                    &truck_vis,
                    None,
                    &[],
                    &[],
                    &[],
                    &DrawCompileOptions {
                        intensity_enabled,
                        camera_world_pos: Vec3::new(0.0, -12.0, 2.5),
                        ..DrawCompileOptions::default()
                    },
                    |cid| assets.palette_for_cluster(cid),
                    |cid, tidx| assets.tex_meta(cid, tidx),
                    |cid, midx| assets.mask_dims(cid, midx),
                );
                assert!(
                    truck_compiled
                        .batches
                        .iter()
                        .any(|b| matches!(b.geometry, SceneBatchGeometry::Static(_))),
                    "COMMON/TRUCKS.B3D must emit Static batches (intensity={intensity_enabled})"
                );
                engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.1, 0.2, 0.3, 1.0], 1.0, None);
                let s_stat = sub_static
                    .submit_compiled_frame(
                        &mut engine,
                        &mut assets,
                        &g,
                        &truck_vis,
                        &truck_compiled,
                        &params,
                        Some(&fs),
                    )
                    .expect("truck static submit");
                let mut px_s = vec![0u8; 160 * 120 * 4];
                engine
                    .readback(
                        crate::ReadbackSource::Scene,
                        None,
                        &mut px_s,
                        160,
                        120,
                        160 * 4,
                        crate::ReadbackFormat::Rgba8,
                    )
                    .expect("readback truck static");

                engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.1, 0.2, 0.3, 1.0], 1.0, None);
                let s_dyn = sub_dyn
                    .submit_compiled_frame(
                        &mut engine,
                        &mut assets,
                        &g,
                        &truck_vis,
                        &truck_compiled,
                        &params,
                        Some(&fs),
                    )
                    .expect("truck dynamic submit");
                assert_eq!(s_stat.triangles_submitted, s_dyn.triangles_submitted);
                let mut px_d = vec![0u8; 160 * 120 * 4];
                engine
                    .readback(
                        crate::ReadbackSource::Scene,
                        None,
                        &mut px_d,
                        160,
                        120,
                        160 * 4,
                        crate::ReadbackFormat::Rgba8,
                    )
                    .expect("readback truck dynamic");
                let diff = px_s
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(px_d.as_chunks::<4>().0.iter())
                    .filter(|(a, b)| a != b)
                    .count();
                assert_eq!(
                    diff, 0,
                    "TRUCKS.B3D static slab must match dynamic staging pixel-for-pixel (intensity={intensity_enabled})"
                );
            }
            assets.unload_cluster(&mut engine, trucks_c);
            assert_eq!(assets.cached_static_slab_buffer_count(), 0);
            assert_eq!(engine.active_static_buffer_count(), 0);
        }

        // TerrainRenderer uploads one GPU slab, uses zero staging bytes on repeated renders (without foliage),
        // and cleanly releases & re-uploads after `clear_gpu_assets`.
        let mut terrain = crate::TerrainRenderer::load_from_vfs(&fs, "ENV").expect("terrain");
        let aa_cam = VisibilityCamera {
            view_mat: Mat3x4::translation(Vec3::new(-3550.0, 4480.0, -520.0)),
            proj_mat: build_perspective_proj(1.2, 0.9, false, Some(160.0 / 120.0)),
            viewport_width: 160,
            viewport_height: 120,
            near_z: 0.5,
            far_z: 1500.0,
            has_d3d_device: true,
            ..VisibilityCamera::default()
        };
        let fog_scope = ScopedFogAmbient {
            fog_start: 200.0,
            fog_end: 1400.0,
            fog_palette_idx: -1,
            ambient: [0.6, 0.6, 0.6],
        };
        let wctx = crate::WorldEmitterCamera {
            camera: &aa_cam,
            camera_world_pos: Vec3::new(3550.0, -4480.0, 520.0),
            camera_yaw: 0.0,
            fog_scope,
            global_lights: &[],
            frame_time_secs: 0.0,
            params,
        };
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.1, 0.2, 0.3, 1.0], 1.0, None);
        let t1 = terrain
            .render(&mut engine, &mut assets, &g, aa_c, &wctx, false, Some(&fs))
            .expect("terrain pass 1");
        assert!(t1 > 0 && terrain.has_gpu_slab());
        assert_eq!(engine.active_static_buffer_count(), 1);
        engine.flush();
        let staged_after_t1 = engine.total_staged_vertex_bytes();
        let t2 = terrain
            .render(&mut engine, &mut assets, &g, aa_c, &wctx, false, Some(&fs))
            .expect("terrain pass 2");
        assert_eq!(t1, t2);
        engine.flush();
        assert_eq!(
            engine.total_staged_vertex_bytes(),
            staged_after_t1,
            "second terrain pass must upload zero dynamic staging vertex bytes"
        );
        terrain.clear_gpu_assets(&mut engine);
        assert!(!terrain.has_gpu_slab());
        assert_eq!(engine.active_static_buffer_count(), 0);
        // Re-entry after clear_gpu_assets re-uploads cleanly!
        let t3 = terrain
            .render(&mut engine, &mut assets, &g, aa_c, &wctx, false, Some(&fs))
            .expect("terrain pass 3 after clear");
        assert_eq!(t1, t3);
        assert!(terrain.has_gpu_slab());
        terrain.clear_gpu_assets(&mut engine);
        assets.unload_all(&mut engine);
        assert_eq!(engine.active_static_buffer_count(), 0);
    }

    #[test]
    fn static_slab_falls_back_dynamically_on_palette_mutation_and_alternate_vertex_group() {
        let _guard = crate::LIB_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut g = SceneGraph::new();
        let clu = g.add_empty_cluster("fallback_test");
        assert!(g.push_cluster_material(
            clu,
            openkor_scene::SceneMaterial {
                name: "col5".into(),
                spec: openkor_formats::scene_res::parse_material_spec("col 5", false),
            },
        ));
        // `vg_left` covers the left side of the camera view (`x < 0`), `vg_right` covers the right (`x > 0`).
        let mk_vg = |x0: f32, x1: f32| {
            vec![
                openkor_formats::b3d::B3dVertexKey {
                    pos: [x0, 5.0, -2.0],
                    uv: [0.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: openkor_formats::b3d::B3dVertexAttr::Intensity(1.0),
                },
                openkor_formats::b3d::B3dVertexKey {
                    pos: [x1, 5.0, -2.0],
                    uv: [1.0, 0.0],
                    extra_uvs: Vec::new(),
                    attr: openkor_formats::b3d::B3dVertexAttr::Intensity(1.0),
                },
                openkor_formats::b3d::B3dVertexKey {
                    pos: [x1, 5.0, 2.0],
                    uv: [1.0, 1.0],
                    extra_uvs: Vec::new(),
                    attr: openkor_formats::b3d::B3dVertexAttr::Intensity(1.0),
                },
                openkor_formats::b3d::B3dVertexKey {
                    pos: [x0, 5.0, 2.0],
                    uv: [0.0, 1.0],
                    extra_uvs: Vec::new(),
                    attr: openkor_formats::b3d::B3dVertexAttr::Intensity(1.0),
                },
            ]
        };
        let vg_left = g.insert_node(openkor_scene::SceneNode {
            id: NodeId(0),
            name: "vg_left".into(),
            raw_kind: 7,
            cluster: clu,
            parent: None,
            slots: vec![Vec::new()],
            sphere: BoundingSphere::new(Vec3::new(0.0, 5.0, 0.0), 10.0),
            flags: 0,
            alive: true,
            kind: SceneNodeKind::VertexGroup1 {
                hit_ref: String::new(),
                hit_node: None,
                vertex_kind: 0,
                extra_uv_count: 0,
                vertices: mk_vg(-4.0, -0.5),
            },
        });
        let vg_right = g.insert_node(openkor_scene::SceneNode {
            id: NodeId(0),
            name: "vg_right".into(),
            raw_kind: 7,
            cluster: clu,
            parent: None,
            slots: vec![Vec::new()],
            sphere: BoundingSphere::new(Vec3::new(0.0, 5.0, 0.0), 10.0),
            flags: 0,
            alive: true,
            kind: SceneNodeKind::VertexGroup1 {
                hit_ref: String::new(),
                hit_node: None,
                vertex_kind: 0,
                extra_uv_count: 0,
                vertices: mk_vg(0.5, 4.0),
            },
        });
        let mesh = g.insert_node(openkor_scene::SceneNode {
            id: NodeId(0),
            name: "quad_mesh".into(),
            raw_kind: 35,
            cluster: clu,
            parent: Some(vg_left),
            slots: Vec::new(),
            sphere: BoundingSphere::new(Vec3::new(0.0, 5.0, 0.0), 10.0),
            flags: 0,
            alive: true,
            kind: SceneNodeKind::Mesh {
                mesh_kind: 35,
                mat_idx: 0,
                faces: openkor_formats::b3d::B3dMeshFaces::Triangles(vec![
                    openkor_formats::b3d::B3dTriFace {
                        flags: 0,
                        tex_scale: 1.0,
                        mat_idx: 0,
                        aux_idx: 0,
                        vert_count: 3,
                        indices: [0, 1, 2],
                    },
                    openkor_formats::b3d::B3dTriFace {
                        flags: 0,
                        tex_scale: 1.0,
                        mat_idx: 0,
                        aux_idx: 0,
                        vert_count: 3,
                        indices: [0, 2, 3],
                    },
                ]),
            },
        });

        let mut engine = RenderEngine::new_offscreen(crate::RenderConfig {
            width: 64,
            height: 64,
            ..crate::RenderConfig::default()
        })
        .expect("offscreen engine");
        let mut assets = SceneAssetBank::new();
        assets.set_shared_palette_entry(4, [255, 0, 0]); // `col 5` (1-based) -> red

        let cam = VisibilityCamera {
            view_mat: Mat3x4::IDENTITY,
            proj_mat: build_perspective_proj(1.0, 1.0, false, Some(1.0)),
            viewport_width: 64,
            viewport_height: 64,
            near_z: 0.5,
            far_z: 100.0,
            has_d3d_device: true,
            ..VisibilityCamera::default()
        };
        let make_vis = |vg: NodeId| {
            let mut vf = VisibilityFrame::default();
            vf.views.push(PortalViewState::from_camera(&cam));
            vf.fog_scopes.push(ScopedFogAmbient {
                fog_start: 100.0,
                fog_end: 500.0,
                fog_palette_idx: -1,
                ambient: [1.0, 1.0, 1.0],
            });
            vf.packets.push(openkor_scene::DrawPacket {
                cluster: clu,
                node: mesh,
                kind: openkor_scene::DrawPacketKind::Mesh,
                world_mat: Mat3x4::IDENTITY,
                clip_flags: 0,
                alpha: 255,
                mirror_parity: false,
                active_vertex_group: Some(vg),
                view_idx: 0,
                fog_idx: 0,
                noz_override: false,
                room_env_idx: None,
                local_light_indices: [0; openkor_scene::MAX_SCOPED_PACKET_LIGHTS],
                local_light_count: 0,
            });
            vf
        };
        let params = FrameRenderParams::full_target(64, 64);
        let mut submitter = SceneSubmitter::new();
        let read_px = |eng: &mut RenderEngine, x: u32, y: u32| -> [u8; 4] {
            let mut buf = vec![0u8; 64 * 64 * 4];
            eng.readback(
                crate::ReadbackSource::Scene,
                None,
                &mut buf,
                64,
                64,
                64 * 4,
                crate::ReadbackFormat::Rgba8,
            )
            .expect("readback");
            let off = ((y * 64 + x) * 4) as usize;
            [buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]
        };

        // 1. Initial submit bakes the cluster slab with red (`palette[4] = [255, 0, 0]`) under `vg_left`.
        let vis_left = make_vis(vg_left);
        let comp_red = compile_scene_draws_with_lights(
            &g,
            &vis_left,
            None,
            &[],
            &[],
            &[],
            &DrawCompileOptions::default(),
            |cid| assets.palette_for_cluster(cid),
            |cid, tidx| assets.tex_meta(cid, tidx),
            |cid, midx| assets.mask_dims(cid, midx),
        );
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        submitter
            .submit_compiled_frame(
                &mut engine,
                &mut assets,
                &g,
                &vis_left,
                &comp_red,
                &params,
                None,
            )
            .expect("initial slab submit");
        assert_eq!(assets.cached_static_slab_buffer_count(), 1);
        // `1.0` linear maps through `ResolveLinear` (`k = 0.95`) to `0.975` linear (`252/255` sRGB).
        assert_eq!(read_px(&mut engine, 16, 32), [252, 0, 0, 255]);
        assert_eq!(read_px(&mut engine, 48, 32), [0, 0, 0, 255]);

        // 2. Mutate shared palette `col 5` to green WITHOUT rebuilding the slab: palette-decoupled
        // unlit batches keep hitting the static slab while `ObjectInstance.tint_rgba` applies green!
        assets.set_shared_palette_entry(4, [0, 255, 0]);
        let comp_green = compile_scene_draws_with_lights(
            &g,
            &vis_left,
            None,
            &[],
            &[],
            &[],
            &DrawCompileOptions::default(),
            |cid| assets.palette_for_cluster(cid),
            |cid, tidx| assets.tex_meta(cid, tidx),
            |cid, midx| assets.mask_dims(cid, midx),
        );
        assert!(
            comp_green.batches.first().is_some_and(|b| matches!(
                b.geometry,
                openkor_scene::SceneBatchGeometry::Static(ref k) if k.palette_decoupled_unlit
            )),
            "unlit palette batch must stay palette-decoupled for static slab reuse"
        );
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        submitter
            .submit_compiled_frame(
                &mut engine,
                &mut assets,
                &g,
                &vis_left,
                &comp_green,
                &params,
                None,
            )
            .expect("palette-mutated submit");
        assert_eq!(assets.cached_static_slab_buffer_count(), 1);
        assert_eq!(
            read_px(&mut engine, 16, 32),
            [0, 252, 0, 255],
            "palette mutation must apply via per-object tint without stale red slab"
        );

        // 3. Draw the same mesh node instanced under non-parent `vg_right`: `vertex_group` mismatch
        // in `StaticMeshKey` must fall back dynamically and draw on the right half (leaving left black)!
        assets.set_shared_palette_entry(4, [255, 0, 0]);
        let vis_right = make_vis(vg_right);
        let comp_right = compile_scene_draws_with_lights(
            &g,
            &vis_right,
            None,
            &[],
            &[],
            &[],
            &DrawCompileOptions::default(),
            |cid| assets.palette_for_cluster(cid),
            |cid, tidx| assets.tex_meta(cid, tidx),
            |cid, midx| assets.mask_dims(cid, midx),
        );
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        submitter
            .submit_compiled_frame(
                &mut engine,
                &mut assets,
                &g,
                &vis_right,
                &comp_right,
                &params,
                None,
            )
            .expect("non-parent vg submit");
        assert_eq!(read_px(&mut engine, 16, 32), [0, 0, 0, 255]);
        assert_eq!(
            read_px(&mut engine, 48, 32),
            [252, 0, 0, 255],
            "non-parent vertex_group must trigger dynamic fallback onto right half"
        );

        assets.unload_all(&mut engine);
        assert_eq!(engine.active_static_buffer_count(), 0);
    }

    #[test]
    fn opaque_cutout_honors_materials_ini_alpha_to_coverage_false() {
        let _guard = crate::LIB_GPU_TEST_LOCK.lock().unwrap();
        let Ok(mut engine) = RenderEngine::new_offscreen(crate::RenderConfig {
            width: 32,
            height: 32,
            force_fallback_adapter: false,
            vsync: false,
            msaa_samples: 4,
            render_scale: 1.0,
            ..crate::RenderConfig::default()
        }) else {
            return;
        };
        if engine.msaa_samples() <= 1 {
            return;
        }

        let mut g = SceneGraph::new();
        let cid = g.add_empty_cluster("foliage_a2c");
        let mat_spec = openkor_formats::scene_res::MaterialSpec {
            flags: 1,
            tex_idx: 0,
            ..openkor_formats::scene_res::MaterialSpec::default()
        };
        assert!(g.push_cluster_material(
            cid,
            openkor_scene::SceneMaterial {
                name: "mat_tree_cut".into(),
                spec: mat_spec.clone(),
            },
        ));
        let vg = g.insert_node(openkor_scene::SceneNode {
            id: NodeId(0),
            cluster: cid,
            alive: true,
            name: "vg".into(),
            raw_kind: 7,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::new(0.0, 2.0, 0.0), 5.0),
            slots: vec![Vec::new()],
            kind: openkor_scene::SceneNodeKind::VertexGroup1 {
                hit_ref: String::new(),
                hit_node: None,
                vertex_kind: 2,
                extra_uv_count: 0,
                vertices: vec![
                    openkor_formats::b3d::B3dVertexKey {
                        pos: [-1.0, 2.0, -1.0],
                        uv: [0.0, 0.0],
                        extra_uvs: Vec::new(),
                        attr: openkor_formats::b3d::B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
                    },
                    openkor_formats::b3d::B3dVertexKey {
                        pos: [1.0, 2.0, -1.0],
                        uv: [1.0, 0.0],
                        extra_uvs: Vec::new(),
                        attr: openkor_formats::b3d::B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
                    },
                    openkor_formats::b3d::B3dVertexKey {
                        pos: [1.0, 2.0, 1.0],
                        uv: [1.0, 1.0],
                        extra_uvs: Vec::new(),
                        attr: openkor_formats::b3d::B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
                    },
                ],
            },
        });
        let mesh = g.insert_node(openkor_scene::SceneNode {
            id: NodeId(0),
            cluster: cid,
            alive: true,
            name: "leaf_mesh".into(),
            raw_kind: 8,
            parent: Some(vg),
            flags: 0,
            sphere: BoundingSphere::new(Vec3::new(0.0, 2.0, 0.0), 5.0),
            slots: Vec::new(),
            kind: openkor_scene::SceneNodeKind::Mesh {
                mesh_kind: 35,
                mat_idx: 0,
                faces: openkor_formats::b3d::B3dMeshFaces::Triangles(vec![
                    openkor_formats::b3d::B3dTriFace {
                        flags: 0,
                        tex_scale: 1.0,
                        mat_idx: 0,
                        aux_idx: 0,
                        vert_count: 3,
                        indices: [0, 1, 2],
                    },
                ]),
            },
        });

        let mut assets = SceneAssetBank::new();
        let vfs = openkor_vfs::MemoryVfs::new();
        vfs.write(
            "materials.ini",
            b"[mat_tree_cut]\nalpha_to_coverage = false\n",
        )
        .unwrap();
        let res = openkor_formats::scene_res::SceneResFile {
            mode: openkor_formats::scene_res::SceneResMode::Text,
            effects: Vec::new(),
            sound_files: Vec::new(),
            sounds: Vec::new(),
            mask_files: Vec::new(),
            palette_files: Vec::new(),
            back_files: Vec::new(),
            colors: Vec::new(),
            texture_files: vec![openkor_formats::scene_res::TextureFileEntry {
                name: "tree_leaf.txr".into(),
                noload: false,
                memfix: false,
                bumpcoord: false,
                extra_param: 0,
                payload: None,
            }],
            materials: vec![openkor_formats::scene_res::MaterialEntry {
                name: "mat_tree_cut".into(),
                raw_spec: String::new(),
                spec: mat_spec,
            }],
        };
        assets.register_cluster_res(cid, res, Vec::new(), "", None, true);
        assets.load_material_overrides_from_vfs(&vfs, "materials.ini");
        assert!(
            !assets.semantic_material(cid, 0).wants_alpha_to_coverage(),
            "materials.ini alpha_to_coverage=false must clear SurfaceFlags::ALPHA_TO_COVERAGE"
        );

        let cam = VisibilityCamera {
            view_mat: Mat3x4::IDENTITY,
            proj_mat: build_perspective_proj(1.0, 1.0, false, Some(1.0)),
            viewport_width: 32,
            viewport_height: 32,
            near_z: 0.5,
            far_z: 50.0,
            has_d3d_device: true,
            ..VisibilityCamera::default()
        };
        let mut vis = VisibilityFrame::default();
        vis.views.push(PortalViewState::from_camera(&cam));
        vis.fog_scopes.push(ScopedFogAmbient {
            fog_start: 100.0,
            fog_end: 500.0,
            fog_palette_idx: -1,
            ambient: [1.0, 1.0, 1.0],
        });
        vis.packets.push(openkor_scene::DrawPacket {
            cluster: cid,
            node: mesh,
            kind: openkor_scene::DrawPacketKind::Mesh,
            world_mat: Mat3x4::IDENTITY,
            clip_flags: 0,
            alpha: 255,
            mirror_parity: false,
            view_idx: 0,
            fog_idx: 0,
            noz_override: false,
            active_vertex_group: Some(vg),
            local_light_indices: [0; openkor_scene::MAX_SCOPED_PACKET_LIGHTS],
            local_light_count: 0,
            room_env_idx: None,
        });
        let compiled = compile_scene_draws_with_lights(
            &g,
            &vis,
            None,
            &[],
            &[],
            &[],
            &DrawCompileOptions::default(),
            |c| assets.palette_for_cluster(c),
            |c, tidx| assets.tex_meta(c, tidx),
            |c, midx| assets.mask_dims(c, midx),
        );
        assert_eq!(compiled.batches.len(), 1);

        let submitter = SceneSubmitter::new();
        let root_view = PortalViewState::from_camera(&cam);
        let dev_vp = root_view.to_device_viewport(&root_view, [0, 0, 32, 32]);
        let (view_4x4, _) = build_d3d_camera_matrices(&cam.view_mat, &cam.proj_mat, 0.5, None);
        let st = submitter.build_batch_draw_state(
            &mut engine,
            &mut assets,
            &g,
            &compiled.batches[0],
            &dev_vp,
            view_4x4,
            &FrameRenderParams::full_target(32, 32),
            None,
        );
        assert!(!st.semantic_material.wants_alpha_to_coverage());
    }

    #[test]
    fn phase7_2_scene_submit_instancing_consolidation_and_order_preservation() {
        let _guard = crate::LIB_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        // 1. Exhaustive Draw3DGroupKey float canonicalization & field discrimination.
        let mut s_a = Draw3DState::default();
        let mut s_b = Draw3DState::default();
        s_a.fog_start = -0.0;
        s_b.fog_start = 0.0;
        s_a.fog_end = f32::NAN;
        s_b.fog_end = f32::from_bits(0x7fc0_1234);
        assert_eq!(
            Draw3DGroupKey::from_state(&s_a, false),
            Draw3DGroupKey::from_state(&s_b, false),
            "-0.0 and NaN payloads must canonicalize to equal Draw3DGroupKey"
        );
        s_b.hud_xform.active = true;
        assert_ne!(
            Draw3DGroupKey::from_state(&s_a, false),
            Draw3DGroupKey::from_state(&s_b, false),
            "hud_xform difference must separate Draw3DGroupKey"
        );
        s_b.hud_xform.active = false;
        s_b.stages[0].planar_refl_active = true;
        assert_ne!(
            Draw3DGroupKey::from_state(&s_a, false),
            Draw3DGroupKey::from_state(&s_b, false),
            "StageState::planar_refl_active must separate Draw3DGroupKey"
        );
        s_b.stages[0].planar_refl_active = false;
        s_b.stages[0].planar_refl_scale = [1.0, 2.0];
        assert_ne!(
            Draw3DGroupKey::from_state(&s_a, false),
            Draw3DGroupKey::from_state(&s_b, false),
            "StageState::planar_refl_scale must separate Draw3DGroupKey"
        );

        let mut engine = RenderEngine::new_offscreen(crate::RenderConfig {
            width: 64,
            height: 64,
            ..crate::RenderConfig::default()
        })
        .expect("offscreen engine");
        let mut g = SceneGraph::new();
        let clu = g.add_empty_cluster("inst_test");
        let opaque_spec = openkor_formats::scene_res::parse_material_spec("col 1", false);
        let alpha_red_spec =
            openkor_formats::scene_res::parse_material_spec("col 1 att 0.5", false);
        let alpha_blue_spec =
            openkor_formats::scene_res::parse_material_spec("col 2 att 0.5", false);
        for (name, spec) in [
            ("opaque_col", &opaque_spec),
            ("alpha_red", &alpha_red_spec),
            ("alpha_blue", &alpha_blue_spec),
        ] {
            assert!(g.push_cluster_material(
                clu,
                openkor_scene::SceneMaterial {
                    name: name.into(),
                    spec: spec.clone(),
                },
            ));
        }

        let vg = g.insert_node(openkor_scene::SceneNode {
            id: NodeId(0),
            cluster: clu,
            alive: true,
            name: "vg".into(),
            raw_kind: 7,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 2.0),
            slots: vec![Vec::new()],
            kind: openkor_scene::SceneNodeKind::VertexGroup1 {
                hit_ref: String::new(),
                hit_node: None,
                vertex_kind: 2,
                extra_uv_count: 0,
                vertices: vec![
                    openkor_formats::b3d::B3dVertexKey {
                        pos: [-0.6, 0.0, -0.6],
                        uv: [0.0, 0.0],
                        extra_uvs: Vec::new(),
                        attr: openkor_formats::b3d::B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
                    },
                    openkor_formats::b3d::B3dVertexKey {
                        pos: [0.6, 0.0, -0.6],
                        uv: [1.0, 0.0],
                        extra_uvs: Vec::new(),
                        attr: openkor_formats::b3d::B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
                    },
                    openkor_formats::b3d::B3dVertexKey {
                        pos: [0.6, 0.0, 0.6],
                        uv: [1.0, 1.0],
                        extra_uvs: Vec::new(),
                        attr: openkor_formats::b3d::B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
                    },
                    openkor_formats::b3d::B3dVertexKey {
                        pos: [-0.6, 0.0, 0.6],
                        uv: [0.0, 1.0],
                        extra_uvs: Vec::new(),
                        attr: openkor_formats::b3d::B3dVertexAttr::Normal([0.0, -1.0, 0.0]),
                    },
                ],
            },
        });
        let mesh = g.insert_node(openkor_scene::SceneNode {
            id: NodeId(0),
            cluster: clu,
            alive: true,
            name: "quad_mesh".into(),
            raw_kind: 8,
            parent: Some(vg),
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 2.0),
            slots: Vec::new(),
            kind: openkor_scene::SceneNodeKind::Mesh {
                mesh_kind: 35,
                mat_idx: 0,
                faces: openkor_formats::b3d::B3dMeshFaces::Triangles(vec![
                    openkor_formats::b3d::B3dTriFace {
                        flags: 0,
                        tex_scale: 1.0,
                        mat_idx: 0,
                        aux_idx: 0,
                        vert_count: 3,
                        indices: [0, 1, 2],
                    },
                    openkor_formats::b3d::B3dTriFace {
                        flags: 0,
                        tex_scale: 1.0,
                        mat_idx: 0,
                        aux_idx: 0,
                        vert_count: 3,
                        indices: [0, 2, 3],
                    },
                ]),
            },
        });
        let mut assets = SceneAssetBank::new();
        let res = openkor_formats::scene_res::SceneResFile {
            mode: openkor_formats::scene_res::SceneResMode::Text,
            effects: Vec::new(),
            sound_files: Vec::new(),
            sounds: Vec::new(),
            mask_files: Vec::new(),
            palette_files: Vec::new(),
            back_files: Vec::new(),
            colors: Vec::new(),
            texture_files: Vec::new(),
            materials: vec![
                openkor_formats::scene_res::MaterialEntry {
                    name: "opaque_col".into(),
                    raw_spec: String::new(),
                    spec: opaque_spec,
                },
                openkor_formats::scene_res::MaterialEntry {
                    name: "alpha_red".into(),
                    raw_spec: String::new(),
                    spec: alpha_red_spec,
                },
                openkor_formats::scene_res::MaterialEntry {
                    name: "alpha_blue".into(),
                    raw_spec: String::new(),
                    spec: alpha_blue_spec,
                },
            ],
        };
        assets.register_cluster_res(clu, res, Vec::new(), "", None, true);

        let cam = VisibilityCamera {
            view_mat: Mat3x4::translation(Vec3::new(0.0, 10.0, 0.0)),
            proj_mat: build_perspective_proj(1.5, 1.5, false, Some(1.0)),
            viewport_width: 64,
            viewport_height: 64,
            near_z: 0.5,
            far_z: 100.0,
            has_d3d_device: true,
            ..VisibilityCamera::default()
        };
        let mut vis = VisibilityFrame::default();
        vis.views.push(PortalViewState::from_camera(&cam));
        vis.fog_scopes.push(ScopedFogAmbient {
            fog_start: 100.0,
            fog_end: 500.0,
            fog_palette_idx: -1,
            ambient: [1.0, 1.0, 1.0],
        });
        vis.packets.push(openkor_scene::DrawPacket {
            cluster: clu,
            node: mesh,
            kind: openkor_scene::DrawPacketKind::Mesh,
            world_mat: Mat3x4::IDENTITY,
            clip_flags: 0,
            alpha: 255,
            mirror_parity: false,
            view_idx: 0,
            fog_idx: 0,
            noz_override: false,
            active_vertex_group: Some(vg),
            local_light_indices: [0; openkor_scene::MAX_SCOPED_PACKET_LIGHTS],
            local_light_count: 0,
            room_env_idx: None,
        });
        let template_compiled = compile_scene_draws_with_lights(
            &g,
            &vis,
            None,
            &[],
            &[],
            &[],
            &DrawCompileOptions::default(),
            |c| assets.palette_for_cluster(c),
            |c, tidx| assets.tex_meta(c, tidx),
            |c, midx| assets.mask_dims(c, midx),
        );
        assert_eq!(template_compiled.batches.len(), 1);
        let template_batch = template_compiled.batches[0].clone();
        assert!(matches!(
            template_batch.geometry,
            SceneBatchGeometry::Static(_)
        ));

        let mk_static_batch = |x: f32, z: f32, tint: [f32; 4]| {
            let mut b = template_batch.clone();
            b.world_mat = Mat3x4::translation(Vec3::new(x, 0.0, z));
            b.unlit_tint_rgba = Some(tint);
            b.cull_mode = SceneCullMode::None;
            b.material.lighting_enable = false;
            b
        };
        let dyn_quad_verts = vec![
            SceneVertex3D {
                pos: [-0.4, 0.0, -0.4],
                normal: [0.0, -1.0, 0.0],
                color: 0xFF20_E040,
                specular: 0,
                uv0: [0.0, 0.0],
                uv1: [0.0, 0.0],
            },
            SceneVertex3D {
                pos: [0.4, 0.0, -0.4],
                normal: [0.0, -1.0, 0.0],
                color: 0xFF20_E040,
                specular: 0,
                uv0: [1.0, 0.0],
                uv1: [0.0, 0.0],
            },
            SceneVertex3D {
                pos: [0.4, 0.0, 0.4],
                normal: [0.0, -1.0, 0.0],
                color: 0xFF20_E040,
                specular: 0,
                uv0: [1.0, 1.0],
                uv1: [0.0, 0.0],
            },
            SceneVertex3D {
                pos: [-0.4, 0.0, 0.4],
                normal: [0.0, -1.0, 0.0],
                color: 0xFF20_E040,
                specular: 0,
                uv0: [0.0, 1.0],
                uv1: [0.0, 0.0],
            },
        ];
        let mk_dyn_batch = |x: f32, z: f32| {
            let mut b = template_batch.clone();
            b.geometry = SceneBatchGeometry::Dynamic {
                vertices: dyn_quad_verts.clone(),
                indices: vec![0, 1, 2, 0, 2, 3],
            };
            b.world_mat = Mat3x4::translation(Vec3::new(x, 0.0, z));
            b.unlit_tint_rgba = None;
            b.cull_mode = SceneCullMode::None;
            b.material.lighting_enable = false;
            b
        };

        // Frame A has 3 static + 2 dynamic; Frame B has 3 static + 2 dynamic.
        let frame_a = CompiledSceneFrame {
            batches: vec![
                mk_static_batch(-3.0, 2.0, [1.0, 0.2, 0.2, 1.0]),
                mk_dyn_batch(-3.0, -2.0),
                mk_static_batch(0.0, 2.0, [0.2, 1.0, 0.2, 1.0]),
                mk_dyn_batch(0.0, -2.0),
                mk_static_batch(3.0, 2.0, [0.2, 0.2, 1.0, 1.0]),
            ],
            sprites_2d: Vec::new(),
        };
        let frame_b = CompiledSceneFrame {
            batches: vec![
                mk_static_batch(-3.0, 0.0, [1.0, 1.0, 0.2, 1.0]),
                mk_dyn_batch(3.0, -2.0),
                mk_static_batch(0.0, 0.0, [1.0, 0.2, 1.0, 1.0]),
                mk_dyn_batch(0.0, -4.0),
                mk_static_batch(3.0, 0.0, [0.2, 1.0, 1.0, 1.0]),
            ],
            sprites_2d: Vec::new(),
        };

        let mut submitter = SceneSubmitter::new();
        let params = FrameRenderParams::full_target(64, 64);

        // Reference: submit each single batch independently (no cross-batch consolidation).
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        for f in [&frame_a, &frame_b] {
            for b in &f.batches {
                let single = CompiledSceneFrame {
                    batches: vec![b.clone()],
                    sprites_2d: Vec::new(),
                };
                submitter
                    .submit_compiled_frame(
                        &mut engine,
                        &mut assets,
                        &g,
                        &vis,
                        &single,
                        &params,
                        None,
                    )
                    .unwrap();
            }
        }
        engine.present().unwrap();
        let mut rgba_ref = vec![0u8; 64 * 64 * 4];
        engine
            .readback(
                crate::ReadbackSource::Scene,
                None,
                &mut rgba_ref,
                64,
                64,
                64 * 4,
                crate::ReadbackFormat::Rgba8,
            )
            .unwrap();

        // Consolidated multi-frame submission: 6 static -> 1 instanced draw, 4 dynamic -> 1 merged draw!
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        let stats = submitter
            .submit_compiled_frames_masked(
                &mut engine,
                &mut assets,
                &g,
                &[(&vis, &frame_a), (&vis, &frame_b)],
                &params,
                None,
                SubmitPassMask::All,
            )
            .unwrap();
        engine.present().unwrap();
        let flush_stats = engine.last_flush_stats();
        assert_eq!(stats.batches_submitted, 2);
        assert_eq!(stats.instanced_batches, 1);
        assert_eq!(stats.total_instances, 6);
        assert_eq!(stats.dynamic_batches_merged, 3);
        assert_eq!(stats.accounted_raw_batches(), 10);
        assert_eq!(flush_stats.draw_calls_3d, 2);
        assert_eq!(flush_stats.instanced_draw_calls_3d, 1);
        assert_eq!(flush_stats.instances_drawn_3d, 7);

        let mut rgba_cons = vec![0u8; 64 * 64 * 4];
        engine
            .readback(
                crate::ReadbackSource::Scene,
                None,
                &mut rgba_cons,
                64,
                64,
                64 * 4,
                crate::ReadbackFormat::Rgba8,
            )
            .unwrap();
        assert_eq!(
            rgba_cons, rgba_ref,
            "consolidated multi-frame instanced + merged dynamic output must match single-batch reference"
        );

        // 2. Strict order preservation on Pass 1 blended & Pass 2 overlays:
        //    Distinct-state interleaved red(A) -> blue(B) -> red(A) must NEVER reorder the two red
        //    batches together (must emit 3 draws and keep final red on top of blue).
        let mk_blend_batch = |mat_idx: usize, z_enable: bool, y: f32, diff: [f32; 4]| {
            let mut b = template_batch.clone();
            b.geometry = SceneBatchGeometry::Dynamic {
                vertices: vec![
                    SceneVertex3D {
                        pos: [-3.0, y, -3.0],
                        normal: [0.0, -1.0, 0.0],
                        color: 0xFFFF_FFFF,
                        specular: 0,
                        uv0: [0.0, 0.0],
                        uv1: [0.0, 0.0],
                    },
                    SceneVertex3D {
                        pos: [3.0, y, -3.0],
                        normal: [0.0, -1.0, 0.0],
                        color: 0xFFFF_FFFF,
                        specular: 0,
                        uv0: [1.0, 0.0],
                        uv1: [0.0, 0.0],
                    },
                    SceneVertex3D {
                        pos: [3.0, y, 3.0],
                        normal: [0.0, -1.0, 0.0],
                        color: 0xFFFF_FFFF,
                        specular: 0,
                        uv0: [1.0, 1.0],
                        uv1: [0.0, 0.0],
                    },
                    SceneVertex3D {
                        pos: [-3.0, y, 3.0],
                        normal: [0.0, -1.0, 0.0],
                        color: 0xFFFF_FFFF,
                        specular: 0,
                        uv0: [0.0, 1.0],
                        uv1: [0.0, 0.0],
                    },
                ],
                indices: vec![0, 1, 2, 0, 2, 3],
            };
            b.world_mat = Mat3x4::IDENTITY;
            b.unlit_tint_rgba = None;
            b.cull_mode = SceneCullMode::None;
            b.material.resolved_material_idx = mat_idx;
            b.material.diffuse = diff;
            b.material.z_enable = z_enable;
            b.material.z_write_enable = false;
            b.material.lighting_enable = false;
            b.material.color_vertex = false;
            b.material.alpha_blend_enable = true;
            b.material.texture_factor = (((diff[3] * 255.0) as u32) << 24)
                | (((diff[0] * 255.0) as u32) << 16)
                | (((diff[1] * 255.0) as u32) << 8)
                | ((diff[2] * 255.0) as u32);
            b.material.stages[0].color_op = SceneStageOp::SelectArg1;
            b.material.stages[0].color_arg1 = 3; // TFactor
            b.material.stages[0].alpha_op = SceneStageOp::SelectArg1;
            b.material.stages[0].alpha_arg1 = 3; // TFactor
            b
        };
        for z_enable in [true, false] {
            let order_frame = CompiledSceneFrame {
                batches: vec![
                    mk_blend_batch(1, z_enable, 0.0, [1.0, 0.0, 0.0, 0.5]),
                    mk_blend_batch(2, z_enable, 0.0, [0.0, 0.0, 1.0, 0.5]),
                    mk_blend_batch(1, z_enable, 0.0, [1.0, 0.0, 0.0, 0.5]),
                ],
                sprites_2d: Vec::new(),
            };
            engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
            let ord_stats = submitter
                .submit_compiled_frame(
                    &mut engine,
                    &mut assets,
                    &g,
                    &vis,
                    &order_frame,
                    &params,
                    None,
                )
                .unwrap();
            engine.present().unwrap();
            assert_eq!(
                ord_stats.batches_submitted, 3,
                "interleaved A-B-A blended batches (z_enable={z_enable}) must never reorder"
            );
            let mut rgba_ord = vec![0u8; 64 * 64 * 4];
            engine
                .readback(
                    crate::ReadbackSource::Scene,
                    None,
                    &mut rgba_ord,
                    64,
                    64,
                    64 * 4,
                    crate::ReadbackFormat::Rgba8,
                )
                .unwrap();
            let c = &rgba_ord[((32 * 64 + 32) * 4)..((32 * 64 + 32) * 4 + 4)];
            assert!(
                c[0] > c[2] + 30,
                "final red layer must remain on top of blue (z_enable={z_enable}, center={c:?})"
            );
        }

        // 3. Multi-frame Shadow consolidation: 6 static -> 1 instanced draw, 4 dynamic -> 1 merged draw.
        engine.set_shadow_quality(crate::ShadowQuality::Low);
        engine.begin_shadow_cascade(0, &StageState::identity_matrix());
        let sh_draws = submitter
            .submit_compiled_shadow_frames(
                &mut engine,
                &mut assets,
                &g,
                &[&frame_a, &frame_b],
                None,
            )
            .unwrap();
        engine.end_shadow_cascade();
        engine.flush();
        let sh_flush = engine.last_flush_stats();
        assert_eq!(sh_draws, 2);
        assert_eq!(sh_flush.draw_calls_3d, 2);
        assert_eq!(sh_flush.instanced_draw_calls_3d, 1);
        assert_eq!(sh_flush.instances_drawn_3d, 7);

        // 4. `force_dynamic_static_meshes = true` multi-instance fallback (non-retail CI coverage):
        //    must stay byte-identical to static slab instancing for color and succeed cleanly for shadow.
        submitter.force_dynamic_static_meshes = true;
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        let dyn_fb_stats = submitter
            .submit_compiled_frames_masked(
                &mut engine,
                &mut assets,
                &g,
                &[(&vis, &frame_a), (&vis, &frame_b)],
                &params,
                None,
                SubmitPassMask::All,
            )
            .unwrap();
        engine.present().unwrap();
        assert_eq!(dyn_fb_stats.batches_submitted, 2);
        assert_eq!(dyn_fb_stats.instanced_batches, 1);
        assert_eq!(dyn_fb_stats.total_instances, 6);
        let mut rgba_dyn_fb = vec![0u8; 64 * 64 * 4];
        engine
            .readback(
                crate::ReadbackSource::Scene,
                None,
                &mut rgba_dyn_fb,
                64,
                64,
                64 * 4,
                crate::ReadbackFormat::Rgba8,
            )
            .unwrap();
        assert_eq!(
            rgba_dyn_fb, rgba_ref,
            "force_dynamic_static_meshes multi-instance fallback must match reference byte-for-byte"
        );
        engine.begin_shadow_cascade(0, &StageState::identity_matrix());
        let sh_fb_draws = submitter
            .submit_compiled_shadow_frames(
                &mut engine,
                &mut assets,
                &g,
                &[&frame_a, &frame_b],
                None,
            )
            .unwrap();
        engine.end_shadow_cascade();
        engine.flush();
        assert_eq!(sh_fb_draws, 7); // 6 fallback static draws + 1 merged dynamic draw
        submitter.force_dynamic_static_meshes = false;

        // 5. Pass 0 `!z_write_enable` decals (`nozw_batches`) must emit strictly AFTER Pass 0
        //    Z-writers and preserve interleaved A-B-A order without reordering.
        let mk_nozw_decal = |diff: [f32; 4]| {
            let mut b = mk_blend_batch(0, true, -0.05, diff);
            b.material.alpha_blend_enable = false;
            b.material.z_write_enable = false;
            b.material.diffuse = [diff[0], diff[1], diff[2], 1.0];
            b
        };
        let mut zwrite_wall = mk_blend_batch(0, true, 0.0, [0.1, 0.9, 0.1, 1.0]);
        zwrite_wall.material.alpha_blend_enable = false;
        zwrite_wall.material.z_write_enable = true;
        zwrite_wall.material.diffuse = [0.1, 0.9, 0.1, 1.0];
        let nozw_frame = CompiledSceneFrame {
            batches: vec![
                mk_nozw_decal([1.0, 0.0, 0.0, 1.0]),
                mk_nozw_decal([0.0, 0.0, 1.0, 1.0]),
                mk_nozw_decal([1.0, 0.0, 0.0, 1.0]),
                zwrite_wall,
            ],
            sprites_2d: Vec::new(),
        };
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        let nozw_stats = submitter
            .submit_compiled_frame(
                &mut engine,
                &mut assets,
                &g,
                &vis,
                &nozw_frame,
                &params,
                None,
            )
            .unwrap();
        engine.present().unwrap();
        assert_eq!(
            nozw_stats.batches_submitted, 4,
            "Pass 0 !z_write_enable A-B-A decals must stay unmerged and strictly after Z-writer"
        );
        let mut rgba_nozw = vec![0u8; 64 * 64 * 4];
        engine
            .readback(
                crate::ReadbackSource::Scene,
                None,
                &mut rgba_nozw,
                64,
                64,
                64 * 4,
                crate::ReadbackFormat::Rgba8,
            )
            .unwrap();
        let nozw_c = &rgba_nozw[((32 * 64 + 32) * 4)..((32 * 64 + 32) * 4 + 4)];
        assert!(
            nozw_c[0] > 180 && nozw_c[1] < 60 && nozw_c[2] < 60,
            "final red !z_write_enable decal must render after green Z-writer and over blue decal: {nozw_c:?}"
        );

        // 6. Pass 3 Prepass <-> Pass 5 depth-equal invariance under `desktop_prepass_active() == true`
        //    with `clustered_lighting == false` (no `begin_clustered_view`): `light_count == 0`
        //    dynamic batches merge in BOTH passes while `light_count > 0` stay unmerged in BOTH
        //    passes so zero pixels drop out on depth-equal testing.
        engine.set_shadow_quality(crate::ShadowQuality::Off);
        engine.set_reflection_quality(crate::ReflectionQuality::High);
        let sun_scene_light = SceneLightDesc {
            light_type: SceneLightType::Directional,
            position: Vec3::ZERO,
            direction: Vec3::new(0.0, 1.0, 0.0),
            diffuse: [1.0, 1.0, 1.0, 1.0],
            ambient: [0.2, 0.2, 0.2, 1.0],
            specular: [0.0; 4],
            attenuation: [1.0, 0.0, 0.0],
            range: 0.0,
            falloff: 1.0,
            theta: 0.0,
            phi: 0.0,
            fader_priority: 0,
        };
        let mut lit_dyn_a = mk_dyn_batch(-2.0, 2.0);
        lit_dyn_a.material.lighting_enable = true;
        lit_dyn_a.lights = vec![sun_scene_light];
        let mut lit_dyn_b = mk_dyn_batch(2.0, 2.0);
        lit_dyn_b.material.lighting_enable = true;
        lit_dyn_b.lights = vec![sun_scene_light];
        let prepass_frame = CompiledSceneFrame {
            batches: vec![
                mk_dyn_batch(-2.0, -2.0),
                mk_dyn_batch(2.0, -2.0),
                lit_dyn_a,
                lit_dyn_b,
            ],
            sprites_2d: Vec::new(),
        };
        engine.begin_prepass();
        let pre_stats = submitter
            .submit_compiled_frame_masked(
                &mut engine,
                &mut assets,
                &g,
                &vis,
                &prepass_frame,
                &params,
                None,
                SubmitPassMask::PrepassOpaque,
            )
            .unwrap();
        engine.end_prepass();
        engine.clear(ClearFlags::COLOR, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        let main_stats = submitter
            .submit_compiled_frame_masked(
                &mut engine,
                &mut assets,
                &g,
                &vis,
                &prepass_frame,
                &params,
                None,
                SubmitPassMask::MainOpaque,
            )
            .unwrap();
        engine.execute_ssr_pass();
        engine.present().unwrap();
        // 2 unlit quads merged -> 1 draw; 2 lit quads unmerged -> 2 draws => 3 draws in BOTH passes!
        assert_eq!(pre_stats.batches_submitted, 3);
        assert_eq!(pre_stats.dynamic_batches_merged, 1);
        assert_eq!(main_stats.batches_submitted, 3);
        assert_eq!(main_stats.dynamic_batches_merged, 1);
        let mut rgba_prepass_out = vec![0u8; 64 * 64 * 4];
        engine
            .readback(
                crate::ReadbackSource::Scene,
                None,
                &mut rgba_prepass_out,
                64,
                64,
                64 * 4,
                crate::ReadbackFormat::Rgba8,
            )
            .unwrap();
        let lit_non_black = rgba_prepass_out
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|px| px[1] > 40)
            .count();
        assert!(
            lit_non_black >= 16,
            "Pass 3 Prepass + Pass 5 depth-equal must draw all unlit and lit dynamic quads without dropouts (lit_px={lit_non_black})"
        );

        // 7. Cross-frame global back-to-front `$$People` sorting: nearer person in `frame_a`
        //    must still render AFTER farther person in `frame_b` so nearer color stays on top.
        engine.set_reflection_quality(crate::ReflectionQuality::Off);
        let people_node = g.insert_node(openkor_scene::SceneNode {
            id: NodeId(0),
            cluster: clu,
            alive: true,
            name: "people_cb".into(),
            raw_kind: 18,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 2.0),
            slots: Vec::new(),
            kind: SceneNodeKind::Callback {
                event_fn: None,
                target_ref: None,
                target_node: None,
                test_fn: "$$People".into(),
                info: openkor_formats::b3d::B3dInts3 {
                    a: 0,
                    b: 0,
                    values: Vec::new(),
                },
            },
        });
        let mut near_person = mk_blend_batch(1, true, -2.0, [1.0, 0.0, 0.0, 0.5]);
        near_person.node = Some(people_node);
        near_person.material.z_write_enable = false;
        let mut far_person = mk_blend_batch(2, true, 2.0, [0.0, 0.0, 1.0, 0.5]);
        far_person.node = Some(people_node);
        far_person.material.z_write_enable = false;
        let pf_a = CompiledSceneFrame {
            batches: vec![near_person],
            sprites_2d: Vec::new(),
        };
        let pf_b = CompiledSceneFrame {
            batches: vec![far_person],
            sprites_2d: Vec::new(),
        };
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        let p_stats = submitter
            .submit_compiled_frames_masked(
                &mut engine,
                &mut assets,
                &g,
                &[(&vis, &pf_a), (&vis, &pf_b)],
                &params,
                None,
                SubmitPassMask::All,
            )
            .unwrap();
        engine.present().unwrap();
        assert_eq!(p_stats.batches_submitted, 2);
        let mut rgba_people = vec![0u8; 64 * 64 * 4];
        engine
            .readback(
                crate::ReadbackSource::Scene,
                None,
                &mut rgba_people,
                64,
                64,
                64 * 4,
                crate::ReadbackFormat::Rgba8,
            )
            .unwrap();
        let pc = &rgba_people[((32 * 64 + 32) * 4)..((32 * 64 + 32) * 4 + 4)];
        assert!(
            pc[0] > pc[2] + 30,
            "nearer red $$People in frame_a must sort after farther blue $$People in frame_b: {pc:?}"
        );
    }

    #[test]
    fn cylinder_glass_projects_degenerate_and_non_orthonormal_spaces_with_live_refraction_uv1() {
        // Retail `ZilGlassSpace` (`m[3..6] == [0, 0, 0]`) + retail `Glass` quad corners.
        let zil_glass_space = Mat3x4 {
            m: [
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                -0.269_171_8,
                1.004_562_9,
                0.0,
                1.716_252_1,
                0.356_340_74,
            ],
        };
        let quad = [
            (Vec3::new(-1.135, 0.0, 0.995), [0.0, 0.0]),
            (Vec3::new(-1.135, 0.0, -0.925), [0.0, 1.0]),
            (Vec3::new(5.685, 0.0, -1.105), [1.0, 1.0]),
            (Vec3::new(5.685, 0.0, 1.500), [1.0, 0.0]),
        ];
        let cab_r = 1.750_f32;
        let glass = build_curved_cylinder_glass(quad, zil_glass_space, cab_r)
            .expect("degenerate ZilGlassSpace must recover and project cleanly");
        assert!(glass.restored_glass_to_cab.determinant() > 0.5);
        assert_eq!(
            glass.samples.len(),
            (CYLINDER_GLASS_COLS + 1) * (CYLINDER_GLASS_ROWS + 1)
        );
        assert_eq!(
            glass.indices.len(),
            CYLINDER_GLASS_COLS * CYLINDER_GLASS_ROWS * 6
        );
        let expected_r = cab_r * 1.02;
        for s in &glass.samples {
            let r = s.pos_cab.x.hypot(s.pos_cab.y);
            assert!(
                (r - expected_r).abs() < 1e-4,
                "sample cab radius {r} != expected {expected_r}"
            );
            let roundtrip = s.pos_local.transform_point(&glass.restored_glass_to_cab);
            assert!((roundtrip - s.pos_cab).length() < 1e-4);
        }
        // UV0 monotonic across grid
        assert_eq!(glass.samples[0].uv0, [0.0, 0.0]);
        assert_eq!(glass.samples.last().unwrap().uv0, [1.0, 1.0]);

        // Live `env_kind == 3` refraction `uv1` from `cab_view_mat * proj_mat` is non-constant.
        let cab_vp =
            Mat3x4::IDENTITY.mul_mat(&build_perspective_proj(1.6, 1.6 * 0.75, false, None));
        let verts = eval_curved_cylinder_glass_vertices(&glass, &cab_vp, 0xFFFF_FFFF);
        assert_eq!(verts.len(), glass.samples.len());
        let v1_min = verts.iter().map(|v| v.uv1[1]).fold(f32::INFINITY, f32::min);
        let v1_max = verts
            .iter()
            .map(|v| v.uv1[1])
            .fold(f32::NEG_INFINITY, f32::max);
        assert!(
            v1_max - v1_min > 0.15,
            "env_kind==3 refraction v1 must vary across windshield height, got [{v1_min}, {v1_max}]"
        );

        // Non-orthonormal `PatrolGlassSpace`-style matrix (`det ≈ 1.4152`) projects cleanly too.
        let non_ortho = Mat3x4 {
            m: [
                1.15, 0.05, 0.0, 0.0, 1.12, 0.15, 0.0, -0.18, 1.10, 0.0, 1.55, 0.28,
            ],
        };
        let patrol = build_curved_cylinder_glass(quad, non_ortho, 1.68)
            .expect("non-orthonormal GlassSpace must project cleanly");
        assert_eq!(patrol.samples.len(), 297);

        // Invalid inputs return `None` cleanly without panicking.
        assert!(build_curved_cylinder_glass(quad, zil_glass_space, 0.0).is_none());
        assert!(build_curved_cylinder_glass(quad, zil_glass_space, f32::NAN).is_none());
        let bad_uv = [
            (Vec3::new(-1.0, 0.0, 1.0), [0.0, 0.0]),
            (Vec3::new(-1.0, 0.0, -1.0), [0.0, 0.0]),
            (Vec3::new(1.0, 0.0, -1.0), [1.0, 1.0]),
            (Vec3::new(1.0, 0.0, 1.0), [1.0, 0.0]),
        ];
        assert!(build_curved_cylinder_glass(bad_uv, zil_glass_space, 1.75).is_none());
        let zero_mat = Mat3x4 { m: [0.0; 12] };
        assert!(build_curved_cylinder_glass(quad, zero_mat, 1.75).is_none());
    }

    #[test]
    fn emissive_gain_override_gates_sidecar_emissive_and_bypasses_in_classic() {
        use openkor_scene::{
            CompiledFogAmbient, CompiledStageState, SceneCompareFunc, SceneStageOp,
        };
        use openkor_vfs::{MemoryVfs, Vfs};

        let _gpu_guard = crate::LIB_GPU_TEST_LOCK.lock().unwrap();
        let mut engine = RenderEngine::new_offscreen(crate::RenderConfig {
            width: 64,
            height: 64,
            ..crate::RenderConfig::default()
        })
        .expect("offscreen engine");
        let mut submitter = SceneSubmitter::new();
        let mut assets = SceneAssetBank::new();

        let vfs = MemoryVfs::new();
        vfs.create_dir_all("COMMON/txr").unwrap();
        let mut dark_rgba = Vec::with_capacity(4 * 4 * 4);
        let mut em_rgba = Vec::with_capacity(4 * 4 * 4);
        for _ in 0..16 {
            dark_rgba.extend_from_slice(&[0u8, 0, 0, 255]);
            em_rgba.extend_from_slice(&[0u8, 255, 0, 255]);
        }
        let dark_png =
            openkor_formats::png::encode_rgba_png(4, 4, &dark_rgba).expect("encode dark");
        let em_png =
            openkor_formats::png::encode_rgba_png(4, 4, &em_rgba).expect("encode emissive");
        vfs.write("COMMON/txr/CabGauge.png", &dark_png).unwrap();
        vfs.write("COMMON/txr/CabGauge_emissive.png", &em_png)
            .unwrap();
        assets.set_allow_loose_albedo(&mut engine, true, Some(&vfs));

        let res = openkor_formats::scene_res::SceneResFile {
            mode: openkor_formats::scene_res::SceneResMode::Text,
            effects: Vec::new(),
            sound_files: Vec::new(),
            sounds: Vec::new(),
            mask_files: Vec::new(),
            palette_files: Vec::new(),
            back_files: Vec::new(),
            colors: Vec::new(),
            texture_files: vec![openkor_formats::scene_res::TextureFileEntry {
                name: "txr\\CabGauge.txr".into(),
                noload: false,
                memfix: false,
                bumpcoord: false,
                extra_param: 0,
                payload: None,
            }],
            materials: vec![openkor_formats::scene_res::MaterialEntry {
                name: "CabGauge".into(),
                raw_spec: String::new(),
                spec: openkor_formats::scene_res::MaterialSpec::default(),
            }],
        };
        let clu = ClusterId(0);
        assets.register_cluster_res(clu, res, Vec::new(), "COMMON", None, false);

        let g = SceneGraph::new();
        let cam = VisibilityCamera {
            view_mat: Mat3x4::IDENTITY,
            proj_mat: build_perspective_proj(1.6, 1.6, false, None),
            viewport_width: 64,
            viewport_height: 64,
            near_z: 0.1,
            far_z: 100.0,
            has_d3d_device: true,
            ..VisibilityCamera::default()
        };
        let vis = openkor_scene::VisibilityFrame {
            views: vec![openkor_scene::PortalViewState::from_camera(&cam)],
            ..Default::default()
        };
        let stage0 = CompiledStageState {
            source: StageTextureSource::ClusterTexture {
                tex_idx: 0,
                color_key: None,
            },
            color_op: SceneStageOp::Modulate,
            color_arg1: 2,
            color_arg2: 0,
            alpha_op: SceneStageOp::SelectArg1,
            alpha_arg1: 2,
            alpha_arg2: 0,
            ..CompiledStageState::default()
        };
        let stage1 = CompiledStageState::default();
        let mat = CompiledMaterialState {
            resolved_material_idx: 0,
            diffuse: [1.0, 1.0, 1.0, 1.0],
            ambient: [1.0, 1.0, 1.0, 1.0],
            specular: [0.0; 4],
            power: 0.0,
            texture_factor: 0xFFFF_FFFF,
            alpha_blend_enable: false,
            fog_enable: false,
            z_enable: false,
            z_write_enable: false,
            z_func: SceneCompareFunc::Always,
            lighting_enable: true,
            color_vertex: false,
            stages: [stage0, stage1],
        };
        let quad = SceneDrawBatch {
            cluster: clu,
            node: None,
            view_idx: 0,
            world_mat: Mat3x4::IDENTITY,
            primitive: ScenePrimitive::TriangleList,
            cull_mode: SceneCullMode::None,
            material: mat,
            fog_ambient: CompiledFogAmbient {
                fog_enable: false,
                fog_mode: 0,
                fog_start: 1000.0,
                fog_end: 2000.0,
                fog_color_argb: 0,
                ambient_color_argb: 0xFF0A_0A0A,
            },
            lights: Vec::new(),
            unlit_tint_rgba: None,
            geometry: SceneBatchGeometry::Dynamic {
                vertices: vec![
                    SceneVertex3D {
                        pos: [-2.0, 2.0, -2.0],
                        normal: [0.0, -1.0, 0.0],
                        color: 0xFFFF_FFFF,
                        specular: 0,
                        uv0: [0.0, 1.0],
                        uv1: [0.0, 1.0],
                    },
                    SceneVertex3D {
                        pos: [2.0, 2.0, -2.0],
                        normal: [0.0, -1.0, 0.0],
                        color: 0xFFFF_FFFF,
                        specular: 0,
                        uv0: [1.0, 1.0],
                        uv1: [1.0, 1.0],
                    },
                    SceneVertex3D {
                        pos: [2.0, 2.0, 2.0],
                        normal: [0.0, -1.0, 0.0],
                        color: 0xFFFF_FFFF,
                        specular: 0,
                        uv0: [1.0, 0.0],
                        uv1: [1.0, 0.0],
                    },
                    SceneVertex3D {
                        pos: [-2.0, 2.0, 2.0],
                        normal: [0.0, -1.0, 0.0],
                        color: 0xFFFF_FFFF,
                        specular: 0,
                        uv0: [0.0, 0.0],
                        uv1: [0.0, 0.0],
                    },
                ],
                indices: vec![0, 1, 2, 0, 2, 3],
            },
        };
        let compiled = CompiledSceneFrame {
            batches: vec![quad],
            sprites_2d: Vec::new(),
        };

        let mut render_center_green = |emissive_ov: Option<f32>, modern: bool| -> u8 {
            engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
            let mut params = FrameRenderParams::full_target(64, 64);
            params.fog_override_disabled = true;
            params.disable_shadows = true;
            params.emissive_gain_override = emissive_ov;
            if modern {
                engine.begin_forward_hemi_view(&crate::ForwardHemiViewDesc {
                    sky_ambient: [0.05, 0.05, 0.05, 1.0],
                    ground_ambient: [0.05, 0.05, 0.05, 1.0],
                    hemi_up: [0.0, 0.0, 1.0],
                    directional_lights: &[],
                    local_lights: &[],
                });
            }
            submitter
                .submit_compiled_frame(
                    &mut engine,
                    &mut assets,
                    &g,
                    &vis,
                    &compiled,
                    &params,
                    Some(&vfs),
                )
                .unwrap();
            if modern {
                engine.end_forward_hemi_view();
            }
            engine.present().unwrap();
            let mut rgba = vec![0u8; 64 * 64 * 4];
            engine
                .readback(
                    crate::ReadbackSource::Scene,
                    None,
                    &mut rgba,
                    64,
                    64,
                    64 * 4,
                    crate::ReadbackFormat::Rgba8,
                )
                .unwrap();
            rgba[(32 * 64 + 32) * 4 + 1]
        };

        let g_zero = render_center_green(Some(0.0), true);
        let g_night = render_center_green(Some(1.4), true);
        let g_default = render_center_green(None, true);
        let g_classic = render_center_green(Some(1.4), false);

        assert!(
            g_zero <= 5,
            "emissive_gain_override = Some(0.0) must clear PBR_MAP_EMISSIVE cleanly, got green={g_zero}"
        );
        assert!(
            g_night >= 150,
            "emissive_gain_override = Some(1.4) must illuminate sidecar emissive, got green={g_night}"
        );
        assert!(
            g_default >= 100,
            "emissive_gain_override = None must preserve default sidecar emissive, got green={g_default}"
        );
        assert!(
            g_classic <= 5,
            "Classic mode must bypass sidecar emissive completely, got green={g_classic}"
        );
    }
}
