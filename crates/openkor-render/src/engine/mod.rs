//! Core `wgpu` rendering engine supporting offscreen & windowed modes, D3D7 3D/2D parity,
//! snapshots, readback, 2D letterbox presentation, and `dev_menu` R8 overlays.

use std::collections::BTreeMap;
use std::num::NonZeroU64;

use crate::math::{
    PrepassPipelineKey, SamplerKey, ScenePipelineKey, camera_fwd_from_view,
    camera_world_pos_from_view,
};
use crate::pixels::convert_surface_to_rgba8;
use crate::shaders::{
    BLIT_UNIFORMS_SIZE, BlitColorMode, CLEAR_UNIFORMS_SIZE, CULL_UNIFORMS_SIZE,
    DEFAULT_BLOOM_INTENSITY, FRAME_UNIFORMS_SIZE, GTAO_UNIFORMS_SIZE, GlassRefractMode,
    MATERIAL_UNIFORMS_SIZE, PackedFrameUniforms, PackedMaterialUniforms,
    RESOLVE_POST_UNIFORMS_SIZE, SHADOW_PASS_UNIFORMS_SIZE, SHADOW_UNIFORMS_SIZE,
    SPOT_SHADOW_UNIFORMS_SIZE, SSR_UNIFORMS_SIZE, pack_blit_uniforms,
    pack_blit_uniforms_env_mip_downsample, pack_blit_uniforms_hdr_passthrough,
    pack_blit_uniforms_mode, pack_resolve_post_uniforms, pack_shadow_uniforms,
    pack_spot_shadow_uniforms,
};
use crate::shadows::CsmShadowUniforms;
use crate::spot_shadows::{SpotAtlasLayout, SpotShadowUniforms, compute_spot_atlas_layout};
use crate::types::{
    AdapterInfo, ClearFlags, DevRenderPassBypass, LightDesc, PassStoreStats, PixelFormat,
    ReflectionQuality, RenderConfig, RenderDebugTiles, RenderDebugView, RenderError,
    RenderResourceStats, ScissorRect, ShadowQuality, SideMirrorSlot, StageState, StaticBufferId,
    TextureId, WarmupOptions, resolve_auto_render_scale, sanitize_render_scale,
};

mod init;
mod pipeline;
mod profiler;
mod resources;
mod submit;
mod targets;

pub use profiler::{
    GpuFrameTelemetry, GpuPassSpan, GpuPassTiming, MAX_GPU_TIMELINE_SPANS, MAX_PROFILED_PASSES,
    PassTimingSample,
};

use init::{
    acquire_surface_frame, align_up_u64, create_instance, create_r8_atlas,
    instance_desc_for_display, request_adapter_and_device, select_present_mode,
    select_surface_config,
};
use pipeline::FramePipeline;
use profiler::PassProfiler;
use resources::create_tex_sampler_bg;
use targets::{AoTargets, BloomTargets, FrameTargets, FxaaTarget, PrepassTargets, SsrTargets};

const SCENE_HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Compact 32-bit Prepass normal/roughness/coverage format (Deviation DEV-041).
pub(crate) const PREPASS_NORMAL_ROUGH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const SCENE_LDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const SCENE_DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Hardware Reversed-Z far depth (`1.0` near, `0.0` far).
const REVERSED_Z_FAR: f32 = 0.0;
const MAX_STAGING_BYTES_PER_FLUSH: usize = 16 * 1024 * 1024;
const MAX_TEX_BIND_GROUPS: usize = 8192;

#[inline]
fn scaled_hdr_dims(scene_w: u32, scene_h: u32, render_scale: f32, max_dim: u32) -> (u32, u32) {
    let cap = max_dim.max(1);
    let max_side = scene_w.max(scene_h).max(1) as f32;
    let eff_scale = render_scale.min((cap as f32) / max_side);
    if (eff_scale - 1.0).abs() <= f32::EPSILON {
        return (scene_w.clamp(1, cap), scene_h.clamp(1, cap));
    }
    let w = ((scene_w as f32) * eff_scale).round() as u32;
    let h = ((scene_h as f32) * eff_scale).round() as u32;
    (w.clamp(1, cap), h.clamp(1, cap))
}

struct ActiveSurface {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    supports_mailbox: bool,
    paused: bool,
}

struct SplashSurface {
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    _texture: wgpu::Texture,
    _view: wgpu::TextureView,
    blit_bg: wgpu::BindGroup,
}

struct TextureSlot {
    generation: u32,
    entry: Option<GpuTexture>,
}

struct GpuTexture {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    mip_count: u32,
    has_color_key: bool,
    view_gen: u64,
    used_in_epoch: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum TexBindTarget {
    White,
    FlatNormal,
    Black,
    GrabbedScene(u64),
    User(TextureId, u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct TexBindGroupKey {
    t0: TexBindTarget,
    s0: SamplerKey,
    t1: TexBindTarget,
    s1: SamplerKey,
    t_pbr_normal: TexBindTarget,
    t_pbr_rm: TexBindTarget,
    t_pbr_emissive: TexBindTarget,
}

impl TexBindGroupKey {
    #[inline]
    const fn basic(t0: TexBindTarget, s0: SamplerKey, t1: TexBindTarget, s1: SamplerKey) -> Self {
        Self {
            t0,
            s0,
            t1,
            s1,
            t_pbr_normal: TexBindTarget::FlatNormal,
            t_pbr_rm: TexBindTarget::White,
            t_pbr_emissive: TexBindTarget::Black,
        }
    }
}

struct StaticBufferSlot {
    generation: u32,
    entry: Option<GpuStaticBuffer>,
}

struct GpuStaticBuffer {
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    vertex_count: u32,
    index_count: u32,
    used_in_epoch: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DrawGeometrySource {
    Staging {
        first_vertex: u32,
        vertex_count: u32,
        index_range: Option<(u32, u32)>,
    },
    Static {
        buffer: StaticBufferId,
        first_index: u32,
        index_count: u32,
    },
}

#[derive(Debug, Clone)]
enum PendingOp {
    ClearFull {
        flags: ClearFlags,
        color: [f32; 4],
        depth: f32,
    },
    ClearSubRect {
        flags: ClearFlags,
        scissor: ScissorRect,
        depth: f32,
        uniform_offset: u32,
    },
    CullClusteredView {
        cull_uniform_offset: u32,
    },
    BeginShadowCascade {
        layer: u8,
        clear: bool,
        pass_ub_off: u32,
    },
    BeginSpotShadowTile {
        viewport: [u32; 4],
        clear_tile: bool,
        pass_ub_off: u32,
    },
    DrawShadow {
        cutout: bool,
        cull_cw: bool,
        tex_bg_key: Option<TexBindGroupKey>,
        object_index: u32,
        instance_count: u32,
        geometry: DrawGeometrySource,
    },
    EndShadowCascade,
    EndSpotShadowTile,
    BeginEnvProbeFace {
        face: u8,
        clear: bool,
        clear_color: [f32; 4],
    },
    ClearEnvProbe {
        flags: ClearFlags,
        scissor: ScissorRect,
        uniform_offset: u32,
    },
    DrawEnvProbe {
        pipeline_key: ScenePipelineKey,
        tex_bg_key: TexBindGroupKey,
        viewport: ScissorRect,
        scissor: ScissorRect,
        min_depth: f32,
        max_depth: f32,
        frame_uniform_offset: u32,
        mat_uniform_offset: u32,
        object_index: u32,
        instance_count: u32,
        geometry: DrawGeometrySource,
    },
    EndEnvProbeFace,
    GenerateEnvProbeMips {
        face: u8,
    },
    BeginSideMirror {
        slot: SideMirrorSlot,
        clear: bool,
        clear_color: [f32; 4],
    },
    EndSideMirror,
    ResolveSideMirror {
        slot: SideMirrorSlot,
    },
    BeginPrepass {
        clear: bool,
    },
    DrawPrepass {
        pipeline_key: PrepassPipelineKey,
        tex_bg_key: TexBindGroupKey,
        viewport: ScissorRect,
        scissor: ScissorRect,
        min_depth: f32,
        max_depth: f32,
        frame_uniform_offset: u32,
        mat_uniform_offset: u32,
        object_index: u32,
        instance_count: u32,
        geometry: DrawGeometrySource,
    },
    EndPrepass,
    DepthResolve,
    ExecuteGtao,
    ExecuteSsr {
        ssr_index: u8,
        run_raymarch: bool,
        run_composite: bool,
    },
    BeginPostSsr1x,
    ClearPostSsr1x {
        flags: ClearFlags,
        scissor: ScissorRect,
        uniform_offset: u32,
    },
    DrawPostSsr1x {
        pipeline_key: ScenePipelineKey,
        tex_bg_key: TexBindGroupKey,
        viewport: ScissorRect,
        scissor: ScissorRect,
        min_depth: f32,
        max_depth: f32,
        frame_uniform_offset: u32,
        mat_uniform_offset: u32,
        object_index: u32,
        instance_count: u32,
        geometry: DrawGeometrySource,
    },
    DrawPostSsr1x2D {
        color_key: bool,
        tex_bg_key: TexBindGroupKey,
        viewport: ScissorRect,
        scissor: ScissorRect,
        uniform_offset: u32,
        first_vertex: u32,
        vertex_count: u32,
    },
    EndPostSsr1x,
    BeginCabMsaa {
        clear: bool,
    },
    ClearCabMsaa {
        flags: ClearFlags,
        scissor: ScissorRect,
        uniform_offset: u32,
    },
    DrawCabMsaa {
        pipeline_key: ScenePipelineKey,
        tex_bg_key: TexBindGroupKey,
        viewport: ScissorRect,
        scissor: ScissorRect,
        min_depth: f32,
        max_depth: f32,
        frame_uniform_offset: u32,
        mat_uniform_offset: u32,
        object_index: u32,
        instance_count: u32,
        geometry: DrawGeometrySource,
    },
    DrawCabMsaa2D {
        color_key: bool,
        tex_bg_key: TexBindGroupKey,
        viewport: ScissorRect,
        scissor: ScissorRect,
        uniform_offset: u32,
        first_vertex: u32,
        vertex_count: u32,
    },
    EndCabMsaa,
    DrawScene {
        pipeline_key: ScenePipelineKey,
        tex_bg_key: TexBindGroupKey,
        viewport: ScissorRect,
        scissor: ScissorRect,
        min_depth: f32,
        max_depth: f32,
        frame_uniform_offset: u32,
        mat_uniform_offset: u32,
        object_index: u32,
        instance_count: u32,
        geometry: DrawGeometrySource,
    },
    DrawHdr2D {
        color_key: bool,
        tex_bg_key: TexBindGroupKey,
        viewport: ScissorRect,
        scissor: ScissorRect,
        uniform_offset: u32,
        first_vertex: u32,
        vertex_count: u32,
    },
    ResolveHdrToLdr {
        discard_hdr: bool,
    },
    ClearLdr {
        color: [f32; 4],
    },
    DrawLdr2D {
        color_key: bool,
        tex_bg_key: TexBindGroupKey,
        viewport: ScissorRect,
        scissor: ScissorRect,
        uniform_offset: u32,
        first_vertex: u32,
        vertex_count: u32,
    },
    Present2D {
        letterbox: ScissorRect,
        uniform_offset: u32,
    },
    DrawOverlay {
        uniform_offset: u32,
        scissor: ScissorRect,
        first_vertex: u32,
        vertex_count: u32,
    },
    SnapshotScene,
    CaptureGlassRefraction {
        target: TextureId,
        uniform_offset: u32,
    },
}

struct ClusteredLightingState {
    view_matrix: [f32; 16],
    proj_matrix: [f32; 16],
    clip_remap: [f32; 4],
    cluster_view_rect: [f32; 4],
    near_z: f32,
    far_z: f32,
    sky_ambient: [f32; 4],
    ground_ambient: [f32; 4],
    hemi_up: [f32; 3],
    dir_lights: Vec<LightDesc>,
    local_lights: Vec<LightDesc>,
    dir_light_offset: u32,
    local_light_offset: u32,
    cluster_base_word: u32,
    staged: bool,
}

struct ForwardHemiLightingState {
    sky_ambient: [f32; 4],
    ground_ambient: [f32; 4],
    hemi_up: [f32; 3],
    dir_lights: Vec<LightDesc>,
    local_lights: Vec<LightDesc>,
    dir_light_offset: u32,
    local_light_offset: u32,
    staged: bool,
}

struct ActiveShadowCascade {
    layer: u8,
    light_view_proj: [f32; 16],
    staged: bool,
    needs_clear: bool,
}

struct ActiveSpotShadowTile {
    viewport: [u32; 4],
    light_view_proj: [f32; 16],
    staged: bool,
    needs_tile_clear: bool,
}

enum ActiveShadowPass {
    Csm(ActiveShadowCascade),
    Spot(ActiveSpotShadowTile),
}

struct ActiveEnvProbeFace {
    face: u8,
    clear_color: [f32; 4],
    staged: bool,
    needs_clear: bool,
}

struct ActiveSideMirror {
    slot: SideMirrorSlot,
    clear_color: [f32; 4],
    staged: bool,
    needs_clear: bool,
}

struct SideMirrorTarget {
    width: u32,
    height: u32,
    _hdr_tex: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    hdr_blit_bg: wgpu::BindGroup,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    resolved_tex_id: TextureId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveRenderPhase {
    Scene,
    Prepass { staged: bool, needs_clear: bool },
    PostSsr1x { staged: bool },
    CabMsaa { staged: bool, needs_clear: bool },
}

struct ActiveEnvProbe {
    _tex: wgpu::Texture,
    cube_view: wgpu::TextureView,
    mip_views: Vec<Vec<wgpu::TextureView>>,
    mip_blit_bgs: Vec<Vec<wgpu::BindGroup>>,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    resolution: u32,
    mip_count: u32,
}

struct EnvProbeTargets {
    _dummy_tex: wgpu::Texture,
    dummy_cube_view: wgpu::TextureView,
    active: Option<ActiveEnvProbe>,
}

impl EnvProbeTargets {
    fn sampling_view(&self) -> &wgpu::TextureView {
        match &self.active {
            Some(a) => &a.cube_view,
            None => &self.dummy_cube_view,
        }
    }

    fn dummy_view(&self) -> &wgpu::TextureView {
        &self.dummy_cube_view
    }

    fn active_resolution(&self) -> u32 {
        self.active.as_ref().map_or(0, |a| a.resolution)
    }

    fn env_mip_max(&self) -> f32 {
        self.active
            .as_ref()
            .map_or(0.0, |a| a.mip_count.saturating_sub(1) as f32)
    }
}

struct ShadowTargets {
    _dummy_tex: wgpu::Texture,
    dummy_view: wgpu::TextureView,
    active: Option<ActiveShadowArray>,
}

struct ActiveShadowArray {
    _tex: wgpu::Texture,
    array_view: wgpu::TextureView,
    layer_views: Vec<wgpu::TextureView>,
    resolution: u32,
    layers: u32,
}

struct ActiveSpotAtlas {
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
    layout: SpotAtlasLayout,
}

struct SpotShadowTargets {
    _dummy_tex: wgpu::Texture,
    dummy_view: wgpu::TextureView,
    active: Option<ActiveSpotAtlas>,
    atlas_needs_full_clear: bool,
    preview_bg: wgpu::BindGroup,
}

impl SpotShadowTargets {
    fn sampling_view(&self) -> &wgpu::TextureView {
        match &self.active {
            Some(a) => &a.view,
            None => &self.dummy_view,
        }
    }

    fn active_layout(&self) -> SpotAtlasLayout {
        self.active
            .as_ref()
            .map_or_else(SpotAtlasLayout::default, |a| a.layout)
    }
}

impl ShadowTargets {
    fn sampling_view(&self) -> &wgpu::TextureView {
        match &self.active {
            Some(a) => &a.array_view,
            None => &self.dummy_view,
        }
    }

    fn layer_view(&self, layer: u8) -> Option<(&wgpu::TextureView, u32)> {
        let a = self.active.as_ref()?;
        let view = a.layer_views.get(usize::from(layer))?;
        Some((view, a.resolution))
    }

    fn active_layers(&self) -> u32 {
        self.active.as_ref().map_or(0, |a| a.layers)
    }

    fn active_resolution(&self) -> u32 {
        self.active.as_ref().map_or(0, |a| a.resolution)
    }
}

enum ActiveLightingView {
    Clustered(ClusteredLightingState),
    ForwardHemi(ForwardHemiLightingState),
}

#[derive(Default)]
struct StagingArenas {
    scene_verts: Vec<u32>,
    scene_indices: Vec<u32>,
    ui_2d_verts: Vec<u32>,
    frame_uniforms: Vec<u32>,
    cull_uniforms: Vec<u32>,
    shadow_pass_uniforms: Vec<u32>,
    mat_uniforms: Vec<u32>,
    objects: Vec<u32>,
    lights: Vec<u32>,
    ui_2d_uniforms: Vec<u32>,
    clear_uniforms: Vec<u32>,
    blit_uniforms: Vec<u32>,
    overlay_uniforms: Vec<u32>,
    overlay_verts: Vec<u32>,
}

impl StagingArenas {
    fn clear(&mut self) {
        self.scene_verts.clear();
        self.scene_indices.clear();
        self.ui_2d_verts.clear();
        self.frame_uniforms.clear();
        self.cull_uniforms.clear();
        self.shadow_pass_uniforms.clear();
        self.mat_uniforms.clear();
        self.objects.clear();
        self.lights.clear();
        self.ui_2d_uniforms.clear();
        self.clear_uniforms.clear();
        self.blit_uniforms.clear();
        self.overlay_uniforms.clear();
        self.overlay_verts.clear();
    }

    fn approx_bytes(&self) -> usize {
        (self.scene_verts.len()
            + self.scene_indices.len()
            + self.ui_2d_verts.len()
            + self.frame_uniforms.len()
            + self.cull_uniforms.len()
            + self.shadow_pass_uniforms.len()
            + self.mat_uniforms.len()
            + self.objects.len()
            + self.lights.len()
            + self.ui_2d_uniforms.len()
            + self.clear_uniforms.len()
            + self.blit_uniforms.len()
            + self.overlay_uniforms.len()
            + self.overlay_verts.len())
            * 4
    }
}

struct GpuBuffers {
    scene_vb: Option<(wgpu::Buffer, usize)>,
    scene_ib: Option<(wgpu::Buffer, usize)>,
    ui_2d_vb: Option<(wgpu::Buffer, usize)>,
    frame_ub: Option<(wgpu::Buffer, usize)>,
    cull_ub: Option<(wgpu::Buffer, usize)>,
    lights_sb: Option<(wgpu::Buffer, usize)>,
    cluster_data_sb: wgpu::Buffer,
    cluster_data_capacity: u64,
    frame_bg: Option<wgpu::BindGroup>,
    env_probe_frame_bg: Option<wgpu::BindGroup>,
    prepass_frame_bg: Option<wgpu::BindGroup>,
    compute_bg: Option<wgpu::BindGroup>,
    objects_sb: Option<(wgpu::Buffer, usize)>,
    mat_ub: Option<(wgpu::Buffer, usize)>,
    obj_mat_bg: Option<wgpu::BindGroup>,
    shadow_pass_ub: Option<(wgpu::Buffer, usize, wgpu::BindGroup)>,
    shadow_obj_bg: Option<wgpu::BindGroup>,
    ui_2d_ub: Option<(wgpu::Buffer, usize, wgpu::BindGroup)>,
    clear_ub: Option<(wgpu::Buffer, usize, wgpu::BindGroup)>,
    blit_ub: Option<(wgpu::Buffer, usize, wgpu::BindGroup)>,
    overlay_ub: Option<(wgpu::Buffer, usize, wgpu::BindGroup)>,
    overlay_vb: Option<(wgpu::Buffer, usize)>,
    readback_staging: Option<(wgpu::Buffer, u64)>,
}

impl GpuBuffers {
    fn new(cluster_data_sb: wgpu::Buffer, cluster_data_capacity: u64) -> Self {
        Self {
            scene_vb: None,
            scene_ib: None,
            ui_2d_vb: None,
            frame_ub: None,
            cull_ub: None,
            lights_sb: None,
            cluster_data_sb,
            cluster_data_capacity,
            frame_bg: None,
            env_probe_frame_bg: None,
            prepass_frame_bg: None,
            compute_bg: None,
            objects_sb: None,
            mat_ub: None,
            obj_mat_bg: None,
            shadow_pass_ub: None,
            shadow_obj_bg: None,
            ui_2d_ub: None,
            clear_ub: None,
            blit_ub: None,
            overlay_ub: None,
            overlay_vb: None,
            readback_staging: None,
        }
    }
}

/// Pure-Rust `wgpu` + WGSL renderer backing Direct3D 7, 2D presentation, and `dev_menu` overlays.
pub struct RenderEngine {
    instance: wgpu::Instance,
    adapter: wgpu::Adapter,
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter_info: AdapterInfo,
    vsync: bool,
    frame_uniform_stride_words: usize,
    cull_uniform_stride_words: usize,
    shadow_pass_uniform_stride_words: usize,
    mat_uniform_stride_words: usize,
    small_uniform_stride_words: usize,

    surface: Option<ActiveSurface>,
    splash: Option<SplashSurface>,

    targets: FrameTargets,
    shadow_targets: ShadowTargets,
    spot_shadow_targets: SpotShadowTargets,
    env_probe_targets: EnvProbeTargets,
    side_mirror_targets: [Option<SideMirrorTarget>; 2],
    shadow_cmp_sampler: wgpu::Sampler,
    env_linear_sampler: wgpu::Sampler,
    shadow_ub: wgpu::Buffer,
    spot_shadow_ub: wgpu::Buffer,
    ssr_ub: wgpu::Buffer,
    gtao_ub: wgpu::Buffer,
    _dummy_ao_tex: wgpu::Texture,
    dummy_ao_view: wgpu::TextureView,
    _dummy_bloom_tex: wgpu::Texture,
    dummy_bloom_view: wgpu::TextureView,
    resolve_post_ub: wgpu::Buffer,
    resolve_post_ub_bg: wgpu::BindGroup,
    resolve_post_ub_stride: u32,
    resolve_post_tex_bg: wgpu::BindGroup,
    shadow_quality: ShadowQuality,
    reflection_quality: ReflectionQuality,
    bloom_enabled: bool,
    ao_enabled: bool,
    fxaa_enabled: bool,
    dev_pass_bypass: DevRenderPassBypass,
    atmospheric_fog_enabled: bool,
    active_shadow_pass: Option<ActiveShadowPass>,
    active_env_probe_face: Option<ActiveEnvProbeFace>,
    active_side_mirror: Option<ActiveSideMirror>,
    active_render_phase: ActiveRenderPhase,
    prepass_ready_this_frame: bool,
    ao_ready_this_frame: bool,
    pipeline: FramePipeline,
    profiler: PassProfiler,

    hdr_dirty: bool,
    _identity_blit_ub: wgpu::Buffer,
    identity_blit_bg: wgpu::BindGroup,
    identity_hdr_blit_offset: u32,
    identity_env_mip_blit_offset: u32,
    identity_linear_resolve_blit_offset: u32,
    identity_present_blit_offset: u32,
    identity_present_srgb_blit_offset: u32,
    last_present_acquire_ms: f32,
    msaa_color_valid: bool,
    depth_valid: bool,
    depth_1x_valid: bool,
    last_flush_stats: PassStoreStats,
    frame_accum_stats: PassStoreStats,
    frame_flush_count: u32,
    frame_staged_vertex_bytes: u64,
    last_frame_stats: PassStoreStats,
    last_frame_flush_count: u32,
    last_frame_staged_vertex_bytes: u64,
    next_view_gen: u64,

    readback_target: Option<(wgpu::Texture, wgpu::TextureView, u32, u32)>,

    white_view: wgpu::TextureView,
    flat_normal_view: wgpu::TextureView,
    black_view: wgpu::TextureView,

    fb_2d_tex: Option<(wgpu::Texture, wgpu::TextureView, u32, u32, wgpu::BindGroup)>,
    fb_2d_used_epoch: u64,

    overlay_atlas: (wgpu::Texture, wgpu::TextureView, wgpu::BindGroup),
    overlay_atlas_used_epoch: u64,

    blit_linear_sampler: wgpu::Sampler,
    overlay_sampler: wgpu::Sampler,

    // Caches & pools
    textures: Vec<TextureSlot>,
    static_buffers: Vec<StaticBufferSlot>,
    samplers: BTreeMap<SamplerKey, wgpu::Sampler>,
    tex_bind_groups: BTreeMap<TexBindGroupKey, wgpu::BindGroup>,

    // Temporal, clustered lighting & FrameUniforms deduplication state
    frame_index: u32,
    prev_view_proj: [f32; 16],
    curr_view_proj: [f32; 16],
    curr_view: [f32; 16],
    curr_proj_rev: [f32; 16],
    curr_cam_world_pos: [f32; 3],
    curr_cam_fwd: [f32; 3],
    prev_cam_world_pos: [f32; 3],
    prev_cam_fwd: [f32; 3],
    has_prev_camera_pose: bool,
    primary_view_proj_latched: bool,
    curr_ssr_fog_params: [f32; 4],
    curr_ssr_fog_from_wet: bool,
    last_frame_uniform: Option<(PackedFrameUniforms, u32)>,
    last_mat_uniform: Option<(PackedMaterialUniforms, u32)>,
    render_debug_tiles: RenderDebugTiles,
    magenta_clear_mode: bool,
    surface_wetness: f32,
    rain_intensity: f32,
    frame_time_secs: f32,
    active_lighting_view: Option<ActiveLightingView>,
    clustered_view_slots: usize,

    // Deferred per-flush command batching
    submit_epoch: u64,
    total_staged_vertex_bytes: u64,
    pending_ops: Vec<PendingOp>,
    staging: StagingArenas,
    buffers: GpuBuffers,
}

impl RenderEngine {
    /// Creates an offscreen renderer with no window surface (ideal for headless GPU tests).
    pub fn new_offscreen(config: RenderConfig) -> Result<Self, RenderError> {
        let instance = create_instance(wgpu::InstanceDescriptor::new_without_display_handle());
        let (adapter, device, queue, adapter_info) =
            request_adapter_and_device(&instance, None, config.force_fallback_adapter)?;
        Self::init_common(instance, adapter, device, queue, adapter_info, None, config)
    }

    /// Creates a windowed renderer bound to a safe `wgpu::SurfaceTarget<'static>`.
    ///
    /// Pass `display` (e.g. `winit`'s `OwnedDisplayHandle`, never a cloned `Arc<Window>`) when
    /// available so Linux Wayland and Android Vulkan backends receive the platform display handle.
    pub fn new_with_surface<D>(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        display: Option<D>,
        config: RenderConfig,
    ) -> Result<Self, RenderError>
    where
        D: wgpu::rwh::HasDisplayHandle + core::fmt::Debug + Send + Sync + 'static,
    {
        let instance = create_instance(instance_desc_for_display(display));
        let surface = instance
            .create_surface(target)
            .map_err(|e| RenderError::SurfaceCreation(e.to_string()))?;
        let (adapter, device, queue, adapter_info) =
            request_adapter_and_device(&instance, Some(&surface), config.force_fallback_adapter)?;
        let paused = config.width == 0 || config.height == 0;
        let clamped_w = config.width.clamp(1, adapter_info.max_texture_dimension_2d);
        let clamped_h = config
            .height
            .clamp(1, adapter_info.max_texture_dimension_2d);
        let (surf_cfg, supports_mailbox) =
            select_surface_config(&surface, &adapter, clamped_w, clamped_h, config.vsync)?;
        if !paused {
            surface.configure(&device, &surf_cfg);
        }
        let active = ActiveSurface {
            surface,
            config: surf_cfg,
            supports_mailbox,
            paused,
        };
        Self::init_common(
            instance,
            adapter,
            device,
            queue,
            adapter_info,
            Some(active),
            config,
        )
    }

    /// Creates a renderer warmed on a startup splash surface (with `surface = None` so the main
    /// window can later attach via [`Self::resume_surface`] without re-creating the GPU device).
    #[allow(clippy::too_many_arguments)]
    pub fn new_for_splash<D>(
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        display: Option<D>,
        surface_size: (u32, u32),
        width: u32,
        height: u32,
        pixels: &[u8],
        src_pitch: usize,
        format: PixelFormat,
        force_fallback_adapter: bool,
    ) -> Result<Self, RenderError>
    where
        D: wgpu::rwh::HasDisplayHandle + core::fmt::Debug + Send + Sync + 'static,
    {
        let instance = create_instance(instance_desc_for_display(display));
        let surface = instance
            .create_surface(target)
            .map_err(|e| RenderError::SurfaceCreation(e.to_string()))?;
        let (adapter, device, queue, adapter_info) =
            request_adapter_and_device(&instance, Some(&surface), force_fallback_adapter)?;
        let cfg = RenderConfig {
            width: width.max(1),
            height: height.max(1),
            force_fallback_adapter,
            vsync: true,
            msaa_samples: 1,
            render_scale: 1.0,
            auto_render_scale: false,
        };
        let mut engine =
            Self::init_common(instance, adapter, device, queue, adapter_info, None, cfg)?;
        let splash = engine.build_splash_surface(
            surface,
            surface_size,
            width,
            height,
            pixels,
            src_pitch,
            format,
        )?;
        engine.splash = Some(splash);
        engine.redraw_splash_surface(None)?;
        Ok(engine)
    }

    fn init_common(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        adapter_info: AdapterInfo,
        surface: Option<ActiveSurface>,
        config: RenderConfig,
    ) -> Result<Self, RenderError> {
        let max_dim = adapter_info.max_texture_dimension_2d.max(1);
        let scene_width = config.width.clamp(1, max_dim);
        let scene_height = config.height.clamp(1, max_dim);
        let render_scale = sanitize_render_scale(config.render_scale);
        let msaa_samples = adapter_info.resolve_msaa_samples(config.msaa_samples);

        let min_align = u64::from(device.limits().min_uniform_buffer_offset_alignment).max(256);
        let frame_uniform_stride_words =
            (align_up_u64(FRAME_UNIFORMS_SIZE, min_align) / 4) as usize;
        let cull_uniform_stride_words = (align_up_u64(CULL_UNIFORMS_SIZE, min_align) / 4) as usize;
        let shadow_pass_uniform_stride_words =
            (align_up_u64(SHADOW_PASS_UNIFORMS_SIZE, min_align) / 4) as usize;
        let mat_uniform_stride_words =
            (align_up_u64(MATERIAL_UNIFORMS_SIZE, min_align) / 4) as usize;
        let small_uniform_stride_words =
            (align_up_u64(CLEAR_UNIFORMS_SIZE, min_align) / 4) as usize;

        // 1x1 placeholder fallback textures for unbound texture and PBR sidecar slots
        let create_1x1_rgba8 = |label: &str, pixel: [u8; 4]| -> wgpu::TextureView {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SCENE_LDR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &pixel,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4),
                    rows_per_image: Some(1),
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
            tex.create_view(&wgpu::TextureViewDescriptor::default())
        };
        let white_view = create_1x1_rgba8("openkor-white-1x1", [255, 255, 255, 255]);
        let flat_normal_view = create_1x1_rgba8("openkor-flat-normal-1x1", [128, 128, 255, 255]);
        let black_view = create_1x1_rgba8("openkor-black-1x1", [0, 0, 0, 255]);

        let pipeline = FramePipeline::new(
            &device,
            msaa_samples,
            adapter_info.supports_depth_clip_control,
        );
        let shadow_cmp_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("openkor-shadow-cmp-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let env_linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("openkor-env-linear-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });
        let env_probe_targets = create_dummy_env_probe_targets(&device, &queue);
        let shadow_ub = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("openkor-csm-shadow-ub"),
            size: SHADOW_UNIFORMS_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let default_shadow_words = pack_shadow_uniforms(&CsmShadowUniforms::default());
        queue.write_buffer(&shadow_ub, 0, bytemuck::cast_slice(&default_shadow_words));
        let shadow_targets = create_dummy_shadow_targets(&device, &queue);
        let spot_shadow_ub = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("openkor-spot-shadow-ub"),
            size: SPOT_SHADOW_UNIFORMS_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let ssr_ub = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("openkor-ssr-ub"),
            size: SSR_UNIFORMS_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let default_spot_words = pack_spot_shadow_uniforms(&SpotShadowUniforms::default());
        queue.write_buffer(
            &spot_shadow_ub,
            0,
            bytemuck::cast_slice(&default_spot_words),
        );
        let spot_shadow_targets = create_dummy_spot_shadow_targets(
            &device,
            &queue,
            &pipeline.spot_atlas_preview_bgl,
            &spot_shadow_ub,
        );
        let blit_linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("openkor-blit-linear"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let targets = FrameTargets::new(
            &device,
            &pipeline.blit_tex_bgl,
            &blit_linear_sampler,
            scene_width,
            scene_height,
            render_scale,
            config.auto_render_scale,
            msaa_samples,
            max_dim,
        );
        let profiler = PassProfiler::new(&device, &queue, adapter_info.supports_timestamp_query);

        // Placeholder 1-word cluster_data SSBO for Phase 3 clustered light culling
        let cluster_data_sb = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("openkor-cluster-data-sb"),
            size: 16,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        queue.write_buffer(&cluster_data_sb, 0, &[0u8; 16]);

        let identity_hdr_blit_offset = (small_uniform_stride_words * 4) as u32;
        let identity_env_mip_blit_offset = identity_hdr_blit_offset * 2;
        let identity_linear_resolve_blit_offset = identity_hdr_blit_offset * 3;
        let identity_present_blit_offset = identity_hdr_blit_offset * 4;
        let identity_present_srgb_blit_offset = identity_hdr_blit_offset * 5;
        let identity_blit_ub = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("openkor-identity-blit-ub"),
            size: u64::from(identity_hdr_blit_offset) * 6,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let id_resolve_words = pack_blit_uniforms_mode(
            [0.0, 0.0, 1.0, 1.0],
            false,
            BlitColorMode::ResolveLinearToSrgb,
            GlassRefractMode::Off,
        );
        queue.write_buffer(
            &identity_blit_ub,
            0,
            bytemuck::cast_slice(&id_resolve_words),
        );
        let id_hdr_words = pack_blit_uniforms_hdr_passthrough();
        queue.write_buffer(
            &identity_blit_ub,
            u64::from(identity_hdr_blit_offset),
            bytemuck::cast_slice(&id_hdr_words),
        );
        let id_env_mip_words = pack_blit_uniforms_env_mip_downsample();
        queue.write_buffer(
            &identity_blit_ub,
            u64::from(identity_env_mip_blit_offset),
            bytemuck::cast_slice(&id_env_mip_words),
        );
        let id_linear_resolve_words = pack_blit_uniforms_mode(
            [0.0, 0.0, 1.0, 1.0],
            true,
            BlitColorMode::ResolveLinearOnly,
            GlassRefractMode::Off,
        );
        queue.write_buffer(
            &identity_blit_ub,
            u64::from(identity_linear_resolve_blit_offset),
            bytemuck::cast_slice(&id_linear_resolve_words),
        );
        let id_present_words = pack_blit_uniforms([0.0, 0.0, 1.0, 1.0], true, false);
        queue.write_buffer(
            &identity_blit_ub,
            u64::from(identity_present_blit_offset),
            bytemuck::cast_slice(&id_present_words),
        );
        let id_present_srgb_words = pack_blit_uniforms([0.0, 0.0, 1.0, 1.0], true, true);
        queue.write_buffer(
            &identity_blit_ub,
            u64::from(identity_present_srgb_blit_offset),
            bytemuck::cast_slice(&id_present_srgb_words),
        );
        let identity_blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("openkor-identity-blit-bg"),
            layout: &pipeline.blit_uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &identity_blit_ub,
                    offset: 0,
                    size: NonZeroU64::new(BLIT_UNIFORMS_SIZE),
                }),
            }],
        });

        let gtao_ub = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("openkor-gtao-ub"),
            size: GTAO_UNIFORMS_SIZE,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let dummy_ao_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("openkor-dummy-ao-1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            dummy_ao_tex.as_image_copy(),
            &[255u8],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(1),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let dummy_ao_view = dummy_ao_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let dummy_bloom_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("openkor-dummy-bloom-1x1"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SCENE_HDR_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        queue.write_texture(
            dummy_bloom_tex.as_image_copy(),
            &[0u8; 8],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(8),
                rows_per_image: Some(1),
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
        let dummy_bloom_view = dummy_bloom_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // 5-slot aligned uniform buffer for Pass 9 `resolve_post.wgsl`:
        // slots 0..=3 are static pre-filled `(bloom × luma)` (zero per-frame writes on normal frames);
        // slot 4 is updated dynamically only when `RenderDebugView::Overexposure` is active.
        let resolve_post_ub_stride = (small_uniform_stride_words * 4) as u32;
        let resolve_post_ub = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("openkor-resolve-post-ub"),
            size: u64::from(resolve_post_ub_stride) * 5,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        for (slot, (bi, luma)) in [
            (0.0_f32, false),
            (DEFAULT_BLOOM_INTENSITY, false),
            (0.0_f32, true),
            (DEFAULT_BLOOM_INTENSITY, true),
        ]
        .into_iter()
        .enumerate()
        {
            let words = pack_resolve_post_uniforms(bi, luma);
            queue.write_buffer(
                &resolve_post_ub,
                u64::from(resolve_post_ub_stride) * (slot as u64),
                bytemuck::cast_slice(&words),
            );
        }
        let resolve_post_ub_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("openkor-resolve-post-ub-bg"),
            layout: &pipeline.resolve_post_uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &resolve_post_ub,
                    offset: 0,
                    size: NonZeroU64::new(RESOLVE_POST_UNIFORMS_SIZE),
                }),
            }],
        });
        let resolve_post_tex_bg = create_resolve_post_tex_bg(
            &device,
            &pipeline.resolve_post_tex_bgl,
            &targets.scene_hdr_view,
            &dummy_bloom_view,
            &blit_linear_sampler,
        );

        let overlay_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("openkor-overlay-nearest"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });
        let overlay_atlas = create_r8_atlas(
            &device,
            &queue,
            &pipeline.overlay_tex_bgl,
            &overlay_sampler,
            1,
            1,
            &[255u8],
        );

        let identity_mat = StageState::identity_matrix();
        let mut engine = Self {
            instance,
            adapter,
            device,
            queue,
            adapter_info,
            vsync: config.vsync,
            frame_uniform_stride_words,
            cull_uniform_stride_words,
            shadow_pass_uniform_stride_words,
            mat_uniform_stride_words,
            small_uniform_stride_words,
            surface,
            splash: None,
            targets,
            shadow_targets,
            spot_shadow_targets,
            env_probe_targets,
            side_mirror_targets: [None, None],
            shadow_cmp_sampler,
            env_linear_sampler,
            shadow_ub,
            spot_shadow_ub,
            ssr_ub,
            gtao_ub,
            _dummy_ao_tex: dummy_ao_tex,
            dummy_ao_view,
            _dummy_bloom_tex: dummy_bloom_tex,
            dummy_bloom_view,
            resolve_post_ub,
            resolve_post_ub_bg,
            resolve_post_ub_stride,
            resolve_post_tex_bg,
            shadow_quality: ShadowQuality::Off,
            reflection_quality: ReflectionQuality::Off,
            bloom_enabled: false,
            ao_enabled: false,
            fxaa_enabled: false,
            dev_pass_bypass: DevRenderPassBypass::default(),
            atmospheric_fog_enabled: false,
            active_shadow_pass: None,
            active_env_probe_face: None,
            active_side_mirror: None,
            active_render_phase: ActiveRenderPhase::Scene,
            prepass_ready_this_frame: false,
            ao_ready_this_frame: false,
            pipeline,
            profiler,
            hdr_dirty: false,
            _identity_blit_ub: identity_blit_ub,
            identity_blit_bg,
            identity_hdr_blit_offset,
            identity_env_mip_blit_offset,
            identity_linear_resolve_blit_offset,
            identity_present_blit_offset,
            identity_present_srgb_blit_offset,
            last_present_acquire_ms: 0.0,
            msaa_color_valid: true,
            depth_valid: true,
            depth_1x_valid: false,
            last_flush_stats: PassStoreStats::default(),
            frame_accum_stats: PassStoreStats::default(),
            frame_flush_count: 0,
            frame_staged_vertex_bytes: 0,
            last_frame_stats: PassStoreStats::default(),
            last_frame_flush_count: 0,
            last_frame_staged_vertex_bytes: 0,
            next_view_gen: 1,
            readback_target: None,
            white_view,
            flat_normal_view,
            black_view,
            fb_2d_tex: None,
            fb_2d_used_epoch: 0,
            overlay_atlas,
            overlay_atlas_used_epoch: 0,
            blit_linear_sampler,
            overlay_sampler,
            textures: Vec::new(),
            static_buffers: Vec::new(),
            samplers: BTreeMap::new(),
            tex_bind_groups: BTreeMap::new(),
            frame_index: 0,
            prev_view_proj: identity_mat,
            curr_view_proj: identity_mat,
            curr_view: identity_mat,
            curr_proj_rev: identity_mat,
            curr_cam_world_pos: [0.0, 0.0, 0.0],
            curr_cam_fwd: [0.0, 1.0, 0.0],
            prev_cam_world_pos: [0.0, 0.0, 0.0],
            prev_cam_fwd: [0.0, 1.0, 0.0],
            has_prev_camera_pose: false,
            primary_view_proj_latched: false,
            curr_ssr_fog_params: [0.0; 4],
            curr_ssr_fog_from_wet: false,
            last_frame_uniform: None,
            last_mat_uniform: None,
            render_debug_tiles: RenderDebugTiles::default(),
            magenta_clear_mode: false,
            surface_wetness: 0.0,
            rain_intensity: 0.0,
            frame_time_secs: 0.0,
            active_lighting_view: None,
            clustered_view_slots: 0,
            submit_epoch: 1,
            total_staged_vertex_bytes: 0,
            pending_ops: Vec::new(),
            staging: StagingArenas::default(),
            buffers: GpuBuffers::new(cluster_data_sb, 16),
        };

        // Ensure initial HDR, depth (Reversed-Z far `0.0`), and LDR targets start cleanly cleared
        // to opaque black with `hdr_dirty = false`.
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        engine.clear_ldr([0.0, 0.0, 0.0, 1.0]);
        engine.flush();
        Ok(engine)
    }

    /// Returns information about the active GPU adapter.
    pub fn adapter_info(&self) -> &AdapterInfo {
        &self.adapter_info
    }

    /// Returns current native scene render-target dimensions `(width, height)`.
    pub fn scene_size(&self) -> (u32, u32) {
        (self.targets.scene_width, self.targets.scene_height)
    }

    /// Returns current internal 3D HDR/depth target dimensions `(hdr_width, hdr_height)`.
    pub fn hdr_size(&self) -> (u32, u32) {
        (self.targets.hdr_width, self.targets.hdr_height)
    }

    /// Returns the active 3D internal render scale factor (`0.50..=1.50`).
    pub fn render_scale(&self) -> f32 {
        self.targets.render_scale
    }

    /// Returns the dimensions of the target currently receiving `draw_2d_quads*` calls:
    /// `hdr_size()` while `hdr_dirty` (in-world 2D before `resolve_hdr_to_ldr`), or
    /// `scene_size()` once resolved/cleared to `scene_ldr`.
    pub fn active_2d_target_size(&self) -> (u32, u32) {
        if self.hdr_dirty {
            self.hdr_size()
        } else {
            self.scene_size()
        }
    }

    /// Returns whether HiDPI automatic 3D internal render scaling is currently enabled.
    pub fn auto_render_scale(&self) -> bool {
        self.targets.auto_render_scale
    }

    /// Enables or disables HiDPI-aware automatic 3D internal render scaling. When enabled,
    /// immediately resolves the effective scale from `scene_size()` via
    /// [`resolve_auto_render_scale`] and updates HDR targets if dimensions change. Returns the
    /// active effective 3D render scale.
    pub fn set_auto_render_scale(&mut self, auto: bool) -> f32 {
        self.targets.auto_render_scale = auto;
        if auto {
            let resolved =
                resolve_auto_render_scale(self.targets.scene_width, self.targets.scene_height);
            self.apply_effective_render_scale(resolved)
        } else {
            self.targets.render_scale
        }
    }

    /// Updates the decoupled 3D internal render scale (`0.50..=1.50`, non-finite -> `1.0`),
    /// disabling automatic HiDPI scaling and reallocating ONLY HDR/MSAA/depth targets and
    /// `scene_hdr_blit_bg` when scaled dimensions change while leaving `scene_ldr`, `GrabbedScene`,
    /// textures, static slabs, and pipelines intact. Returns the sanitized effective scale.
    pub fn set_render_scale(&mut self, scale: f32) -> f32 {
        self.targets.auto_render_scale = false;
        let clamped = sanitize_render_scale(scale);
        self.apply_effective_render_scale(clamped)
    }

    fn apply_effective_render_scale(&mut self, clamped: f32) -> f32 {
        let max_dim = self.adapter_info.max_texture_dimension_2d.max(1);
        let (new_w, new_h) = scaled_hdr_dims(
            self.targets.scene_width,
            self.targets.scene_height,
            clamped,
            max_dim,
        );
        if new_w != self.targets.hdr_width || new_h != self.targets.hdr_height {
            self.active_env_probe_face = None;
            self.active_side_mirror = None;
            self.active_render_phase = ActiveRenderPhase::Scene;
            self.prepass_ready_this_frame = false;
            self.ao_ready_this_frame = false;
            self.has_prev_camera_pose = false;
            self.flush();
            self.targets.update_render_scale(
                &self.device,
                &self.pipeline.blit_tex_bgl,
                &self.blit_linear_sampler,
                clamped,
                max_dim,
            );
            self.sync_desktop_and_post_targets();
            if self.targets.bloom.is_none() {
                self.rebuild_resolve_post_tex_bg();
            }
            self.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
            self.flush();
            self.hdr_dirty = false;
        } else {
            self.targets.render_scale = clamped;
        }
        self.targets.render_scale
    }

    /// Returns the active effective scene MSAA sample count (`1`, `2`, or `4`).
    pub fn msaa_samples(&self) -> u32 {
        self.targets.msaa_samples
    }

    /// Returns the active Cascaded Shadow Map quality preset.
    #[must_use]
    pub const fn shadow_quality(&self) -> ShadowQuality {
        self.shadow_quality
    }

    /// Returns the active clamped per-cascade CSM depth resolution (`0` when `ShadowQuality::Off`).
    #[must_use]
    pub fn effective_shadow_resolution(&self) -> u32 {
        self.shadow_targets.active_resolution()
    }

    /// Returns the active clamped spotlight shadow atlas layout (`max_slots == 0` when `Off`).
    #[must_use]
    pub fn effective_spot_atlas_layout(&self) -> SpotAtlasLayout {
        self.spot_shadow_targets.active_layout()
    }

    /// Marks the spotlight shadow atlas for a full `LoadOp::Clear(1.0)` on the next spot shadow
    /// pass (flushing any pending spot-shadow ops first so earlier frames are never corrupted).
    pub fn invalidate_spot_shadow_atlas(&mut self) {
        self.end_active_shadow_pass();
        if self.pending_ops.iter().any(|op| {
            matches!(
                op,
                PendingOp::BeginSpotShadowTile { .. } | PendingOp::EndSpotShadowTile
            )
        }) {
            self.flush_internal(false);
        }
        self.spot_shadow_targets.atlas_needs_full_clear = true;
    }

    /// Updates the Cascaded & Spotlight Shadow Map quality preset, reallocating both the
    /// `Depth32Float` `Texture2DArray` CSM target and `texture_depth_2d` spotlight shadow atlas
    /// (clamped to `max_texture_dimension_2d`) and invalidating `@group(0)` `frame_bg` without
    /// touching `scene_hdr`, `scene_ldr`, or MSAA pipelines.
    pub fn set_shadow_quality(&mut self, quality: ShadowQuality) {
        let max_dim = self.adapter_info.max_texture_dimension_2d.max(1);
        let req_layers = quality.cascade_count();
        let req_res = quality.resolution().min(max_dim);
        let req_spot = compute_spot_atlas_layout(quality, max_dim);
        if self.shadow_quality == quality
            && self.shadow_targets.active_layers() == req_layers
            && self.shadow_targets.active_resolution() == req_res
            && self.spot_shadow_targets.active_layout() == req_spot
        {
            return;
        }
        self.active_shadow_pass = None;
        self.active_env_probe_face = None;
        self.active_side_mirror = None;
        self.flush();
        self.shadow_quality = quality;
        if req_layers == 0 || req_res == 0 {
            self.shadow_targets.active = None;
            let default_words = pack_shadow_uniforms(&CsmShadowUniforms::default());
            self.queue
                .write_buffer(&self.shadow_ub, 0, bytemuck::cast_slice(&default_words));
        } else {
            self.shadow_targets.active = Some(create_active_shadow_array(
                &self.device,
                &self.queue,
                req_res,
                req_layers,
            ));
        }
        if !req_spot.is_enabled() {
            self.spot_shadow_targets.active = None;
        } else {
            self.spot_shadow_targets.active = Some(create_active_spot_atlas(
                &self.device,
                &self.queue,
                req_spot,
            ));
        }
        self.spot_shadow_targets.atlas_needs_full_clear = false;
        let default_spot = pack_spot_shadow_uniforms(&SpotShadowUniforms::default());
        self.queue
            .write_buffer(&self.spot_shadow_ub, 0, bytemuck::cast_slice(&default_spot));
        self.spot_shadow_targets.preview_bg = create_spot_atlas_preview_bg(
            &self.device,
            &self.pipeline.spot_atlas_preview_bgl,
            &self.spot_shadow_ub,
            self.spot_shadow_targets.sampling_view(),
        );
        self.buffers.frame_bg = None;
        self.buffers.env_probe_frame_bg = None;
    }

    /// Returns the active dynamic environment cubemap / wet-road reflection quality preset.
    #[must_use]
    pub const fn reflection_quality(&self) -> ReflectionQuality {
        self.reflection_quality
    }

    /// Returns the active per-face resolution of the dynamic `EnvProbe` cubemap (`0` when `Off`).
    #[must_use]
    pub fn env_probe_resolution(&self) -> u32 {
        self.env_probe_targets.active_resolution()
    }

    /// Returns `true` when optional Desktop Screen-Space Reflections are active
    /// (`!cfg!(target_os = "android")` and `ReflectionQuality::High | Ultra`).
    #[inline]
    #[must_use]
    pub const fn desktop_ssr_active(&self) -> bool {
        !cfg!(target_os = "android") && self.reflection_quality.ssr_scale_divisor().is_some()
    }

    /// Returns `true` when optional Desktop GTAO is active (`!cfg!(target_os = "android") && ao_enabled`).
    #[inline]
    #[must_use]
    pub const fn desktop_ao_active(&self) -> bool {
        !cfg!(target_os = "android") && self.ao_enabled
    }

    /// Returns `true` when Desktop Pass 3 Prepass + Depth Resolve are required (`SSR || AO`).
    #[inline]
    #[must_use]
    pub const fn desktop_prepass_active(&self) -> bool {
        self.desktop_ssr_active() || self.desktop_ao_active()
    }

    /// Returns `true` when energy-conserving multi-mip HDR Bloom is enabled.
    #[inline]
    #[must_use]
    pub const fn bloom_enabled(&self) -> bool {
        self.bloom_enabled
    }

    /// Returns `true` when Desktop GTAO ambient occlusion is enabled.
    #[inline]
    #[must_use]
    pub const fn ao_enabled(&self) -> bool {
        self.ao_enabled
    }

    /// Returns `true` when 3D-only FXAA fallback is enabled (activates automatically at `msaa == 1`).
    #[inline]
    #[must_use]
    pub const fn fxaa_enabled(&self) -> bool {
        self.fxaa_enabled
    }

    /// Returns `true` when 3D-only FXAA executes on the current frame (`fxaa_enabled && msaa == 1 && debug == Off && !magenta_clear_mode`).
    #[inline]
    #[must_use]
    pub const fn fxaa_active(&self) -> bool {
        self.fxaa_enabled
            && self.targets.msaa_samples == 1
            && self.render_debug_tiles.is_empty()
            && !self.magenta_clear_mode
    }

    /// Enables or disables `--magenta` diagnostic clear mode (default `false`). When enabled,
    /// main HDR/LDR color clears use `#FF00FF` (never touching `EnvProbe`, `SideMirror`, or
    /// `CabMsaa`) and Bloom + FXAA are suppressed so undrawn pixels resolve without bleed.
    pub fn set_magenta_clear_mode(&mut self, enabled: bool) {
        self.magenta_clear_mode = enabled;
    }

    /// Returns `true` when `--magenta` diagnostic clear mode is active.
    #[inline]
    #[must_use]
    pub const fn magenta_clear_mode(&self) -> bool {
        self.magenta_clear_mode
    }

    /// Sets transient developer A/B pass-bypass switches without freeing or reallocating user
    /// render targets.
    pub fn set_dev_pass_bypass(&mut self, bypass: DevRenderPassBypass) {
        self.dev_pass_bypass = bypass;
    }

    /// Returns the active transient developer A/B pass-bypass switches.
    #[inline]
    #[must_use]
    pub const fn dev_pass_bypass(&self) -> DevRenderPassBypass {
        self.dev_pass_bypass
    }

    /// Effective Desktop SSR execution predicate honoring transient `DevRenderPassBypass`.
    #[inline]
    #[must_use]
    pub const fn effective_ssr_active(&self) -> bool {
        self.desktop_ssr_active() && !self.dev_pass_bypass.disable_ssr
    }

    /// Effective Desktop GTAO execution predicate honoring transient `DevRenderPassBypass`.
    #[inline]
    #[must_use]
    pub const fn effective_ao_active(&self) -> bool {
        self.desktop_ao_active() && !self.dev_pass_bypass.disable_gtao
    }

    /// Effective Desktop Prepass execution predicate (`effective_ssr || effective_ao`).
    #[inline]
    #[must_use]
    pub const fn effective_prepass_active(&self) -> bool {
        self.effective_ssr_active() || self.effective_ao_active()
    }

    /// Per-frame Desktop SSR execution predicate: skips the Pass 6–8 `PostSsr1x`/`CabMsaa` split
    /// on dry frames (`wetness <= 0.001` outside `Normals`/`SSRConfidence`) without freeing SSR
    /// render targets, keeping dry driving on one unbroken MSAA `ScenePass`.
    #[inline]
    #[must_use]
    pub const fn effective_ssr_frame_active(&self) -> bool {
        self.effective_ssr_active()
            && ((self.surface_wetness > 0.001 && self.render_debug_tiles.any_normal_ssr_tile())
                || self.render_debug_tiles.contains(RenderDebugView::Normals)
                || self
                    .render_debug_tiles
                    .contains(RenderDebugView::SSRConfidence))
    }

    /// Per-frame Desktop Prepass execution predicate (`effective_ssr_frame || effective_ao`).
    #[inline]
    #[must_use]
    pub const fn effective_prepass_frame_active(&self) -> bool {
        self.effective_ssr_frame_active() || self.effective_ao_active()
    }

    /// Clears prepass/AO readiness and invalidates SSR temporal history on dry frames without
    /// closing the unbroken MSAA `ScenePass` or enqueuing `PendingOp::ExecuteSsr`.
    pub fn finish_prepass_frame_without_ssr(&mut self) {
        self.prepass_ready_this_frame = false;
        self.ao_ready_this_frame = false;
        if let Some(ssr) = self.targets.ssr.as_mut() {
            ssr.ssr_history_valid = false;
        }
    }

    /// Returns the measured swapchain `acquire_surface_frame()` blocking duration in milliseconds
    /// from the most recent [`Self::present`] call (`0.0` in offscreen/paused mode).
    #[inline]
    #[must_use]
    pub const fn last_present_acquire_ms(&self) -> f32 {
        self.last_present_acquire_ms
    }

    /// Effective HDR Bloom blur execution predicate honoring transient `DevRenderPassBypass`,
    /// debug views, and `--magenta` diagnostic clear mode.
    #[inline]
    #[must_use]
    pub const fn effective_bloom_active(&self) -> bool {
        self.bloom_enabled
            && !self.dev_pass_bypass.disable_bloom
            && self.render_debug_tiles.is_empty()
            && !self.magenta_clear_mode
    }

    /// Pass-5 `POST_FLAG_BLOOM_ACTIVE` emissive-gain predicate: stays active when `Overexposure`
    /// is present in `render_debug_tiles` so HDR emissives (`> 1.0`) remain visible in the
    /// pre-tonemap overexposure heatmap even while Pass 8/9 Bloom blur is disabled.
    #[inline]
    #[must_use]
    pub const fn effective_bloom_emissive_gain_active(&self) -> bool {
        self.bloom_enabled
            && !self.dev_pass_bypass.disable_bloom
            && !self.magenta_clear_mode
            && (self.render_debug_tiles.is_empty()
                || self
                    .render_debug_tiles
                    .contains(RenderDebugView::Overexposure))
    }

    /// Effective 3D-only FXAA execution predicate honoring transient `DevRenderPassBypass`.
    #[inline]
    #[must_use]
    pub const fn effective_fxaa_active(&self) -> bool {
        self.fxaa_active() && !self.dev_pass_bypass.disable_fxaa
    }

    /// Returns `true` when lazy Desktop Prepass targets are currently allocated.
    #[inline]
    #[must_use]
    pub fn has_prepass_targets(&self) -> bool {
        self.targets.prepass.is_some()
    }

    /// Returns `true` when lazy Desktop GTAO targets are currently allocated.
    #[inline]
    #[must_use]
    pub fn has_ao_targets(&self) -> bool {
        self.targets.ao.is_some()
    }

    /// Returns `true` when lazy Desktop SSR targets are currently allocated.
    #[inline]
    #[must_use]
    pub fn has_ssr_targets(&self) -> bool {
        self.targets.ssr.is_some()
    }

    /// Returns `true` when Desktop SSR temporal ping-pong history is currently valid.
    #[inline]
    #[must_use]
    pub fn ssr_history_valid(&self) -> bool {
        self.targets
            .ssr
            .as_ref()
            .is_some_and(|s| s.ssr_history_valid)
    }

    /// Returns `true` when lazy HDR Bloom pyramid targets are currently allocated.
    #[inline]
    #[must_use]
    pub fn has_bloom_targets(&self) -> bool {
        self.targets.bloom.is_some()
    }

    /// Returns `true` when the lazy 3D-only FXAA intermediate LDR target is currently allocated.
    #[inline]
    #[must_use]
    pub fn has_fxaa_target(&self) -> bool {
        self.targets.fxaa.is_some()
    }

    /// Enables or disables energy-conserving multi-mip HDR Bloom (all 4 OSes; lazy VRAM).
    pub fn set_bloom_enabled(&mut self, enabled: bool) {
        if self.bloom_enabled == enabled && (enabled == self.targets.bloom.is_some()) {
            return;
        }
        self.flush();
        self.bloom_enabled = enabled;
        self.sync_bloom_targets();
    }

    /// Enables or disables Desktop Prepass-fed GTAO (auto-inactive on Android; lazy VRAM).
    pub fn set_ao_enabled(&mut self, enabled: bool) {
        let effective = !cfg!(target_os = "android") && enabled;
        let curr_eff = self.desktop_ao_active();
        if self.ao_enabled == effective && curr_eff == self.targets.ao.is_some() {
            return;
        }
        self.active_env_probe_face = None;
        self.active_side_mirror = None;
        self.active_render_phase = ActiveRenderPhase::Scene;
        self.prepass_ready_this_frame = false;
        self.ao_ready_this_frame = false;
        self.flush();
        self.ao_enabled = effective;
        self.sync_desktop_and_post_targets();
    }

    /// Enables or disables the 3D-only FXAA fallback when `msaa == 1` (all 4 OSes; lazy VRAM).
    pub fn set_fxaa_enabled(&mut self, enabled: bool) {
        if self.fxaa_enabled == enabled {
            if !enabled && self.targets.fxaa.is_some() {
                self.flush();
                self.targets.fxaa = None;
            }
            return;
        }
        self.flush();
        self.fxaa_enabled = enabled;
        if !enabled || self.targets.msaa_samples > 1 {
            self.targets.fxaa = None;
        }
    }

    /// Enables or disables per-pixel atmospheric height/horizon fog and optical windshield
    /// raindrop shading (`POST_FLAG_ATMOS_FOG`; zero extra VRAM/passes; all 4 OSes).
    pub fn set_atmospheric_fog_enabled(&mut self, enabled: bool) {
        if self.atmospheric_fog_enabled == enabled {
            return;
        }
        self.flush();
        self.atmospheric_fog_enabled = enabled;
        self.last_frame_uniform = None;
    }

    /// Returns whether per-pixel atmospheric height/horizon fog is enabled.
    #[inline]
    #[must_use]
    pub const fn atmospheric_fog_enabled(&self) -> bool {
        self.atmospheric_fog_enabled
    }

    /// Returns the active SSR target dimensions `(ssr_width, ssr_height)` when allocated.
    #[inline]
    #[must_use]
    pub fn ssr_size(&self) -> Option<(u32, u32)> {
        self.targets
            .ssr
            .as_ref()
            .map(|s| (s.ssr_width, s.ssr_height))
    }

    pub(super) fn rebuild_resolve_post_tex_bg(&mut self) {
        let bloom_view = self
            .targets
            .bloom
            .as_ref()
            .map_or(&self.dummy_bloom_view, |b| &b.mip_views[0]);
        self.resolve_post_tex_bg = create_resolve_post_tex_bg(
            &self.device,
            &self.pipeline.resolve_post_tex_bgl,
            &self.targets.scene_hdr_view,
            bloom_view,
            &self.blit_linear_sampler,
        );
    }

    pub(super) fn sync_bloom_targets(&mut self) {
        if !self.bloom_enabled {
            if self.targets.bloom.take().is_some() {
                self.rebuild_resolve_post_tex_bg();
            }
            return;
        }
        let hdr_w = self.targets.hdr_width;
        let hdr_h = self.targets.hdr_height;
        if self
            .targets
            .bloom
            .as_ref()
            .is_some_and(|b| b.matches(hdr_w, hdr_h))
        {
            return;
        }
        self.targets.bloom = Some(BloomTargets::new(
            &self.device,
            &self.queue,
            hdr_w,
            hdr_h,
            &self.targets.scene_hdr_view,
            &self.pipeline.blit_tex_bgl,
            &self.blit_linear_sampler,
        ));
        self.rebuild_resolve_post_tex_bg();
    }

    pub(super) fn ensure_fxaa_target(&mut self) {
        let sw = self.targets.scene_width;
        let sh = self.targets.scene_height;
        if self
            .targets
            .fxaa
            .as_ref()
            .is_some_and(|f| f.matches(sw, sh))
        {
            return;
        }
        self.targets.fxaa = Some(FxaaTarget::new(
            &self.device,
            sw,
            sh,
            &self.pipeline.blit_tex_bgl,
            &self.blit_linear_sampler,
        ));
    }

    /// Lazily ensures or drops Desktop Prepass, GTAO, SSR, and Bloom targets consistently.
    pub(super) fn sync_desktop_and_post_targets(&mut self) {
        let hdr_w = self.targets.hdr_width;
        let hdr_h = self.targets.hdr_height;
        let msaa = self.targets.msaa_samples;

        // 1. PrepassTargets (`normal_rough`, `scene_depth_1x`) shared by GTAO & SSR.
        if !self.desktop_prepass_active() {
            if self.targets.ao.take().is_some() {
                self.buffers.frame_bg = None;
            }
            self.targets.ssr = None;
            self.targets.prepass = None;
            self.depth_1x_valid = false;
        } else {
            let prepass_rebuilt = !self
                .targets
                .prepass
                .as_ref()
                .is_some_and(|p| p.matches(hdr_w, hdr_h, msaa));
            if prepass_rebuilt {
                self.targets.prepass = Some(PrepassTargets::new(
                    &self.device,
                    &self.queue,
                    hdr_w,
                    hdr_h,
                    msaa,
                    &self.targets.scene_depth_view,
                    &self.pipeline.depth_resolve_bgl,
                ));
                self.targets.ao = None;
                self.targets.ssr = None;
                self.buffers.frame_bg = None;
                self.depth_1x_valid = false;
            }

            // 2. AoTargets (Desktop GTAO, keyed on `(hdr_w, hdr_h, msaa)`).
            if !self.desktop_ao_active() {
                if self.targets.ao.take().is_some() {
                    self.buffers.frame_bg = None;
                }
            } else if !self
                .targets
                .ao
                .as_ref()
                .is_some_and(|a| a.matches(hdr_w, hdr_h, msaa))
            {
                let prepass = self.targets.prepass.as_ref().expect("prepass allocated");
                let resolved_depth = prepass.resolved_depth_view(&self.targets.scene_depth_view);
                self.targets.ao = Some(AoTargets::new(
                    &self.device,
                    &self.queue,
                    hdr_w,
                    hdr_h,
                    msaa,
                    resolved_depth,
                    &prepass.normal_rough_1x_view,
                    &self.gtao_ub,
                    &self.pipeline.gtao_bgl,
                    &self.pipeline.gtao_blur_bgl,
                ));
                self.buffers.frame_bg = None;
            }

            // 3. SsrTargets (`depth_hiz`, `ssr_ping/pong`).
            // Keep SSR raymarch resolution bounded on HiDPI/4K targets (`> 2200` px: `Ultra`
            // caps around ~1150 px wide, `High` around ~860 px wide) while keeping 720p/1080p exact.
            if !self.desktop_ssr_active() {
                self.targets.ssr = None;
            } else if let Some(base_div) = self.reflection_quality.ssr_scale_divisor() {
                let max_hdr = hdr_w.max(hdr_h);
                let div = if max_hdr > 2200 {
                    let target_max = if base_div <= 1 { 1280 } else { 960 };
                    max_hdr.div_ceil(target_max).max(base_div)
                } else {
                    base_div
                };
                if !self
                    .targets
                    .ssr
                    .as_ref()
                    .is_some_and(|s| s.matches(hdr_w, hdr_h, msaa, div))
                {
                    let prepass = self.targets.prepass.as_ref().expect("prepass allocated");
                    let resolved_depth =
                        prepass.resolved_depth_view(&self.targets.scene_depth_view);
                    self.targets.ssr = Some(SsrTargets::new(
                        &self.device,
                        &self.queue,
                        hdr_w,
                        hdr_h,
                        msaa,
                        div,
                        &self.targets.scene_hdr_view,
                        resolved_depth,
                        &prepass.normal_rough_1x_view,
                        self.env_probe_targets.sampling_view(),
                        &self.ssr_ub,
                        &self.env_linear_sampler,
                        &self.pipeline.blit_tex_bgl,
                        &self.blit_linear_sampler,
                        &self.pipeline.depth_hiz_from_depth_bgl,
                        &self.pipeline.depth_hiz_from_hiz_bgl,
                        &self.pipeline.ssr_bgl,
                        &self.pipeline.ssr_composite_bgl,
                    ));
                }
            } else {
                self.targets.ssr = None;
            }
        }

        // 4. BloomTargets (rebuilds `resolve_post_tex_bg` only when Bloom targets change).
        self.sync_bloom_targets();
    }

    /// Invalidates SSR temporal reprojection history (call on teleports, camera cuts, or session resets).
    pub fn invalidate_ssr_history(&mut self) {
        self.has_prev_camera_pose = false;
        if let Some(ssr) = self.targets.ssr.as_mut() {
            ssr.ssr_history_valid = false;
        }
    }

    /// Exact estimated GPU VRAM footprint (in bytes) of all currently allocated scene, prepass,
    /// AO, SSR, bloom, post-processing, environment probe, and shadow render targets.
    pub fn estimated_target_vram_bytes(&self) -> u64 {
        let mut total = self.targets.estimated_vram_bytes();
        if let Some(probe) = &self.env_probe_targets.active {
            let mut mip_bytes = 0u64;
            for level in 0..probe.mip_count {
                let m = (probe.resolution >> level).max(1) as u64;
                mip_bytes += m * m * 8;
            }
            let res = probe.resolution as u64;
            total += 6 * mip_bytes + res * res * 4;
        }
        if let Some(shadow) = &self.shadow_targets.active {
            let res = shadow.resolution as u64;
            total += (shadow.layers as u64) * res * res * 4;
        }
        if let Some(spot) = &self.spot_shadow_targets.active {
            total += (spot.layout.width as u64) * (spot.layout.height as u64) * 4;
        }
        for mirror in self.side_mirror_targets.iter().flatten() {
            // Rgba16Float (8 B) + Depth32Float (4 B) + resolved Rgba8UnormSrgb (4 B) = 16 B/px.
            total += (mirror.width as u64) * (mirror.height as u64) * 16;
        }
        total
    }

    /// Returns the resolved `Rgba8UnormSrgb` [`TextureId`] for a 3D side-mirror slot if allocated.
    #[must_use]
    pub fn side_mirror_texture_id(&self, slot: SideMirrorSlot) -> Option<TextureId> {
        self.side_mirror_targets[slot.index()]
            .as_ref()
            .map(|t| t.resolved_tex_id)
    }

    /// Returns `true` when at least one lazy 3D side-mirror RTT target is currently allocated.
    #[must_use]
    pub fn has_side_mirror_targets(&self) -> bool {
        self.side_mirror_targets.iter().any(Option::is_some)
    }

    /// Frees all lazily allocated 3D side-mirror HDR, depth, and resolved sRGB textures.
    pub fn clear_side_mirror_targets(&mut self) {
        self.active_side_mirror = None;
        if self.side_mirror_targets.iter().all(Option::is_none) {
            return;
        }
        self.flush();
        for idx in 0..self.side_mirror_targets.len() {
            if let Some(target) = self.side_mirror_targets[idx].take() {
                self.destroy_texture(target.resolved_tex_id);
            }
        }
    }

    pub(super) fn ensure_side_mirror_target(
        &mut self,
        slot: SideMirrorSlot,
        width: u32,
        height: u32,
    ) {
        let max_dim = self.adapter_info.max_texture_dimension_2d.max(1);
        let w = width.clamp(1, max_dim);
        let h = height.clamp(1, max_dim);
        let idx = slot.index();
        if self.side_mirror_targets[idx]
            .as_ref()
            .is_some_and(|t| t.width == w && t.height == h)
        {
            return;
        }
        if self.side_mirror_targets[idx].is_some() {
            self.flush();
            if let Some(old) = self.side_mirror_targets[idx].take() {
                self.destroy_texture(old.resolved_tex_id);
            }
        }

        let hdr_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("openkor-side-mirror-hdr"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SCENE_HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let hdr_view = hdr_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let hdr_blit_bg = create_tex_sampler_bg(
            &self.device,
            "openkor-side-mirror-hdr-blit-bg",
            &self.pipeline.blit_tex_bgl,
            &hdr_view,
            &self.blit_linear_sampler,
        );
        let depth_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("openkor-side-mirror-depth"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SCENE_DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let resolved_tex = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("openkor-side-mirror-resolved-srgb"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let resolved_view = resolved_tex.create_view(&wgpu::TextureViewDescriptor::default());
        // Initialize resolved target to opaque black once on creation so sampling before the
        // first mirror capture never observes undefined VRAM.
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("openkor-side-mirror-init-clear-enc"),
            });
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("openkor-side-mirror-init-clear-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &resolved_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
        }
        self.queue.submit(core::iter::once(encoder.finish()));

        let (resolved_tex_id, slot_idx) = self.alloc_texture_slot();
        let view_gen = self.next_view_gen;
        self.next_view_gen = self.next_view_gen.wrapping_add(1);
        self.textures[slot_idx].entry = Some(GpuTexture {
            texture: resolved_tex,
            view: resolved_view,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            width: w,
            height: h,
            mip_count: 1,
            has_color_key: false,
            view_gen,
            used_in_epoch: 0,
        });

        self.side_mirror_targets[idx] = Some(SideMirrorTarget {
            width: w,
            height: h,
            _hdr_tex: hdr_tex,
            hdr_view,
            hdr_blit_bg,
            _depth_tex: depth_tex,
            depth_view,
            resolved_tex_id,
        });
    }

    /// Updates dynamic environment cubemap & wet-road reflection quality, reallocating the
    /// `Rgba16Float` 6-layer mipmapped cubemap + `1×` scratch depth target (when cubemap
    /// resolution changes) and lazily allocating/resizing/freeing Desktop-only `SsrTargets`
    /// without touching `scene_hdr`, `scene_ldr`, or MSAA pipelines.
    pub fn set_reflection_quality(&mut self, quality: ReflectionQuality) {
        let max_dim = self.adapter_info.max_texture_dimension_2d.max(1);
        let req_res = quality.cubemap_resolution().min(max_dim);
        let prev_quality = self.reflection_quality;
        let need_cube_rebuild = self.env_probe_targets.active_resolution() != req_res;
        let prev_div = if !cfg!(target_os = "android") {
            prev_quality.ssr_scale_divisor()
        } else {
            None
        };
        let req_div = if !cfg!(target_os = "android") {
            quality.ssr_scale_divisor()
        } else {
            None
        };
        let need_ssr_change = prev_div != req_div
            || (req_div.is_some() && self.targets.ssr.is_none())
            || (req_div.is_none() && self.targets.ssr.is_some());
        if prev_quality == quality && !need_cube_rebuild && !need_ssr_change {
            return;
        }
        self.active_env_probe_face = None;
        self.active_side_mirror = None;
        self.active_render_phase = ActiveRenderPhase::Scene;
        self.prepass_ready_this_frame = false;
        self.ao_ready_this_frame = false;
        self.flush();
        self.reflection_quality = quality;
        if need_cube_rebuild {
            if req_res == 0 {
                self.env_probe_targets.active = None;
            } else {
                self.env_probe_targets.active = Some(create_active_env_probe(
                    &self.device,
                    &self.queue,
                    &self.pipeline.blit_tex_bgl,
                    &self.blit_linear_sampler,
                    req_res,
                ));
            }
            self.buffers.frame_bg = None;
            self.buffers.env_probe_frame_bg = None;
            // Cubemap view changed; drop SSR bind groups so `sync_desktop_and_post_targets` rebinds.
            self.targets.ssr = None;
        }
        self.sync_desktop_and_post_targets();
    }

    /// Updates presentation-only surface wetness (`0..=1`), rain intensity (`0..=1`), and wrapped
    /// shader animation clock (`[0, 3600)` seconds) packed into `FrameUniforms::frame_meta`.
    pub fn set_surface_wetness(&mut self, wetness: f32, rain_intensity: f32, time_secs: f32) {
        self.surface_wetness = if wetness.is_finite() {
            wetness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.rain_intensity = if rain_intensity.is_finite() {
            rain_intensity.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.frame_time_secs = if time_secs.is_finite() {
            time_secs.rem_euclid(3600.0)
        } else {
            0.0
        };
        if self.surface_wetness <= 0.001
            && let Some(ssr) = self.targets.ssr.as_mut()
        {
            ssr.ssr_history_valid = false;
        }
    }

    /// Pre-compiles core 3D scene PSOs (`Opaque`, `Cutout` / MSAA `alpha_to_coverage`,
    /// `IS_DECAL`, `Translucent`, additive FX, sky, `ForwardHemi` cabin, `EnvProbe`, `PostSsr1x`)
    /// during loading to prevent first-frame hitches.
    /// Returns the total cached 3D scene pipeline count after warmup.
    pub fn warmup_core_pipelines(&mut self) -> usize {
        self.warmup_core_pipelines_with(WarmupOptions::default())
    }

    /// Mode-aware loading-screen PSO pre-warming supporting `Classic` vs `ClusteredForward` +
    /// `ForwardHemi` cabin and opt-in `HAS_PBR_MAPS` variants when mod sidecars are loaded.
    /// Returns the total cached 3D scene pipeline count after warmup.
    pub fn warmup_core_pipelines_with(&mut self, opts: WarmupOptions) -> usize {
        self.pipeline.warmup_core_pipelines(
            &self.device,
            self.targets.msaa_samples,
            self.shadow_quality != ShadowQuality::Off,
            self.reflection_quality.is_enabled(),
            self.desktop_prepass_active(),
            self.desktop_ssr_active(),
            self.ao_enabled,
            self.bloom_enabled,
            self.fxaa_enabled,
            opts,
        )
    }

    /// Populates the incremental PSO warmup queue for the active graphics preset without compiling
    /// anything yet. Returns the number of uncached warmup tasks queued (`0` when already warm).
    pub fn enqueue_warmup_pipelines(&mut self, opts: WarmupOptions) -> usize {
        self.pipeline.enqueue_warmup_tasks(
            self.targets.msaa_samples,
            self.shadow_quality != ShadowQuality::Off,
            self.reflection_quality.is_enabled(),
            self.desktop_prepass_active(),
            self.desktop_ssr_active(),
            self.ao_enabled,
            self.bloom_enabled,
            self.fxaa_enabled,
            opts,
        )
    }

    /// Compiles up to `max_tasks` queued warmup PSOs and returns the number of tasks remaining.
    pub fn step_warmup_pipelines(&mut self, max_tasks: usize) -> usize {
        self.pipeline
            .step_warmup_tasks(&self.device, self.targets.msaa_samples, max_tasks)
    }

    /// Returns the number of cached 3D scene `RenderPipeline` variants.
    #[must_use]
    pub fn cached_scene_pipeline_count(&self) -> usize {
        self.pipeline.scene_pipelines.len()
    }

    /// Explicitly latches the primary main-camera `(view, proj)` matrices and world-space camera
    /// pose for this frame's SSR reconstruction and temporal `prev_view_proj` history so later
    /// subviews (mirrors, cab interior, chase panel) do not overwrite them.
    pub fn set_primary_camera_matrices(&mut self, view: &[f32; 16], proj: &[f32; 16]) {
        let proj_rev = crate::shaders::reverse_z_proj_matrix(proj);
        self.curr_view = *view;
        self.curr_proj_rev = proj_rev;
        self.curr_view_proj = crate::shaders::mul_mat4_col_major(&proj_rev, view);
        self.curr_cam_world_pos = camera_world_pos_from_view(view);
        self.curr_cam_fwd = camera_fwd_from_view(view);
        self.primary_view_proj_latched = true;
    }

    /// Returns bounded per-pass CPU + optional GPU timing telemetry from the latest frame/flush.
    #[must_use]
    pub fn last_pass_timings(&self) -> &[PassTimingSample] {
        self.profiler.last_timings()
    }

    /// Returns double-buffered completed-frame pass timings published on `present()`.
    #[must_use]
    pub fn completed_frame_timings(&self) -> &[PassTimingSample] {
        self.profiler.completed_frame_timings()
    }

    /// Returns the latest resolved overlap-safe GPU frame telemetry (`None` when unsupported or pending).
    #[must_use]
    pub fn completed_gpu_frame(&self) -> Option<&GpuFrameTelemetry> {
        self.profiler.completed_gpu_frame()
    }

    /// Returns `true` when opportunistic `wgpu::Features::TIMESTAMP_QUERY` GPU timing is active.
    #[must_use]
    pub const fn gpu_timestamps_enabled(&self) -> bool {
        self.profiler.gpu_timestamps_enabled()
    }

    /// Returns accumulated GPU resource, pass-store, and target VRAM telemetry for the last frame.
    #[must_use]
    pub fn last_frame_resource_stats(&self) -> RenderResourceStats {
        let active_textures = self.textures.iter().filter(|s| s.entry.is_some()).count() as u32;
        let active_static_buffers = self.active_static_buffer_count() as u32;
        let (frame_pass_stats, flush_count, staged_vertex_bytes_frame) =
            if self.last_frame_flush_count > 0 {
                (
                    self.last_frame_stats,
                    self.last_frame_flush_count,
                    self.last_frame_staged_vertex_bytes,
                )
            } else {
                (
                    self.last_flush_stats,
                    u32::from(
                        self.last_flush_stats.scene_passes > 0
                            || self.last_flush_stats.draw_calls_3d > 0,
                    ),
                    self.frame_staged_vertex_bytes,
                )
            };
        RenderResourceStats {
            frame_pass_stats,
            flush_count,
            active_textures,
            active_static_buffers,
            cached_scene_pipelines: self.pipeline.scene_pipelines.len() as u32,
            staged_vertex_bytes_frame,
            estimated_target_vram_bytes: self.estimated_target_vram_bytes(),
            adapter_name: self.adapter_info.name.clone(),
            backend_name: self.adapter_info.backend.clone(),
            hdr_dims: (self.targets.hdr_width, self.targets.hdr_height),
            scene_dims: (self.targets.scene_width, self.targets.scene_height),
            msaa_samples: self.targets.msaa_samples,
        }
    }

    /// Returns the number of currently live GPU-resident static slab buffers.
    pub fn active_static_buffer_count(&self) -> usize {
        self.static_buffers
            .iter()
            .filter(|s| s.entry.is_some())
            .count()
    }

    /// Cumulative dynamic scene vertex bytes uploaded via staging since engine creation.
    pub fn total_staged_vertex_bytes(&self) -> u64 {
        self.total_staged_vertex_bytes
    }

    /// Returns TBDR pass-store and transient attachment telemetry from the last non-empty flush.
    #[must_use]
    pub const fn last_flush_stats(&self) -> PassStoreStats {
        self.last_flush_stats
    }

    /// Updates the scene multisample anti-aliasing count (`1`, `2`, or `4`), clamping to the
    /// highest adapter-supported sample count `<= requested`, and returns the effective count.
    ///
    /// Preserves single-sample `scene_hdr`, `scene_ldr`, `GrabbedScene`, uploaded textures,
    /// static buffers, samplers, and bind groups while initializing freshly allocated depth to
    /// Reversed-Z far (`0.0`).
    pub fn set_msaa_samples(&mut self, requested: u32) -> u32 {
        let target = self.adapter_info.resolve_msaa_samples(requested);
        if target == self.targets.msaa_samples {
            return self.targets.msaa_samples;
        }
        self.active_env_probe_face = None;
        self.active_side_mirror = None;
        self.active_render_phase = ActiveRenderPhase::Scene;
        self.prepass_ready_this_frame = false;
        self.ao_ready_this_frame = false;
        self.flush();
        self.targets.recreate_msaa(&self.device, target);
        self.pipeline.rebuild_for_msaa(&self.device, target);
        self.sync_desktop_and_post_targets();

        // Initialize fresh `scene_depth` to Reversed-Z far (`0.0`). When transitioning to MSAA > 1x,
        // seed `scene_hdr_msaa` from existing single-sample `scene_hdr` (without resolving back
        // over `scene_hdr`) so subsequent partial `LoadOp::Load` draws preserve prior pixels
        // symmetrically with `MSAA -> 1x`.
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("openkor-msaa-init-enc"),
            });
        if self.targets.scene_hdr_msaa.is_some() {
            self.encode_msaa_seed_pass(
                &mut encoder,
                wgpu::Operations {
                    load: wgpu::LoadOp::Clear(REVERSED_Z_FAR),
                    store: wgpu::StoreOp::Store,
                },
                None,
            );
        } else {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("openkor-msaa-init-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.scene_hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.scene_depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(REVERSED_Z_FAR),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
        }
        self.queue.submit(core::iter::once(encoder.finish()));
        self.msaa_color_valid = true;
        self.depth_valid = true;
        self.targets.msaa_samples
    }

    /// Returns `true` if a windowed swapchain surface is currently attached.
    pub fn has_surface(&self) -> bool {
        self.surface.is_some()
    }

    /// Returns `true` if a startup splash swapchain surface is currently attached.
    pub fn has_splash_surface(&self) -> bool {
        self.splash.is_some()
    }

    /// Updates the swapchain VSync preference and reconfigures any active main surface.
    pub fn set_vsync(&mut self, vsync: bool) {
        if self.vsync == vsync {
            return;
        }
        self.vsync = vsync;
        if let Some(s) = self.surface.as_mut() {
            let modes = if s.supports_mailbox {
                &[wgpu::PresentMode::Mailbox][..]
            } else {
                &[][..]
            };
            s.config.present_mode = select_present_mode(vsync, modes);
            if !s.paused {
                s.surface.configure(&self.device, &s.config);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_splash_surface(
        &self,
        surface: wgpu::Surface<'static>,
        surface_size: (u32, u32),
        width: u32,
        height: u32,
        pixels: &[u8],
        src_pitch: usize,
        format: PixelFormat,
    ) -> Result<SplashSurface, RenderError> {
        let max_dim = self.adapter_info.max_texture_dimension_2d;
        if width == 0 || height == 0 || width > max_dim || height > max_dim {
            return Err(RenderError::InvalidInput(format!(
                "invalid splash dimensions {width}x{height}"
            )));
        }
        let rgba =
            convert_surface_to_rgba8(pixels, width, height, src_pitch, format, None, None, false)?;
        let surf_w = if surface_size.0 > 0 {
            surface_size.0
        } else {
            width
        }
        .clamp(1, max_dim);
        let surf_h = if surface_size.1 > 0 {
            surface_size.1
        } else {
            height
        }
        .clamp(1, max_dim);
        let (cfg, _) = select_surface_config(&surface, &self.adapter, surf_w, surf_h, false)?;
        surface.configure(&self.device, &cfg);

        let texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("openkor-splash-tex"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SCENE_LDR_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(width * 4),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let blit_bg = create_tex_sampler_bg(
            &self.device,
            "openkor-splash-blit-bg",
            &self.pipeline.blit_tex_bgl,
            &view,
            &self.blit_linear_sampler,
        );
        Ok(SplashSurface {
            surface,
            config: cfg,
            _texture: texture,
            _view: view,
            blit_bg,
        })
    }

    /// Attaches a startup splash swapchain surface onto an existing renderer and paints it once.
    #[allow(clippy::too_many_arguments)]
    pub fn show_splash_surface(
        &mut self,
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        surface_size: (u32, u32),
        width: u32,
        height: u32,
        pixels: &[u8],
        src_pitch: usize,
        format: PixelFormat,
    ) -> Result<(), RenderError> {
        self.flush();
        self.splash = None;
        let surface = self
            .instance
            .create_surface(target)
            .map_err(|e| RenderError::SurfaceCreation(e.to_string()))?;
        let splash = self.build_splash_surface(
            surface,
            surface_size,
            width,
            height,
            pixels,
            src_pitch,
            format,
        )?;
        self.splash = Some(splash);
        self.redraw_splash_surface(None)
    }

    /// Re-blits the retained splash bitmap to the splash swapchain (e.g. on `RedrawRequested`).
    ///
    /// When `surface_size` is provided with non-zero dimensions that differ from the current
    /// swapchain configuration (e.g. tiling WM or HiDPI scale change), reconfigures before acquire.
    pub fn redraw_splash_surface(
        &mut self,
        surface_size: Option<(u32, u32)>,
    ) -> Result<(), RenderError> {
        self.flush();
        let max_dim = self.adapter_info.max_texture_dimension_2d.max(1);
        let surf_format = match self.splash.as_mut() {
            Some(active) => {
                if let Some((w, h)) = surface_size
                    && w > 0
                    && h > 0
                {
                    let cw = w.clamp(1, max_dim);
                    let ch = h.clamp(1, max_dim);
                    if active.config.width != cw || active.config.height != ch {
                        active.config.width = cw;
                        active.config.height = ch;
                        active.surface.configure(&self.device, &active.config);
                    }
                }
                active.config.format
            }
            None => return Ok(()),
        };
        let (frame, suboptimal) = {
            let active = self.splash.as_ref().expect("splash checked above");
            let Some(acquired) =
                acquire_surface_frame(&self.device, &active.surface, &active.config)?
            else {
                return Ok(());
            };
            acquired
        };
        self.present_splash_frame(frame, surf_format);
        if suboptimal && let Some(active) = self.splash.as_ref() {
            active.surface.configure(&self.device, &active.config);
        }
        Ok(())
    }

    /// Flushes and drops any attached splash swapchain surface before splash window teardown.
    pub fn destroy_splash_surface(&mut self) {
        self.flush();
        self.splash = None;
    }

    /// Returns `true` if a native `GrabbedScene` snapshot has been captured.
    pub fn has_grabbed_scene(&self) -> bool {
        self.targets.grabbed_valid && self.targets.grabbed_scene.is_some()
    }

    /// Resizes the native scene targets and reconfigures any attached swapchain surface.
    ///
    /// Passing `0` for either dimension (e.g. minimized window) pauses surface presentation while
    /// keeping existing non-zero offscreen scene targets valid.
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            if let Some(s) = self.surface.as_mut() {
                s.paused = true;
            }
            return;
        }
        let max_dim = self.adapter_info.max_texture_dimension_2d.max(1);
        let w = width.clamp(1, max_dim);
        let h = height.clamp(1, max_dim);

        let mut was_paused = false;
        if let Some(s) = self.surface.as_mut() {
            was_paused = s.paused;
            let needs_reconfig = s.paused || s.config.width != w || s.config.height != h;
            s.paused = false;
            if needs_reconfig {
                s.config.width = w;
                s.config.height = h;
                s.surface.configure(&self.device, &s.config);
            }
        }

        if w == self.targets.scene_width && h == self.targets.scene_height {
            if was_paused {
                self.sync_desktop_and_post_targets();
            }
            return;
        }

        self.active_shadow_pass = None;
        self.active_env_probe_face = None;
        self.active_side_mirror = None;
        self.active_render_phase = ActiveRenderPhase::Scene;
        self.prepass_ready_this_frame = false;
        self.ao_ready_this_frame = false;
        self.has_prev_camera_pose = false;
        self.flush();
        self.targets.resize(
            &self.device,
            &self.pipeline.blit_tex_bgl,
            &self.blit_linear_sampler,
            w,
            h,
            max_dim,
        );
        self.sync_desktop_and_post_targets();
        if self.targets.bloom.is_none() {
            self.rebuild_resolve_post_tex_bg();
        }
        self.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        self.clear_ldr([0.0, 0.0, 0.0, 1.0]);
        self.flush();
    }

    /// Drops the active window surface (e.g. Android `Suspended`) while preserving the `Device`,
    /// `Queue`, offscreen targets, textures, and cached pipelines. Releases Desktop SSR targets
    /// cleanly (re-ensured lazily on `resume_surface()` / `begin_prepass()`).
    pub fn suspend_surface(&mut self) {
        self.active_shadow_pass = None;
        self.active_env_probe_face = None;
        self.active_side_mirror = None;
        self.active_render_phase = ActiveRenderPhase::Scene;
        self.prepass_ready_this_frame = false;
        self.ao_ready_this_frame = false;
        self.has_prev_camera_pose = false;
        self.flush();
        self.clear_side_mirror_targets();
        self.targets.prepass = None;
        self.targets.ao = None;
        self.targets.ssr = None;
        self.targets.bloom = None;
        self.targets.fxaa = None;
        self.buffers.frame_bg = None;
        self.rebuild_resolve_post_tex_bg();
        self.surface = None;
    }

    /// Attaches and configures a new window surface (e.g. Android `Resumed`) on the existing GPU
    /// device without recreating textures or pipelines.
    pub fn resume_surface(
        &mut self,
        target: impl Into<wgpu::SurfaceTarget<'static>>,
        width: u32,
        height: u32,
    ) -> Result<(), RenderError> {
        self.flush();
        let surface = self
            .instance
            .create_surface(target)
            .map_err(|e| RenderError::SurfaceCreation(e.to_string()))?;
        let max_dim = self.adapter_info.max_texture_dimension_2d.max(1);
        let paused = width == 0 || height == 0;
        let w = width.clamp(1, max_dim);
        let h = height.clamp(1, max_dim);
        let (cfg, supports_mailbox) =
            select_surface_config(&surface, &self.adapter, w, h, self.vsync)?;
        if !paused {
            surface.configure(&self.device, &cfg);
        }
        self.surface = Some(ActiveSurface {
            surface,
            config: cfg,
            supports_mailbox,
            paused,
        });
        if !paused {
            self.resize(w, h);
            self.sync_desktop_and_post_targets();
        }
        Ok(())
    }
}

fn create_resolve_post_tex_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    scene_hdr_view: &wgpu::TextureView,
    bloom_view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("openkor-resolve-post-tex-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(scene_hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(bloom_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn create_dummy_shadow_targets(device: &wgpu::Device, queue: &wgpu::Queue) -> ShadowTargets {
    let dummy_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("openkor-csm-dummy-1x1x1"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SCENE_DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
    });
    let dummy_layer_view = dummy_tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some("openkor-csm-dummy-layer0"),
        format: Some(SCENE_DEPTH_FORMAT),
        dimension: Some(wgpu::TextureViewDimension::D2),
        base_array_layer: 0,
        array_layer_count: Some(1),
        ..Default::default()
    });
    let dummy_view = dummy_tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some("openkor-csm-dummy-d2array"),
        format: Some(SCENE_DEPTH_FORMAT),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        base_array_layer: 0,
        array_layer_count: Some(1),
        ..Default::default()
    });
    // `queue.write_texture` is forbidden for `Depth32Float`; clear via a one-time empty RenderPass.
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("openkor-csm-dummy-clear-enc"),
    });
    {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-csm-dummy-clear-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &dummy_layer_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
    }
    queue.submit(core::iter::once(encoder.finish()));
    ShadowTargets {
        _dummy_tex: dummy_tex,
        dummy_view,
        active: None,
    }
}

fn create_active_shadow_array(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    resolution: u32,
    layers: u32,
) -> ActiveShadowArray {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("openkor-csm-depth-array"),
        size: wgpu::Extent3d {
            width: resolution,
            height: resolution,
            depth_or_array_layers: layers,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SCENE_DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2Array),
    });
    let array_view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some("openkor-csm-depth-array-view"),
        format: Some(SCENE_DEPTH_FORMAT),
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        base_array_layer: 0,
        array_layer_count: Some(layers),
        ..Default::default()
    });
    let mut layer_views = Vec::with_capacity(layers as usize);
    for layer in 0..layers {
        layer_views.push(tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("openkor-csm-layer-d2-view"),
            format: Some(SCENE_DEPTH_FORMAT),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_array_layer: layer,
            array_layer_count: Some(1),
            ..Default::default()
        }));
    }
    // Clear every freshly allocated cascade layer to 1.0 so unrendered/staggered layers stay valid.
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("openkor-csm-init-clear-enc"),
    });
    for lv in &layer_views {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-csm-init-clear-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: lv,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
    }
    queue.submit(core::iter::once(encoder.finish()));
    ActiveShadowArray {
        _tex: tex,
        array_view,
        layer_views,
        resolution,
        layers,
    }
}

fn create_spot_atlas_preview_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    spot_shadow_ub: &wgpu::Buffer,
    atlas_view: &wgpu::TextureView,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("openkor-spot-atlas-preview-bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: spot_shadow_ub,
                    offset: 0,
                    size: NonZeroU64::new(SPOT_SHADOW_UNIFORMS_SIZE),
                }),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(atlas_view),
            },
        ],
    })
}

fn create_dummy_spot_shadow_targets(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    preview_bgl: &wgpu::BindGroupLayout,
    spot_shadow_ub: &wgpu::Buffer,
) -> SpotShadowTargets {
    let dummy_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("openkor-spot-shadow-dummy-1x1"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SCENE_DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
    });
    let dummy_view = dummy_tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some("openkor-spot-shadow-dummy-d2"),
        format: Some(SCENE_DEPTH_FORMAT),
        dimension: Some(wgpu::TextureViewDimension::D2),
        base_array_layer: 0,
        array_layer_count: Some(1),
        ..Default::default()
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("openkor-spot-dummy-clear-enc"),
    });
    {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-spot-dummy-clear-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &dummy_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
    }
    queue.submit(core::iter::once(encoder.finish()));
    let preview_bg = create_spot_atlas_preview_bg(device, preview_bgl, spot_shadow_ub, &dummy_view);
    SpotShadowTargets {
        _dummy_tex: dummy_tex,
        dummy_view,
        active: None,
        atlas_needs_full_clear: false,
        preview_bg,
    }
}

fn create_active_spot_atlas(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: SpotAtlasLayout,
) -> ActiveSpotAtlas {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("openkor-spot-shadow-atlas"),
        size: wgpu::Extent3d {
            width: layout.width,
            height: layout.height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SCENE_DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: Some(wgpu::TextureViewDimension::D2),
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some("openkor-spot-shadow-atlas-view"),
        format: Some(SCENE_DEPTH_FORMAT),
        dimension: Some(wgpu::TextureViewDimension::D2),
        base_array_layer: 0,
        array_layer_count: Some(1),
        ..Default::default()
    });
    // Pass-clear immediately to 1.0 so daytime frames with 0 active spotlights stay clean in
    // ShadowAtlas preview and cached tile slots never see zero-initialized depth.
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("openkor-spot-init-clear-enc"),
    });
    {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-spot-init-clear-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
    }
    queue.submit(core::iter::once(encoder.finish()));
    ActiveSpotAtlas {
        _tex: tex,
        view,
        layout,
    }
}

fn create_dummy_env_probe_targets(device: &wgpu::Device, queue: &wgpu::Queue) -> EnvProbeTargets {
    let dummy_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("openkor-env-probe-dummy-1x1x6"),
        size: wgpu::Extent3d {
            width: 1,
            height: 1,
            depth_or_array_layers: 6,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SCENE_HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let dummy_cube_view = dummy_tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some("openkor-env-probe-dummy-cube"),
        format: Some(SCENE_HDR_FORMAT),
        dimension: Some(wgpu::TextureViewDimension::Cube),
        base_mip_level: 0,
        mip_level_count: Some(1),
        base_array_layer: 0,
        array_layer_count: Some(6),
        ..Default::default()
    });
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("openkor-env-probe-dummy-clear-enc"),
    });
    for face in 0..6u32 {
        let face_view = dummy_tex.create_view(&wgpu::TextureViewDescriptor {
            label: Some("openkor-env-probe-dummy-face"),
            format: Some(SCENE_HDR_FORMAT),
            dimension: Some(wgpu::TextureViewDimension::D2),
            base_mip_level: 0,
            mip_level_count: Some(1),
            base_array_layer: face,
            array_layer_count: Some(1),
            ..Default::default()
        });
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-env-probe-dummy-clear-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &face_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.0,
                        g: 0.0,
                        b: 0.0,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });
    }
    queue.submit(core::iter::once(encoder.finish()));
    EnvProbeTargets {
        _dummy_tex: dummy_tex,
        dummy_cube_view,
        active: None,
    }
}

fn create_active_env_probe(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    blit_tex_bgl: &wgpu::BindGroupLayout,
    blit_linear_sampler: &wgpu::Sampler,
    resolution: u32,
) -> ActiveEnvProbe {
    let mip_count = resolution.max(1).ilog2() + 1;
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("openkor-env-probe-cubemap"),
        size: wgpu::Extent3d {
            width: resolution,
            height: resolution,
            depth_or_array_layers: 6,
        },
        mip_level_count: mip_count,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SCENE_HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let cube_view = tex.create_view(&wgpu::TextureViewDescriptor {
        label: Some("openkor-env-probe-cube-view"),
        format: Some(SCENE_HDR_FORMAT),
        dimension: Some(wgpu::TextureViewDimension::Cube),
        base_mip_level: 0,
        mip_level_count: Some(mip_count),
        base_array_layer: 0,
        array_layer_count: Some(6),
        ..Default::default()
    });
    let mut mip_views = Vec::with_capacity(6);
    let mut mip_blit_bgs = Vec::with_capacity(6);
    for face in 0..6u32 {
        let mut face_views = Vec::with_capacity(mip_count as usize);
        for mip in 0..mip_count {
            face_views.push(tex.create_view(&wgpu::TextureViewDescriptor {
                label: Some("openkor-env-probe-face-mip-d2"),
                format: Some(SCENE_HDR_FORMAT),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_mip_level: mip,
                mip_level_count: Some(1),
                base_array_layer: face,
                array_layer_count: Some(1),
                ..Default::default()
            }));
        }
        let mut face_bgs = Vec::with_capacity(mip_count.saturating_sub(1) as usize);
        for mip in 0..mip_count.saturating_sub(1) {
            face_bgs.push(create_tex_sampler_bg(
                device,
                "openkor-env-probe-mip-blit-bg",
                blit_tex_bgl,
                &face_views[mip as usize],
                blit_linear_sampler,
            ));
        }
        mip_views.push(face_views);
        mip_blit_bgs.push(face_bgs);
    }

    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("openkor-env-probe-scratch-depth"),
        size: wgpu::Extent3d {
            width: resolution,
            height: resolution,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SCENE_DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let depth_view = depth_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("openkor-env-probe-init-clear-enc"),
    });
    for face_views in &mip_views {
        for view in face_views {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("openkor-env-probe-init-clear-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.0,
                            g: 0.0,
                            b: 0.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
        }
    }
    {
        let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-env-probe-depth-init-clear-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(REVERSED_Z_FAR),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
    }
    queue.submit(core::iter::once(encoder.finish()));

    ActiveEnvProbe {
        _tex: tex,
        cube_view,
        mip_views,
        mip_blit_bgs,
        _depth_tex: depth_tex,
        depth_view,
        resolution,
        mip_count,
    }
}
