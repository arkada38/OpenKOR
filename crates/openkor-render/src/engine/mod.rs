//! Core `wgpu` rendering engine supporting offscreen & windowed modes, D3D7 3D/2D parity,
//! snapshots, readback, 2D letterbox presentation, and `dev_menu` R8 overlays.

use std::collections::BTreeMap;
use std::num::NonZeroU64;

use crate::math::{SamplerKey, ScenePipelineKey};
use crate::pixels::convert_surface_to_rgba8;
use crate::shaders::{
    BLIT_UNIFORMS_SIZE, BLIT_WGSL, CLEAR_UNIFORMS_SIZE, CLEAR_WGSL, DRAW_UNIFORMS_SIZE,
    OVERLAY_UNIFORMS_SIZE, OVERLAY_WGSL, SCENE_WGSL, pack_blit_uniforms,
    pack_blit_uniforms_hdr_passthrough,
};
use crate::types::{
    AdapterInfo, ClearFlags, PassStoreStats, PixelFormat, RenderConfig, RenderError, ScissorRect,
    StaticBufferId, TextureId, sanitize_render_scale,
};

mod init;
mod resources;
mod submit;

use init::{
    acquire_surface_frame, align_up_u64, create_blit_pipeline, create_clear_pipeline,
    create_hdr_targets, create_instance, create_ldr_2d_pipeline, create_ldr_target,
    create_overlay_pipeline, create_r8_atlas, create_scene_depth, create_scene_hdr_msaa,
    instance_desc_for_display, request_adapter_and_device, select_surface_config,
};
use resources::create_tex_sampler_bg;

const SCENE_HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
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
    GrabbedScene(u64),
    User(TextureId, u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct TexBindGroupKey {
    t0: TexBindTarget,
    s0: SamplerKey,
    t1: TexBindTarget,
    s1: SamplerKey,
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
    DrawScene {
        pipeline_key: ScenePipelineKey,
        tex_bg_key: TexBindGroupKey,
        viewport: ScissorRect,
        scissor: ScissorRect,
        min_depth: f32,
        max_depth: f32,
        uniform_offset: u32,
        geometry: DrawGeometrySource,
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

#[derive(Default)]
struct StagingArenas {
    scene_verts: Vec<f32>,
    scene_indices: Vec<u32>,
    draw_uniforms: Vec<u32>,
    clear_uniforms: Vec<u32>,
    blit_uniforms: Vec<u32>,
    overlay_uniforms: Vec<u32>,
    overlay_verts: Vec<u32>,
}

impl StagingArenas {
    fn clear(&mut self) {
        self.scene_verts.clear();
        self.scene_indices.clear();
        self.draw_uniforms.clear();
        self.clear_uniforms.clear();
        self.blit_uniforms.clear();
        self.overlay_uniforms.clear();
        self.overlay_verts.clear();
    }

    fn approx_bytes(&self) -> usize {
        (self.scene_verts.len()
            + self.scene_indices.len()
            + self.draw_uniforms.len()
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
    draw_ub: Option<(wgpu::Buffer, usize, wgpu::BindGroup)>,
    clear_ub: Option<(wgpu::Buffer, usize, wgpu::BindGroup)>,
    blit_ub: Option<(wgpu::Buffer, usize, wgpu::BindGroup)>,
    overlay_ub: Option<(wgpu::Buffer, usize, wgpu::BindGroup)>,
    overlay_vb: Option<(wgpu::Buffer, usize)>,
    readback_staging: Option<(wgpu::Buffer, u64)>,
}

impl GpuBuffers {
    fn new() -> Self {
        Self {
            scene_vb: None,
            scene_ib: None,
            draw_ub: None,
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
    uniform_stride_words: usize,
    small_uniform_stride_words: usize,

    surface: Option<ActiveSurface>,
    splash: Option<SplashSurface>,

    scene_width: u32,
    scene_height: u32,
    hdr_width: u32,
    hdr_height: u32,
    render_scale: f32,
    msaa_samples: u32,
    scene_hdr: wgpu::Texture,
    scene_hdr_view: wgpu::TextureView,
    scene_hdr_msaa: Option<(wgpu::Texture, wgpu::TextureView)>,
    scene_ldr: wgpu::Texture,
    scene_ldr_view: wgpu::TextureView,
    scene_depth: wgpu::Texture,
    scene_depth_view: wgpu::TextureView,
    scene_hdr_blit_bg: wgpu::BindGroup,
    scene_ldr_blit_bg: wgpu::BindGroup,
    hdr_dirty: bool,
    _identity_blit_ub: wgpu::Buffer,
    identity_blit_bg: wgpu::BindGroup,
    identity_hdr_blit_offset: u32,
    msaa_color_valid: bool,
    depth_valid: bool,
    last_flush_stats: PassStoreStats,

    grabbed_scene: Option<(wgpu::Texture, wgpu::TextureView, u32, u32, u64)>,
    grabbed_valid: bool,
    grabbed_blit_bg: Option<wgpu::BindGroup>,
    next_view_gen: u64,

    readback_target: Option<(wgpu::Texture, wgpu::TextureView, u32, u32)>,
    glass_env_target: Option<(wgpu::Texture, wgpu::TextureView, u32, u32)>,

    white_view: wgpu::TextureView,

    fb_2d_tex: Option<(wgpu::Texture, wgpu::TextureView, u32, u32, wgpu::BindGroup)>,
    fb_2d_used_epoch: u64,

    overlay_atlas: (wgpu::Texture, wgpu::TextureView, wgpu::BindGroup),
    overlay_atlas_used_epoch: u64,

    // Layouts & shader modules
    scene_shader: wgpu::ShaderModule,
    scene_uniform_bgl: wgpu::BindGroupLayout,
    scene_tex_bgl: wgpu::BindGroupLayout,
    scene_pipeline_layout: wgpu::PipelineLayout,
    ldr_2d_opaque_pipeline: wgpu::RenderPipeline,
    ldr_2d_blend_pipeline: wgpu::RenderPipeline,

    clear_shader: wgpu::ShaderModule,
    clear_uniform_bgl: wgpu::BindGroupLayout,
    clear_pipeline_layout: wgpu::PipelineLayout,
    clear_color_pipeline: wgpu::RenderPipeline,
    clear_depth_pipeline: wgpu::RenderPipeline,
    clear_both_pipeline: wgpu::RenderPipeline,

    blit_shader: wgpu::ShaderModule,
    blit_uniform_bgl: wgpu::BindGroupLayout,
    blit_tex_bgl: wgpu::BindGroupLayout,
    blit_pipeline_layout: wgpu::PipelineLayout,
    blit_hdr_msaa_pipeline: Option<wgpu::RenderPipeline>,
    blit_readback_pipeline: wgpu::RenderPipeline,
    blit_linear_sampler: wgpu::Sampler,
    present_pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,

    overlay_uniform_bgl: wgpu::BindGroupLayout,
    overlay_tex_bgl: wgpu::BindGroupLayout,
    overlay_pipeline: wgpu::RenderPipeline,
    overlay_sampler: wgpu::Sampler,

    // Caches & pools
    textures: Vec<TextureSlot>,
    static_buffers: Vec<StaticBufferSlot>,
    samplers: BTreeMap<SamplerKey, wgpu::Sampler>,
    scene_pipelines: BTreeMap<ScenePipelineKey, wgpu::RenderPipeline>,
    tex_bind_groups: BTreeMap<TexBindGroupKey, wgpu::BindGroup>,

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
        let surf_cfg =
            select_surface_config(&surface, &adapter, clamped_w, clamped_h, config.vsync)?;
        if !paused {
            surface.configure(&device, &surf_cfg);
        }
        let active = ActiveSurface {
            surface,
            config: surf_cfg,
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
        let (hdr_width, hdr_height) =
            scaled_hdr_dims(scene_width, scene_height, render_scale, max_dim);
        let msaa_samples = adapter_info.resolve_msaa_samples(config.msaa_samples);

        let min_align = u64::from(device.limits().min_uniform_buffer_offset_alignment).max(256);
        let uniform_stride_words = (align_up_u64(DRAW_UNIFORMS_SIZE, min_align) / 4) as usize;
        let small_uniform_stride_words =
            (align_up_u64(CLEAR_UNIFORMS_SIZE, min_align) / 4) as usize;

        let hdr_targets = create_hdr_targets(&device, hdr_width, hdr_height, msaa_samples);
        let (scene_ldr, scene_ldr_view) = create_ldr_target(&device, scene_width, scene_height);

        // 1x1 white fallback texture for unbound texture stages
        let white_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("openkor-white-1x1"),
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
                texture: &white_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &[255u8, 255, 255, 255],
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
        let white_view = white_tex.create_view(&wgpu::TextureViewDescriptor::default());

        // Scene shader & layouts
        let scene_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-scene-wgsl"),
            source: wgpu::ShaderSource::Wgsl(SCENE_WGSL.into()),
        });
        let scene_uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-scene-uniform-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(DRAW_UNIFORMS_SIZE),
                },
                count: None,
            }],
        });
        let scene_tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-scene-tex-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let scene_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("openkor-scene-pl"),
                bind_group_layouts: &[Some(&scene_uniform_bgl), Some(&scene_tex_bgl)],
                immediate_size: 0,
            });
        let ldr_2d_opaque_pipeline =
            create_ldr_2d_pipeline(&device, &scene_pipeline_layout, &scene_shader, false);
        let ldr_2d_blend_pipeline =
            create_ldr_2d_pipeline(&device, &scene_pipeline_layout, &scene_shader, true);

        // Clear shader & 3 write-mask pipelines
        let clear_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-clear-wgsl"),
            source: wgpu::ShaderSource::Wgsl(CLEAR_WGSL.into()),
        });
        let clear_uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-clear-uniform-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(CLEAR_UNIFORMS_SIZE),
                },
                count: None,
            }],
        });
        let clear_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("openkor-clear-pl"),
                bind_group_layouts: &[Some(&clear_uniform_bgl)],
                immediate_size: 0,
            });
        let clear_color_pipeline = create_clear_pipeline(
            &device,
            &clear_pipeline_layout,
            &clear_shader,
            true,
            false,
            msaa_samples,
        );
        let clear_depth_pipeline = create_clear_pipeline(
            &device,
            &clear_pipeline_layout,
            &clear_shader,
            false,
            true,
            msaa_samples,
        );
        let clear_both_pipeline = create_clear_pipeline(
            &device,
            &clear_pipeline_layout,
            &clear_shader,
            true,
            true,
            msaa_samples,
        );

        // Blit shader, layouts & pipelines (present_2d, downsampled readback, swapchain present)
        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-blit-wgsl"),
            source: wgpu::ShaderSource::Wgsl(BLIT_WGSL.into()),
        });
        let blit_uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-blit-uniform-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(BLIT_UNIFORMS_SIZE),
                },
                count: None,
            }],
        });
        let blit_tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-blit-tex-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let blit_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-blit-pl"),
            bind_group_layouts: &[Some(&blit_uniform_bgl), Some(&blit_tex_bgl)],
            immediate_size: 0,
        });
        let blit_hdr_msaa_pipeline = (msaa_samples > 1).then(|| {
            create_blit_pipeline(
                &device,
                &blit_pipeline_layout,
                &blit_shader,
                SCENE_HDR_FORMAT,
                true,
                msaa_samples,
            )
        });
        let blit_readback_pipeline = create_blit_pipeline(
            &device,
            &blit_pipeline_layout,
            &blit_shader,
            SCENE_LDR_FORMAT,
            false,
            1,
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
        let scene_hdr_blit_bg = create_tex_sampler_bg(
            &device,
            "openkor-scene-hdr-blit-bg",
            &blit_tex_bgl,
            &hdr_targets.hdr_view,
            &blit_linear_sampler,
        );
        let scene_ldr_blit_bg = create_tex_sampler_bg(
            &device,
            "openkor-scene-ldr-blit-bg",
            &blit_tex_bgl,
            &scene_ldr_view,
            &blit_linear_sampler,
        );
        let identity_hdr_blit_offset = (small_uniform_stride_words * 4) as u32;
        let identity_blit_ub = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("openkor-identity-blit-ub"),
            size: u64::from(identity_hdr_blit_offset) * 2,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let id_ldr_words = pack_blit_uniforms([0.0, 0.0, 1.0, 1.0], false, false);
        queue.write_buffer(&identity_blit_ub, 0, bytemuck::cast_slice(&id_ldr_words));
        let id_hdr_words = pack_blit_uniforms_hdr_passthrough();
        queue.write_buffer(
            &identity_blit_ub,
            u64::from(identity_hdr_blit_offset),
            bytemuck::cast_slice(&id_hdr_words),
        );
        let identity_blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("openkor-identity-blit-bg"),
            layout: &blit_uniform_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &identity_blit_ub,
                    offset: 0,
                    size: NonZeroU64::new(BLIT_UNIFORMS_SIZE),
                }),
            }],
        });

        // Overlay shader, layout, pipeline & 1x1 fallback R8 atlas
        let overlay_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-overlay-wgsl"),
            source: wgpu::ShaderSource::Wgsl(OVERLAY_WGSL.into()),
        });
        let overlay_uniform_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("openkor-overlay-uniform-bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(OVERLAY_UNIFORMS_SIZE),
                    },
                    count: None,
                }],
            });
        let overlay_tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-overlay-tex-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let overlay_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("openkor-overlay-pl"),
                bind_group_layouts: &[Some(&overlay_uniform_bgl), Some(&overlay_tex_bgl)],
                immediate_size: 0,
            });
        let overlay_pipeline =
            create_overlay_pipeline(&device, &overlay_pipeline_layout, &overlay_shader);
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
            &overlay_tex_bgl,
            &overlay_sampler,
            1,
            1,
            &[255u8],
        );

        let mut engine = Self {
            instance,
            adapter,
            device,
            queue,
            adapter_info,
            vsync: config.vsync,
            uniform_stride_words,
            small_uniform_stride_words,
            surface,
            splash: None,
            scene_width,
            scene_height,
            hdr_width,
            hdr_height,
            render_scale,
            msaa_samples,
            scene_hdr: hdr_targets.hdr,
            scene_hdr_view: hdr_targets.hdr_view,
            scene_hdr_msaa: hdr_targets.hdr_msaa,
            scene_ldr,
            scene_ldr_view,
            scene_depth: hdr_targets.depth,
            scene_depth_view: hdr_targets.depth_view,
            scene_hdr_blit_bg,
            scene_ldr_blit_bg,
            hdr_dirty: false,
            _identity_blit_ub: identity_blit_ub,
            identity_blit_bg,
            identity_hdr_blit_offset,
            msaa_color_valid: true,
            depth_valid: true,
            last_flush_stats: PassStoreStats::default(),
            grabbed_scene: None,
            grabbed_valid: false,
            grabbed_blit_bg: None,
            next_view_gen: 1,
            readback_target: None,
            glass_env_target: None,
            white_view,
            fb_2d_tex: None,
            fb_2d_used_epoch: 0,
            overlay_atlas,
            overlay_atlas_used_epoch: 0,
            scene_shader,
            scene_uniform_bgl,
            scene_tex_bgl,
            scene_pipeline_layout,
            ldr_2d_opaque_pipeline,
            ldr_2d_blend_pipeline,
            clear_shader,
            clear_uniform_bgl,
            clear_pipeline_layout,
            clear_color_pipeline,
            clear_depth_pipeline,
            clear_both_pipeline,
            blit_shader,
            blit_uniform_bgl,
            blit_tex_bgl,
            blit_pipeline_layout,
            blit_hdr_msaa_pipeline,
            blit_readback_pipeline,
            blit_linear_sampler,
            present_pipelines: Vec::new(),
            overlay_uniform_bgl,
            overlay_tex_bgl,
            overlay_pipeline,
            overlay_sampler,
            textures: Vec::new(),
            static_buffers: Vec::new(),
            samplers: BTreeMap::new(),
            scene_pipelines: BTreeMap::new(),
            tex_bind_groups: BTreeMap::new(),
            submit_epoch: 1,
            total_staged_vertex_bytes: 0,
            pending_ops: Vec::new(),
            staging: StagingArenas::default(),
            buffers: GpuBuffers::new(),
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
        (self.scene_width, self.scene_height)
    }

    /// Returns current internal 3D HDR/depth target dimensions `(hdr_width, hdr_height)`.
    pub fn hdr_size(&self) -> (u32, u32) {
        (self.hdr_width, self.hdr_height)
    }

    /// Returns the active 3D internal render scale factor (`0.50..=1.50`).
    pub fn render_scale(&self) -> f32 {
        self.render_scale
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

    /// Updates the decoupled 3D internal render scale (`0.50..=1.50`, non-finite -> `1.0`),
    /// reallocating ONLY HDR/MSAA/depth targets and `scene_hdr_blit_bg` when scaled dimensions
    /// change while leaving `scene_ldr`, `GrabbedScene`, textures, static slabs, and pipelines
    /// intact. Returns the sanitized effective scale.
    pub fn set_render_scale(&mut self, scale: f32) -> f32 {
        let clamped = sanitize_render_scale(scale);
        self.render_scale = clamped;
        let max_dim = self.adapter_info.max_texture_dimension_2d.max(1);
        let (new_w, new_h) = scaled_hdr_dims(self.scene_width, self.scene_height, clamped, max_dim);
        if new_w != self.hdr_width || new_h != self.hdr_height {
            self.flush();
            let hdr_targets = create_hdr_targets(&self.device, new_w, new_h, self.msaa_samples);
            self.hdr_width = new_w;
            self.hdr_height = new_h;
            self.scene_hdr = hdr_targets.hdr;
            self.scene_hdr_view = hdr_targets.hdr_view;
            self.scene_hdr_msaa = hdr_targets.hdr_msaa;
            self.scene_depth = hdr_targets.depth;
            self.scene_depth_view = hdr_targets.depth_view;
            self.scene_hdr_blit_bg = create_tex_sampler_bg(
                &self.device,
                "openkor-scene-hdr-blit-bg",
                &self.blit_tex_bgl,
                &self.scene_hdr_view,
                &self.blit_linear_sampler,
            );
            self.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
            self.flush();
            self.hdr_dirty = false;
        }
        self.render_scale
    }

    /// Returns the active effective scene MSAA sample count (`1`, `2`, or `4`).
    pub fn msaa_samples(&self) -> u32 {
        self.msaa_samples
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
        if target == self.msaa_samples {
            return self.msaa_samples;
        }
        self.flush();
        self.msaa_samples = target;
        self.scene_hdr_msaa =
            create_scene_hdr_msaa(&self.device, self.hdr_width, self.hdr_height, target);
        let (depth, depth_view) =
            create_scene_depth(&self.device, self.hdr_width, self.hdr_height, target);
        self.scene_depth = depth;
        self.scene_depth_view = depth_view;

        self.clear_color_pipeline = create_clear_pipeline(
            &self.device,
            &self.clear_pipeline_layout,
            &self.clear_shader,
            true,
            false,
            target,
        );
        self.clear_depth_pipeline = create_clear_pipeline(
            &self.device,
            &self.clear_pipeline_layout,
            &self.clear_shader,
            false,
            true,
            target,
        );
        self.clear_both_pipeline = create_clear_pipeline(
            &self.device,
            &self.clear_pipeline_layout,
            &self.clear_shader,
            true,
            true,
            target,
        );
        self.blit_hdr_msaa_pipeline = (target > 1).then(|| {
            create_blit_pipeline(
                &self.device,
                &self.blit_pipeline_layout,
                &self.blit_shader,
                SCENE_HDR_FORMAT,
                true,
                target,
            )
        });
        self.scene_pipelines.clear();

        // Initialize fresh `scene_depth` to Reversed-Z far (`0.0`). When transitioning to MSAA > 1x,
        // seed `scene_hdr_msaa` from existing single-sample `scene_hdr` (without resolving back
        // over `scene_hdr`) so subsequent partial `LoadOp::Load` draws preserve prior pixels
        // symmetrically with `MSAA -> 1x`.
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("openkor-msaa-init-enc"),
            });
        if self.scene_hdr_msaa.is_some() {
            self.encode_msaa_seed_pass(
                &mut encoder,
                wgpu::Operations {
                    load: wgpu::LoadOp::Clear(REVERSED_Z_FAR),
                    store: wgpu::StoreOp::Store,
                },
            );
        } else {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("openkor-msaa-init-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.scene_hdr_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.scene_depth_view,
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
        self.msaa_samples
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
            s.config.present_mode = if vsync {
                wgpu::PresentMode::AutoVsync
            } else {
                wgpu::PresentMode::AutoNoVsync
            };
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
        let cfg = select_surface_config(&surface, &self.adapter, surf_w, surf_h, false)?;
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
            &self.blit_tex_bgl,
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
        self.present_blit_frame(frame, surf_format, true);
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
        self.grabbed_valid && self.grabbed_scene.is_some()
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

        if let Some(s) = self.surface.as_mut() {
            let needs_reconfig = s.paused || s.config.width != w || s.config.height != h;
            s.paused = false;
            if needs_reconfig {
                s.config.width = w;
                s.config.height = h;
                s.surface.configure(&self.device, &s.config);
            }
        }

        if w == self.scene_width && h == self.scene_height {
            return;
        }

        self.flush();
        let (new_hdr_w, new_hdr_h) = scaled_hdr_dims(w, h, self.render_scale, max_dim);
        let hdr_targets = create_hdr_targets(&self.device, new_hdr_w, new_hdr_h, self.msaa_samples);
        let (scene_ldr, scene_ldr_view) = create_ldr_target(&self.device, w, h);
        self.scene_width = w;
        self.scene_height = h;
        self.hdr_width = new_hdr_w;
        self.hdr_height = new_hdr_h;
        self.scene_hdr = hdr_targets.hdr;
        self.scene_hdr_view = hdr_targets.hdr_view;
        self.scene_hdr_msaa = hdr_targets.hdr_msaa;
        self.scene_ldr = scene_ldr;
        self.scene_ldr_view = scene_ldr_view;
        self.scene_depth = hdr_targets.depth;
        self.scene_depth_view = hdr_targets.depth_view;
        self.scene_hdr_blit_bg = create_tex_sampler_bg(
            &self.device,
            "openkor-scene-hdr-blit-bg",
            &self.blit_tex_bgl,
            &self.scene_hdr_view,
            &self.blit_linear_sampler,
        );
        self.scene_ldr_blit_bg = create_tex_sampler_bg(
            &self.device,
            "openkor-scene-ldr-blit-bg",
            &self.blit_tex_bgl,
            &self.scene_ldr_view,
            &self.blit_linear_sampler,
        );
        self.clear(ClearFlags::COLOR_AND_DEPTH, [0.0, 0.0, 0.0, 1.0], 1.0, None);
        self.clear_ldr([0.0, 0.0, 0.0, 1.0]);
        self.flush();
    }

    /// Drops the active window surface (e.g. Android `Suspended`) while preserving the `Device`,
    /// `Queue`, offscreen targets, textures, and cached pipelines.
    pub fn suspend_surface(&mut self) {
        self.flush();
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
        let cfg = select_surface_config(&surface, &self.adapter, w, h, self.vsync)?;
        if !paused {
            surface.configure(&self.device, &cfg);
        }
        self.surface = Some(ActiveSurface {
            surface,
            config: cfg,
            paused,
        });
        if !paused {
            self.resize(w, h);
        }
        Ok(())
    }
}
