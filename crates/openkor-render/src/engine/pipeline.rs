//! Unified `FramePipeline` owning all WGSL shader modules, bind group layouts, pipeline caches,
//! MSAA pipeline rebuilds, and loading-screen core PSO warmup (`#![forbid(unsafe_code)]`).

use std::collections::{BTreeMap, VecDeque};
use std::num::NonZeroU64;

use crate::math::{GpuTopology, NormBlendFactor, PrepassPipelineKey, ScenePipelineKey};
use crate::shaders::{
    BLIT_UNIFORMS_SIZE, CLEAR_UNIFORMS_SIZE, CULL_UNIFORMS_SIZE, FRAME_UNIFORMS_SIZE,
    GPU_LIGHT_SIZE, GTAO_UNIFORMS_SIZE, MATERIAL_UNIFORMS_SIZE, OBJECT_INSTANCE_SIZE,
    OVERLAY_UNIFORMS_SIZE, RESOLVE_POST_UNIFORMS_SIZE, SHADOW_PASS_UNIFORMS_SIZE,
    SHADOW_UNIFORMS_SIZE, SPOT_SHADOW_UNIFORMS_SIZE, SSR_UNIFORMS_SIZE, UI_2D_UNIFORMS_SIZE,
    bloom_downsample_wgsl, bloom_upsample_wgsl, clear_wgsl, depth_hiz_mip_wgsl, depth_hiz_wgsl,
    depth_resolve_wgsl, fxaa_wgsl, gtao_blur_wgsl, gtao_wgsl, light_cull_wgsl, overlay_wgsl,
    prepass_wgsl, resolve_blit_wgsl, resolve_post_wgsl, scene_3d_wgsl, shadow_depth_wgsl,
    spot_atlas_preview_wgsl, ssr_composite_wgsl, ssr_wgsl, ui_2d_wgsl,
};
use crate::types::{CompareFunc, WarmupOptions};

use super::init::{
    VERTEX_3D_BUFFER_LAYOUT, create_blit_pipeline, create_clear_pipeline, create_overlay_pipeline,
    create_ui_2d_pipeline,
};
use super::{PREPASS_NORMAL_ROUGH_FORMAT, SCENE_DEPTH_FORMAT, SCENE_HDR_FORMAT, SCENE_LDR_FORMAT};

/// Lazily compiled Desktop SSR & Hi-Z / Cab composite pipelines (allocated strictly on Desktop
/// `High`/`Ultra` SSR, never compiled on `Classic`/`Low`/`Medium` or Android).
pub(crate) struct SsrPipelines {
    pub(crate) depth_hiz_from_depth: wgpu::RenderPipeline,
    pub(crate) depth_hiz_from_hiz: wgpu::RenderPipeline,
    pub(crate) ssr: wgpu::RenderPipeline,
    pub(crate) ssr_composite: wgpu::RenderPipeline,
    pub(crate) ssr_composite_depth: wgpu::RenderPipeline,
    pub(crate) cab_composite: wgpu::RenderPipeline,
    pub(crate) cab_composite_depth: wgpu::RenderPipeline,
}

/// Lazily compiled Desktop half-res GTAO + separable bilateral blur pipelines.
pub(crate) struct GtaoPipelines {
    pub(crate) gtao: wgpu::RenderPipeline,
    pub(crate) blur_h: wgpu::RenderPipeline,
    pub(crate) blur_v: wgpu::RenderPipeline,
}

/// Lazily compiled HDR Bloom downsample & additive tent upsample pipelines.
pub(crate) struct BloomPipelines {
    pub(crate) downsample_first: wgpu::RenderPipeline,
    pub(crate) downsample_mip: wgpu::RenderPipeline,
    pub(crate) upsample: wgpu::RenderPipeline,
}

/// Lazily compiled depth-only CSM & Spotlight Shadow Atlas pipelines.
pub(crate) struct ShadowPipelines {
    pub(crate) opaque_none: wgpu::RenderPipeline,
    pub(crate) opaque_cw: wgpu::RenderPipeline,
    pub(crate) cutout_none: wgpu::RenderPipeline,
    pub(crate) cutout_cw: wgpu::RenderPipeline,
    pub(crate) spot_opaque_none: wgpu::RenderPipeline,
    pub(crate) spot_opaque_cw: wgpu::RenderPipeline,
    pub(crate) spot_cutout_none: wgpu::RenderPipeline,
    pub(crate) spot_cutout_cw: wgpu::RenderPipeline,
    pub(crate) spot_tile_clear: wgpu::RenderPipeline,
}

/// Single incremental PSO compilation task queued for progressive loading-screen warmup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WarmupTask {
    LightCull,
    Shadows,
    DepthResolve,
    Gtao,
    Ssr,
    Bloom,
    Fxaa,
    Scene(ScenePipelineKey),
    Prepass(PrepassPipelineKey),
    EnvProbe1x(ScenePipelineKey),
}

/// Owns all compiled shader modules, bind group layouts, pipeline layouts, and cached pipelines.
pub(crate) struct FramePipeline {
    supports_depth_clip_control: bool,
    pub(crate) scene_shader: wgpu::ShaderModule,
    pub(crate) scene_frame_bgl: wgpu::BindGroupLayout,
    pub(crate) scene_tex_bgl: wgpu::BindGroupLayout,
    pub(crate) scene_obj_mat_bgl: wgpu::BindGroupLayout,
    pub(crate) scene_pipeline_layout: wgpu::PipelineLayout,
    pub(crate) scene_pipelines: BTreeMap<ScenePipelineKey, wgpu::RenderPipeline>,
    pub(crate) env_probe_pipelines: BTreeMap<ScenePipelineKey, wgpu::RenderPipeline>,

    pub(crate) prepass_shader: Option<wgpu::ShaderModule>,
    pub(crate) prepass_frame_bgl: wgpu::BindGroupLayout,
    pub(crate) prepass_pipeline_layout: wgpu::PipelineLayout,
    pub(crate) prepass_pipelines: BTreeMap<PrepassPipelineKey, wgpu::RenderPipeline>,

    pub(crate) depth_resolve_bgl: wgpu::BindGroupLayout,
    pub(crate) depth_resolve_pipeline: Option<wgpu::RenderPipeline>,

    pub(crate) depth_hiz_from_depth_bgl: wgpu::BindGroupLayout,
    pub(crate) depth_hiz_from_hiz_bgl: wgpu::BindGroupLayout,
    pub(crate) ssr_bgl: wgpu::BindGroupLayout,
    pub(crate) ssr_composite_bgl: wgpu::BindGroupLayout,
    pub(crate) ssr_pipelines: Option<SsrPipelines>,

    pub(crate) gtao_bgl: wgpu::BindGroupLayout,
    pub(crate) gtao_blur_bgl: wgpu::BindGroupLayout,
    pub(crate) gtao_pipelines: Option<GtaoPipelines>,

    pub(crate) single_tex_pl: wgpu::PipelineLayout,
    pub(crate) bloom_pipelines: Option<BloomPipelines>,
    pub(crate) resolve_post_uniform_bgl: wgpu::BindGroupLayout,
    pub(crate) resolve_post_tex_bgl: wgpu::BindGroupLayout,
    pub(crate) resolve_post_pipeline: wgpu::RenderPipeline,
    pub(crate) fxaa_pipeline: Option<wgpu::RenderPipeline>,

    pub(crate) light_cull_bgl: wgpu::BindGroupLayout,
    pub(crate) light_cull_pipeline: Option<wgpu::ComputePipeline>,

    pub(crate) shadow_pass_bgl: wgpu::BindGroupLayout,
    pub(crate) shadow_obj_bgl: wgpu::BindGroupLayout,
    pub(crate) shadow_pipelines: Option<ShadowPipelines>,
    pub(crate) spot_atlas_preview_bgl: wgpu::BindGroupLayout,
    pub(crate) spot_atlas_preview_pipeline: Option<wgpu::RenderPipeline>,

    pub(crate) warmup_queue: VecDeque<WarmupTask>,

    pub(crate) ui_2d_shader: wgpu::ShaderModule,
    pub(crate) ui_2d_uniform_bgl: wgpu::BindGroupLayout,
    pub(crate) ui_2d_pipeline_layout: wgpu::PipelineLayout,
    pub(crate) ui_2d_hdr_opaque: wgpu::RenderPipeline,
    pub(crate) ui_2d_hdr_blend: wgpu::RenderPipeline,
    pub(crate) ui_2d_hdr_1x_opaque: wgpu::RenderPipeline,
    pub(crate) ui_2d_hdr_1x_blend: wgpu::RenderPipeline,
    pub(crate) ui_2d_ldr_opaque: wgpu::RenderPipeline,
    pub(crate) ui_2d_ldr_blend: wgpu::RenderPipeline,

    pub(crate) clear_shader: wgpu::ShaderModule,
    pub(crate) clear_uniform_bgl: wgpu::BindGroupLayout,
    pub(crate) clear_pipeline_layout: wgpu::PipelineLayout,
    pub(crate) clear_color_pipeline: wgpu::RenderPipeline,
    pub(crate) clear_depth_pipeline: wgpu::RenderPipeline,
    pub(crate) clear_both_pipeline: wgpu::RenderPipeline,
    pub(crate) env_probe_clear_color_pipeline: wgpu::RenderPipeline,
    pub(crate) env_probe_clear_depth_pipeline: wgpu::RenderPipeline,
    pub(crate) env_probe_clear_both_pipeline: wgpu::RenderPipeline,

    pub(crate) blit_shader: wgpu::ShaderModule,
    pub(crate) blit_uniform_bgl: wgpu::BindGroupLayout,
    pub(crate) blit_tex_bgl: wgpu::BindGroupLayout,
    pub(crate) blit_pipeline_layout: wgpu::PipelineLayout,
    pub(crate) blit_hdr_msaa_pipeline: Option<wgpu::RenderPipeline>,
    pub(crate) blit_env_mip_pipeline: wgpu::RenderPipeline,
    pub(crate) blit_readback_pipeline: wgpu::RenderPipeline,
    pub(crate) blit_glass_srgb_pipeline: wgpu::RenderPipeline,
    pub(crate) present_pipelines: Vec<(wgpu::TextureFormat, wgpu::RenderPipeline)>,

    pub(crate) overlay_uniform_bgl: wgpu::BindGroupLayout,
    pub(crate) overlay_tex_bgl: wgpu::BindGroupLayout,
    pub(crate) overlay_pipeline: wgpu::RenderPipeline,
}

impl FramePipeline {
    pub(crate) fn new(
        device: &wgpu::Device,
        msaa_samples: u32,
        supports_depth_clip_control: bool,
    ) -> Self {
        // 1. Main 3D linear-HDR scene shader + 3 stage-split bind group layouts.
        let scene_src = scene_3d_wgsl();
        let scene_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-scene-3d-wgsl"),
            source: wgpu::ShaderSource::Wgsl(scene_src.into()),
        });
        let scene_frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-scene-frame-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(FRAME_UNIFORMS_SIZE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(GPU_LIGHT_SIZE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(4),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(SHADOW_UNIFORMS_SIZE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(SPOT_SHADOW_UNIFORMS_SIZE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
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
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let scene_obj_mat_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-scene-obj-mat-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(OBJECT_INSTANCE_SIZE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(MATERIAL_UNIFORMS_SIZE),
                    },
                    count: None,
                },
            ],
        });
        let scene_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("openkor-scene-pl"),
                bind_group_layouts: &[
                    Some(&scene_frame_bgl),
                    Some(&scene_tex_bgl),
                    Some(&scene_obj_mat_bgl),
                ],
                immediate_size: 0,
            });

        // 1a. Optional Desktop Depth + Compact Normal/Roughness Prepass layouts (shader lazy).
        let prepass_frame_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-prepass-frame-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(FRAME_UNIFORMS_SIZE),
                },
                count: None,
            }],
        });
        let prepass_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("openkor-prepass-pl"),
                bind_group_layouts: &[
                    Some(&prepass_frame_bgl),
                    Some(&scene_tex_bgl),
                    Some(&scene_obj_mat_bgl),
                ],
                immediate_size: 0,
            });

        // 1a2. Single-pass MSAA Depth32Float -> 1x Depth32Float resolve layout (pipeline lazy).
        let depth_resolve_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-depth-resolve-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: true,
                },
                count: None,
            }],
        });

        // 1a2b. Conservative Reversed-Z Max-Z Hi-Z & Desktop SSR layouts (pipelines lazy).
        let depth_hiz_from_depth_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("openkor-depth-hiz-from-depth-bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });
        let depth_hiz_from_hiz_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("openkor-depth-hiz-from-hiz-bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                }],
            });

        let ssr_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-ssr-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(SSR_UNIFORMS_SIZE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::Cube,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let ssr_composite_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-ssr-composite-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(SSR_UNIFORMS_SIZE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });

        // 1b. Analytical 3D cluster light-culling COMPUTE-only bind group layout (pipeline lazy).
        let light_cull_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-light-cull-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(CULL_UNIFORMS_SIZE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(GPU_LIGHT_SIZE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(4),
                    },
                    count: None,
                },
            ],
        });

        // 1c. Depth-only CSM & Spotlight shadow bind group layouts (pipelines lazy).
        let shadow_pass_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-shadow-pass-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(SHADOW_PASS_UNIFORMS_SIZE),
                },
                count: None,
            }],
        });
        let shadow_obj_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-shadow-obj-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: NonZeroU64::new(OBJECT_INSTANCE_SIZE),
                },
                count: None,
            }],
        });
        let spot_atlas_preview_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("openkor-spot-atlas-preview-bgl"),
                entries: &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: false,
                            min_binding_size: NonZeroU64::new(SPOT_SHADOW_UNIFORMS_SIZE),
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 1,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Depth,
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                ],
            });

        // 2. Dedicated 2D UI / HUD / sprite shader & dual HDR/LDR pipelines.
        let ui_2d_src = ui_2d_wgsl();
        let ui_2d_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-ui-2d-wgsl"),
            source: wgpu::ShaderSource::Wgsl(ui_2d_src.into()),
        });
        let ui_2d_uniform_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-ui-2d-uniform-bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: NonZeroU64::new(UI_2D_UNIFORMS_SIZE),
                },
                count: None,
            }],
        });
        let ui_2d_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("openkor-ui-2d-pl"),
                bind_group_layouts: &[Some(&ui_2d_uniform_bgl), Some(&scene_tex_bgl)],
                immediate_size: 0,
            });
        let ui_2d_hdr_opaque = create_ui_2d_pipeline(
            device,
            &ui_2d_pipeline_layout,
            &ui_2d_shader,
            true,
            false,
            msaa_samples,
        );
        let ui_2d_hdr_blend = create_ui_2d_pipeline(
            device,
            &ui_2d_pipeline_layout,
            &ui_2d_shader,
            true,
            true,
            msaa_samples,
        );
        let ui_2d_hdr_1x_opaque = create_ui_2d_pipeline(
            device,
            &ui_2d_pipeline_layout,
            &ui_2d_shader,
            true,
            false,
            1,
        );
        let ui_2d_hdr_1x_blend =
            create_ui_2d_pipeline(device, &ui_2d_pipeline_layout, &ui_2d_shader, true, true, 1);
        let ui_2d_ldr_opaque = create_ui_2d_pipeline(
            device,
            &ui_2d_pipeline_layout,
            &ui_2d_shader,
            false,
            false,
            1,
        );
        let ui_2d_ldr_blend = create_ui_2d_pipeline(
            device,
            &ui_2d_pipeline_layout,
            &ui_2d_shader,
            false,
            true,
            1,
        );

        // 3. Clear shader & 3 write-mask pipelines.
        let clear_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-clear-wgsl"),
            source: wgpu::ShaderSource::Wgsl(clear_wgsl().into()),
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
            device,
            &clear_pipeline_layout,
            &clear_shader,
            true,
            false,
            msaa_samples,
        );
        let clear_depth_pipeline = create_clear_pipeline(
            device,
            &clear_pipeline_layout,
            &clear_shader,
            false,
            true,
            msaa_samples,
        );
        let clear_both_pipeline = create_clear_pipeline(
            device,
            &clear_pipeline_layout,
            &clear_shader,
            true,
            true,
            msaa_samples,
        );
        let env_probe_clear_color_pipeline = create_clear_pipeline(
            device,
            &clear_pipeline_layout,
            &clear_shader,
            true,
            false,
            1,
        );
        let env_probe_clear_depth_pipeline = create_clear_pipeline(
            device,
            &clear_pipeline_layout,
            &clear_shader,
            false,
            true,
            1,
        );
        let env_probe_clear_both_pipeline =
            create_clear_pipeline(device, &clear_pipeline_layout, &clear_shader, true, true, 1);

        // 4. Resolve / Blit shader & pipelines.
        let blit_src = resolve_blit_wgsl();
        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-resolve-blit-wgsl"),
            source: wgpu::ShaderSource::Wgsl(blit_src.into()),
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
                device,
                &blit_pipeline_layout,
                &blit_shader,
                SCENE_HDR_FORMAT,
                true,
                msaa_samples,
            )
        });
        let blit_env_mip_pipeline = create_blit_pipeline(
            device,
            &blit_pipeline_layout,
            &blit_shader,
            SCENE_HDR_FORMAT,
            false,
            1,
        );
        let blit_readback_pipeline = create_blit_pipeline(
            device,
            &blit_pipeline_layout,
            &blit_shader,
            SCENE_LDR_FORMAT,
            false,
            1,
        );
        let blit_glass_srgb_pipeline = create_blit_pipeline(
            device,
            &blit_pipeline_layout,
            &blit_shader,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            false,
            1,
        );

        // 5. Overlay shader, layouts, pipeline.
        let overlay_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-overlay-wgsl"),
            source: wgpu::ShaderSource::Wgsl(overlay_wgsl().into()),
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
            create_overlay_pipeline(device, &overlay_pipeline_layout, &overlay_shader);

        // 6. Phase 6.1 post-processing layouts (optional GTAO/Bloom/FXAA shaders compiled lazily
        //    on demand or during active-preset loading warmup; ResolvePost stays eager).
        let gtao_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-gtao-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(GTAO_UNIFORMS_SIZE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let gtao_blur_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("openkor-gtao-blur-bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: NonZeroU64::new(GTAO_UNIFORMS_SIZE),
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let single_tex_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-post-single-tex-pl"),
            bind_group_layouts: &[Some(&blit_tex_bgl)],
            immediate_size: 0,
        });

        let resolve_post_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-resolve-post-wgsl"),
            source: wgpu::ShaderSource::Wgsl(resolve_post_wgsl().into()),
        });
        let resolve_post_uniform_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("openkor-resolve-post-ub-bgl"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: NonZeroU64::new(RESOLVE_POST_UNIFORMS_SIZE),
                    },
                    count: None,
                }],
            });
        let resolve_post_tex_bgl =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("openkor-resolve-post-tex-bgl"),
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
                        ty: wgpu::BindingType::Texture {
                            sample_type: wgpu::TextureSampleType::Float { filterable: true },
                            view_dimension: wgpu::TextureViewDimension::D2,
                            multisampled: false,
                        },
                        count: None,
                    },
                    wgpu::BindGroupLayoutEntry {
                        binding: 2,
                        visibility: wgpu::ShaderStages::FRAGMENT,
                        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                        count: None,
                    },
                ],
            });
        let resolve_post_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-resolve-post-pl"),
            bind_group_layouts: &[Some(&resolve_post_uniform_bgl), Some(&resolve_post_tex_bgl)],
            immediate_size: 0,
        });
        let resolve_post_pipeline = create_fullscreen_pso(
            device,
            "openkor-resolve-post-pso",
            &resolve_post_pl,
            &resolve_post_shader,
            "fs_main",
            SCENE_LDR_FORMAT,
            None,
        );

        Self {
            supports_depth_clip_control,
            scene_shader,
            scene_frame_bgl,
            scene_tex_bgl,
            scene_obj_mat_bgl,
            scene_pipeline_layout,
            scene_pipelines: BTreeMap::new(),
            env_probe_pipelines: BTreeMap::new(),
            prepass_shader: None,
            prepass_frame_bgl,
            prepass_pipeline_layout,
            prepass_pipelines: BTreeMap::new(),
            depth_resolve_bgl,
            depth_resolve_pipeline: None,
            depth_hiz_from_depth_bgl,
            depth_hiz_from_hiz_bgl,
            ssr_bgl,
            ssr_composite_bgl,
            ssr_pipelines: None,
            gtao_bgl,
            gtao_blur_bgl,
            gtao_pipelines: None,
            single_tex_pl,
            bloom_pipelines: None,
            resolve_post_uniform_bgl,
            resolve_post_tex_bgl,
            resolve_post_pipeline,
            fxaa_pipeline: None,
            light_cull_bgl,
            light_cull_pipeline: None,
            shadow_pass_bgl,
            shadow_obj_bgl,
            shadow_pipelines: None,
            spot_atlas_preview_bgl,
            spot_atlas_preview_pipeline: None,
            warmup_queue: VecDeque::new(),
            ui_2d_shader,
            ui_2d_uniform_bgl,
            ui_2d_pipeline_layout,
            ui_2d_hdr_opaque,
            ui_2d_hdr_blend,
            ui_2d_hdr_1x_opaque,
            ui_2d_hdr_1x_blend,
            ui_2d_ldr_opaque,
            ui_2d_ldr_blend,
            clear_shader,
            clear_uniform_bgl,
            clear_pipeline_layout,
            clear_color_pipeline,
            clear_depth_pipeline,
            clear_both_pipeline,
            env_probe_clear_color_pipeline,
            env_probe_clear_depth_pipeline,
            env_probe_clear_both_pipeline,
            blit_shader,
            blit_uniform_bgl,
            blit_tex_bgl,
            blit_pipeline_layout,
            blit_hdr_msaa_pipeline,
            blit_env_mip_pipeline,
            blit_readback_pipeline,
            blit_glass_srgb_pipeline,
            present_pipelines: Vec::new(),
            overlay_uniform_bgl,
            overlay_tex_bgl,
            overlay_pipeline,
        }
    }

    /// Rebuilds MSAA-dependent HDR pipelines when `msaa_samples` changes while leaving
    /// `1×` LDR and present pipelines untouched.
    pub(crate) fn rebuild_for_msaa(&mut self, device: &wgpu::Device, sample_count: u32) {
        self.clear_color_pipeline = create_clear_pipeline(
            device,
            &self.clear_pipeline_layout,
            &self.clear_shader,
            true,
            false,
            sample_count,
        );
        self.clear_depth_pipeline = create_clear_pipeline(
            device,
            &self.clear_pipeline_layout,
            &self.clear_shader,
            false,
            true,
            sample_count,
        );
        self.clear_both_pipeline = create_clear_pipeline(
            device,
            &self.clear_pipeline_layout,
            &self.clear_shader,
            true,
            true,
            sample_count,
        );
        self.blit_hdr_msaa_pipeline = (sample_count > 1).then(|| {
            create_blit_pipeline(
                device,
                &self.blit_pipeline_layout,
                &self.blit_shader,
                SCENE_HDR_FORMAT,
                true,
                sample_count,
            )
        });
        self.ui_2d_hdr_opaque = create_ui_2d_pipeline(
            device,
            &self.ui_2d_pipeline_layout,
            &self.ui_2d_shader,
            true,
            false,
            sample_count,
        );
        self.ui_2d_hdr_blend = create_ui_2d_pipeline(
            device,
            &self.ui_2d_pipeline_layout,
            &self.ui_2d_shader,
            true,
            true,
            sample_count,
        );
        self.scene_pipelines.clear();
        self.prepass_pipelines.clear();
        self.warmup_queue.clear();
    }

    /// Lazily compiles `light_cull.wgsl` compute pipeline on first Clustered Forward+ use.
    pub(crate) fn ensure_light_cull_pipeline(&mut self, device: &wgpu::Device) {
        if self.light_cull_pipeline.is_some() {
            return;
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-light-cull-wgsl"),
            source: wgpu::ShaderSource::Wgsl(light_cull_wgsl().into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-light-cull-pl"),
            bind_group_layouts: &[Some(&self.light_cull_bgl)],
            immediate_size: 0,
        });
        self.light_cull_pipeline = Some(device.create_compute_pipeline(
            &wgpu::ComputePipelineDescriptor {
                label: Some("openkor-light-cull-pipeline"),
                layout: Some(&pl),
                module: &shader,
                entry_point: Some("cs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            },
        ));
    }

    /// Lazily compiles depth-only CSM & Spot Shadow Atlas pipelines on first shadow use.
    pub(crate) fn ensure_shadow_pipelines(&mut self, device: &wgpu::Device) {
        if self.shadow_pipelines.is_some() {
            return;
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-shadow-depth-wgsl"),
            source: wgpu::ShaderSource::Wgsl(shadow_depth_wgsl().into()),
        });
        let opaque_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-shadow-opaque-pl"),
            bind_group_layouts: &[Some(&self.shadow_pass_bgl), Some(&self.shadow_obj_bgl)],
            immediate_size: 0,
        });
        let cutout_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-shadow-cutout-pl"),
            bind_group_layouts: &[
                Some(&self.shadow_pass_bgl),
                Some(&self.shadow_obj_bgl),
                Some(&self.scene_tex_bgl),
            ],
            immediate_size: 0,
        });
        let clear_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-spot-tile-clear-pl"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let spot_tile_clear = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("openkor-spot-tile-clear-pso"),
            layout: Some(&clear_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_clear"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: SCENE_DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: None,
            multiview_mask: None,
            cache: None,
        });
        let clip = self.supports_depth_clip_control;
        self.shadow_pipelines = Some(ShadowPipelines {
            opaque_none: create_shadow_pipeline(
                device, &opaque_pl, &shader, false, None, clip, false,
            ),
            opaque_cw: create_shadow_pipeline(
                device,
                &opaque_pl,
                &shader,
                false,
                Some(wgpu::Face::Back),
                clip,
                false,
            ),
            cutout_none: create_shadow_pipeline(
                device, &cutout_pl, &shader, true, None, clip, false,
            ),
            cutout_cw: create_shadow_pipeline(
                device,
                &cutout_pl,
                &shader,
                true,
                Some(wgpu::Face::Back),
                clip,
                false,
            ),
            spot_opaque_none: create_shadow_pipeline(
                device, &opaque_pl, &shader, false, None, false, true,
            ),
            spot_opaque_cw: create_shadow_pipeline(
                device,
                &opaque_pl,
                &shader,
                false,
                Some(wgpu::Face::Back),
                false,
                true,
            ),
            spot_cutout_none: create_shadow_pipeline(
                device, &cutout_pl, &shader, true, None, false, true,
            ),
            spot_cutout_cw: create_shadow_pipeline(
                device,
                &cutout_pl,
                &shader,
                true,
                Some(wgpu::Face::Back),
                false,
                true,
            ),
            spot_tile_clear,
        });
    }

    /// Lazily compiles the `F11` Shadow Atlas corner debug preview pipeline.
    pub(crate) fn ensure_spot_atlas_preview_pipeline(&mut self, device: &wgpu::Device) {
        if self.spot_atlas_preview_pipeline.is_some() {
            return;
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-spot-atlas-preview-wgsl"),
            source: wgpu::ShaderSource::Wgsl(spot_atlas_preview_wgsl().into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-spot-atlas-preview-pl"),
            bind_group_layouts: &[Some(&self.spot_atlas_preview_bgl)],
            immediate_size: 0,
        });
        self.spot_atlas_preview_pipeline = Some(create_fullscreen_pso(
            device,
            "openkor-spot-atlas-preview-pso",
            &pl,
            &shader,
            "fs_main",
            SCENE_LDR_FORMAT,
            None,
        ));
    }

    /// Lazily compiles MSAA `DepthResolve` pipeline on first Desktop Prepass use.
    pub(crate) fn ensure_depth_resolve_pipeline(&mut self, device: &wgpu::Device) {
        if self.depth_resolve_pipeline.is_some() {
            return;
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-depth-resolve-wgsl"),
            source: wgpu::ShaderSource::Wgsl(depth_resolve_wgsl().into()),
        });
        let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-depth-resolve-pl"),
            bind_group_layouts: &[Some(&self.depth_resolve_bgl)],
            immediate_size: 0,
        });
        self.depth_resolve_pipeline = Some(device.create_render_pipeline(
            &wgpu::RenderPipelineDescriptor {
                label: Some("openkor-depth-resolve-pso"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: SCENE_DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            },
        ));
    }

    /// Lazily compiles Desktop Hi-Z, SSR raymarch, SSR composite, and Cab composite pipelines.
    pub(crate) fn ensure_ssr_pipelines(&mut self, device: &wgpu::Device) {
        if self.ssr_pipelines.is_some() {
            return;
        }
        let hiz_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-depth-hiz-wgsl"),
            source: wgpu::ShaderSource::Wgsl(depth_hiz_wgsl().into()),
        });
        let hiz_depth_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-depth-hiz-from-depth-pl"),
            bind_group_layouts: &[Some(&self.depth_hiz_from_depth_bgl)],
            immediate_size: 0,
        });
        let depth_hiz_from_depth = create_fullscreen_pso(
            device,
            "openkor-depth-hiz-from-depth-pso",
            &hiz_depth_pl,
            &hiz_shader,
            "fs_from_depth",
            wgpu::TextureFormat::R32Float,
            None,
        );
        let hiz_mip_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-depth-hiz-mip-wgsl"),
            source: wgpu::ShaderSource::Wgsl(depth_hiz_mip_wgsl().into()),
        });
        let hiz_mip_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-depth-hiz-from-hiz-pl"),
            bind_group_layouts: &[Some(&self.depth_hiz_from_hiz_bgl)],
            immediate_size: 0,
        });
        let depth_hiz_from_hiz = create_fullscreen_pso(
            device,
            "openkor-depth-hiz-from-hiz-pso",
            &hiz_mip_pl,
            &hiz_mip_shader,
            "fs_from_hiz",
            wgpu::TextureFormat::R32Float,
            None,
        );
        let ssr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-ssr-wgsl"),
            source: wgpu::ShaderSource::Wgsl(ssr_wgsl().into()),
        });
        let ssr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-ssr-pl"),
            bind_group_layouts: &[Some(&self.ssr_bgl)],
            immediate_size: 0,
        });
        let ssr = create_fullscreen_pso(
            device,
            "openkor-ssr-pso",
            &ssr_pl,
            &ssr_shader,
            "fs_main",
            SCENE_HDR_FORMAT,
            None,
        );
        let ssr_comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-ssr-composite-wgsl"),
            source: wgpu::ShaderSource::Wgsl(ssr_composite_wgsl().into()),
        });
        let ssr_comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-ssr-composite-pl"),
            bind_group_layouts: &[Some(&self.ssr_composite_bgl)],
            immediate_size: 0,
        });
        let ssr_blend = Some(wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::SrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        });
        let always_depth = Some(wgpu::DepthStencilState {
            format: SCENE_DEPTH_FORMAT,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });
        let ssr_composite = create_fullscreen_pso_with_depth(
            device,
            "openkor-ssr-composite-pso",
            &ssr_comp_pl,
            &ssr_comp_shader,
            "fs_main",
            SCENE_HDR_FORMAT,
            ssr_blend,
            None,
        );
        let ssr_composite_depth = create_fullscreen_pso_with_depth(
            device,
            "openkor-ssr-composite-depth-pso",
            &ssr_comp_pl,
            &ssr_comp_shader,
            "fs_main",
            SCENE_HDR_FORMAT,
            ssr_blend,
            always_depth.clone(),
        );
        let cab_composite = create_fullscreen_pso_with_depth(
            device,
            "openkor-cab-composite-pso",
            &self.blit_pipeline_layout,
            &self.blit_shader,
            "fs_main",
            SCENE_HDR_FORMAT,
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            None,
        );
        let cab_composite_depth = create_fullscreen_pso_with_depth(
            device,
            "openkor-cab-composite-depth-pso",
            &self.blit_pipeline_layout,
            &self.blit_shader,
            "fs_main",
            SCENE_HDR_FORMAT,
            Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            always_depth,
        );
        self.ssr_pipelines = Some(SsrPipelines {
            depth_hiz_from_depth,
            depth_hiz_from_hiz,
            ssr,
            ssr_composite,
            ssr_composite_depth,
            cab_composite,
            cab_composite_depth,
        });
    }

    /// Lazily compiles Desktop GTAO + bilateral blur pipelines.
    pub(crate) fn ensure_gtao_pipelines(&mut self, device: &wgpu::Device) {
        if self.gtao_pipelines.is_some() {
            return;
        }
        let gtao_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-gtao-wgsl"),
            source: wgpu::ShaderSource::Wgsl(gtao_wgsl().into()),
        });
        let gtao_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-gtao-pl"),
            bind_group_layouts: &[Some(&self.gtao_bgl)],
            immediate_size: 0,
        });
        let gtao = create_fullscreen_pso(
            device,
            "openkor-gtao-pso",
            &gtao_pl,
            &gtao_shader,
            "fs_main",
            wgpu::TextureFormat::R8Unorm,
            None,
        );
        let blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-gtao-blur-wgsl"),
            source: wgpu::ShaderSource::Wgsl(gtao_blur_wgsl().into()),
        });
        let blur_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-gtao-blur-pl"),
            bind_group_layouts: &[Some(&self.gtao_blur_bgl)],
            immediate_size: 0,
        });
        let blur_h = create_fullscreen_pso(
            device,
            "openkor-gtao-blur-h-pso",
            &blur_pl,
            &blur_shader,
            "fs_blur_h",
            wgpu::TextureFormat::R8Unorm,
            None,
        );
        let blur_v = create_fullscreen_pso(
            device,
            "openkor-gtao-blur-v-pso",
            &blur_pl,
            &blur_shader,
            "fs_blur_v",
            wgpu::TextureFormat::R8Unorm,
            None,
        );
        self.gtao_pipelines = Some(GtaoPipelines {
            gtao,
            blur_h,
            blur_v,
        });
    }

    /// Lazily compiles HDR Bloom downsample & upsample pipelines.
    pub(crate) fn ensure_bloom_pipelines(&mut self, device: &wgpu::Device) {
        if self.bloom_pipelines.is_some() {
            return;
        }
        let down_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-bloom-downsample-wgsl"),
            source: wgpu::ShaderSource::Wgsl(bloom_downsample_wgsl().into()),
        });
        let downsample_first = create_fullscreen_pso(
            device,
            "openkor-bloom-down-first-pso",
            &self.single_tex_pl,
            &down_shader,
            "fs_downsample_first",
            SCENE_HDR_FORMAT,
            None,
        );
        let downsample_mip = create_fullscreen_pso(
            device,
            "openkor-bloom-down-mip-pso",
            &self.single_tex_pl,
            &down_shader,
            "fs_downsample_mip",
            SCENE_HDR_FORMAT,
            None,
        );
        let up_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-bloom-upsample-wgsl"),
            source: wgpu::ShaderSource::Wgsl(bloom_upsample_wgsl().into()),
        });
        let upsample = create_fullscreen_pso(
            device,
            "openkor-bloom-up-pso",
            &self.single_tex_pl,
            &up_shader,
            "fs_upsample",
            SCENE_HDR_FORMAT,
            Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                },
            }),
        );
        self.bloom_pipelines = Some(BloomPipelines {
            downsample_first,
            downsample_mip,
            upsample,
        });
    }

    /// Lazily compiles the 1× 3D-only FXAA 3.11 pipeline.
    pub(crate) fn ensure_fxaa_pipeline(&mut self, device: &wgpu::Device) {
        if self.fxaa_pipeline.is_some() {
            return;
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-fxaa-wgsl"),
            source: wgpu::ShaderSource::Wgsl(fxaa_wgsl().into()),
        });
        self.fxaa_pipeline = Some(create_fullscreen_pso(
            device,
            "openkor-fxaa-pso",
            &self.single_tex_pl,
            &shader,
            "fs_main",
            SCENE_LDR_FORMAT,
            None,
        ));
    }

    /// Ensures the optional Desktop Depth + Normal/Roughness Prepass `RenderPipeline` for `key` is cached.
    pub(crate) fn ensure_prepass_pipeline(
        &mut self,
        device: &wgpu::Device,
        key: PrepassPipelineKey,
        msaa_samples: u32,
    ) {
        if self.prepass_pipelines.contains_key(&key) {
            return;
        }
        let prepass_shader = self.prepass_shader.get_or_insert_with(|| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("openkor-prepass-wgsl"),
                source: wgpu::ShaderSource::Wgsl(prepass_wgsl().into()),
            })
        });
        let cull_mode = match key.cull_mode {
            1 => Some(wgpu::Face::Back),
            2 => Some(wgpu::Face::Front),
            _ => None,
        };
        let depth_compare = match key.z_func {
            1 => wgpu::CompareFunction::Never,
            2 => wgpu::CompareFunction::Greater,
            3 => wgpu::CompareFunction::Equal,
            4 => wgpu::CompareFunction::GreaterEqual,
            5 => wgpu::CompareFunction::Less,
            6 => wgpu::CompareFunction::NotEqual,
            7 => wgpu::CompareFunction::LessEqual,
            _ => wgpu::CompareFunction::Always,
        };
        let strip_index_format = if key.strip_indexed {
            Some(wgpu::IndexFormat::Uint32)
        } else {
            None
        };
        let eff_a2c = key.alpha_to_coverage && msaa_samples > 1;
        let eff_may_discard = key.may_discard && !eff_a2c;
        let frag_constants = [
            ("ALPHA_TO_COVERAGE", if eff_a2c { 1.0 } else { 0.0 }),
            ("MAY_DISCARD", if eff_may_discard { 1.0 } else { 0.0 }),
            ("HAS_PBR_MAPS", if key.has_pbr_maps { 1.0 } else { 0.0 }),
        ];
        let pl = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("openkor-prepass-pso"),
            layout: Some(&self.prepass_pipeline_layout),
            vertex: wgpu::VertexState {
                module: prepass_shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(VERTEX_3D_BUFFER_LAYOUT)],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: key.topology.to_wgpu(),
                strip_index_format,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode,
                unclipped_depth: false,
                polygon_mode: if key.wireframe {
                    wgpu::PolygonMode::Line
                } else {
                    wgpu::PolygonMode::Fill
                },
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: SCENE_DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(depth_compare),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: msaa_samples,
                mask: !0,
                alpha_to_coverage_enabled: eff_a2c,
            },
            fragment: Some(wgpu::FragmentState {
                module: prepass_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: PREPASS_NORMAL_ROUGH_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &frag_constants,
                    zero_initialize_workgroup_memory: true,
                },
            }),
            multiview_mask: None,
            cache: None,
        });
        self.prepass_pipelines.insert(key, pl);
    }

    /// Ensures the 3D scene `RenderPipeline` for `key` is compiled and cached.
    pub(crate) fn ensure_scene_pipeline(
        &mut self,
        device: &wgpu::Device,
        key: ScenePipelineKey,
        msaa_samples: u32,
    ) {
        if self.scene_pipelines.contains_key(&key) {
            return;
        }
        let pl = self.create_scene_pipeline_for_msaa(device, key, msaa_samples);
        self.scene_pipelines.insert(key, pl);
    }

    /// Ensures the `1×` `Rgba16Float` `EnvProbe` `RenderPipeline` for `key` is compiled and cached.
    pub(crate) fn ensure_env_probe_pipeline(
        &mut self,
        device: &wgpu::Device,
        key: ScenePipelineKey,
    ) {
        if self.env_probe_pipelines.contains_key(&key) {
            return;
        }
        let pl = self.create_scene_pipeline_for_msaa(device, key, 1);
        self.env_probe_pipelines.insert(key, pl);
    }

    fn create_scene_pipeline_for_msaa(
        &self,
        device: &wgpu::Device,
        key: ScenePipelineKey,
        msaa_samples: u32,
    ) -> wgpu::RenderPipeline {
        let cull_mode = match key.cull_mode {
            1 => Some(wgpu::Face::Back),
            2 => Some(wgpu::Face::Front),
            _ => None,
        };
        let depth_compare = match key.z_func {
            1 => wgpu::CompareFunction::Never,
            2 => wgpu::CompareFunction::Greater,
            3 => wgpu::CompareFunction::Equal,
            4 => wgpu::CompareFunction::GreaterEqual,
            5 => wgpu::CompareFunction::Less,
            6 => wgpu::CompareFunction::NotEqual,
            7 => wgpu::CompareFunction::LessEqual,
            _ => wgpu::CompareFunction::Always,
        };
        let blend = if key.blend_enable {
            let alpha_blend = if key.dst_blend == NormBlendFactor::One {
                // Additive blends (SrcAlpha/One, One/One): keep destination alpha untouched so
                // premultiplied CabMsaa compositing never darkens the world behind additive glows.
                wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::Zero,
                    dst_factor: wgpu::BlendFactor::One,
                    operation: wgpu::BlendOperation::Add,
                }
            } else if key.src_blend == NormBlendFactor::SrcAlpha
                && key.dst_blend == NormBlendFactor::OneMinusSrcAlpha
            {
                // Porter-Duff Over alpha accumulation (`src_a + (1 - src_a) * dst_a`) so
                // translucent cab glass composites cleanly with premultiplied alpha over scene_hdr.
                wgpu::BlendComponent {
                    src_factor: wgpu::BlendFactor::One,
                    dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                    operation: wgpu::BlendOperation::Add,
                }
            } else {
                wgpu::BlendComponent {
                    src_factor: key.src_blend.to_wgpu(),
                    dst_factor: key.dst_blend.to_wgpu(),
                    operation: wgpu::BlendOperation::Add,
                }
            };
            Some(wgpu::BlendState {
                color: wgpu::BlendComponent {
                    src_factor: key.src_blend.to_wgpu(),
                    dst_factor: key.dst_blend.to_wgpu(),
                    operation: wgpu::BlendOperation::Add,
                },
                alpha: alpha_blend,
            })
        } else {
            None
        };
        let bias = if key.decal_depth_bias {
            // Positive Reversed-Z depth bias tuned for `Depth32Float` (near = 1.0, far = 0.0).
            wgpu::DepthBiasState {
                constant: 4,
                slope_scale: 1.5,
                clamp: 0.0,
            }
        } else {
            wgpu::DepthBiasState::default()
        };
        let strip_index_format = if key.strip_indexed {
            Some(wgpu::IndexFormat::Uint32)
        } else {
            None
        };
        let eff_a2c = key.alpha_to_coverage && msaa_samples > 1;
        let eff_may_discard = key.may_discard && !eff_a2c;
        let force_opaque_alpha = !key.blend_enable && !eff_a2c;
        let frag_constants = [
            ("ALPHA_TO_COVERAGE", if eff_a2c { 1.0 } else { 0.0 }),
            ("MAY_DISCARD", if eff_may_discard { 1.0 } else { 0.0 }),
            ("SHADING_MODE", f64::from(key.shading_mode)),
            ("SHADOWS_ON", if key.shadows_on { 1.0 } else { 0.0 }),
            ("DEBUG_VIEW_ON", if key.debug_view_on { 1.0 } else { 0.0 }),
            ("REFLECTIONS_ON", if key.reflections_on { 1.0 } else { 0.0 }),
            (
                "FORCE_OPAQUE_ALPHA",
                if force_opaque_alpha { 1.0 } else { 0.0 },
            ),
            ("HAS_PBR_MAPS", if key.has_pbr_maps { 1.0 } else { 0.0 }),
        ];

        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("openkor-scene-pso"),
            layout: Some(&self.scene_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &self.scene_shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(VERTEX_3D_BUFFER_LAYOUT)],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            primitive: wgpu::PrimitiveState {
                topology: key.topology.to_wgpu(),
                strip_index_format,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode,
                unclipped_depth: false,
                polygon_mode: if key.wireframe {
                    wgpu::PolygonMode::Line
                } else {
                    wgpu::PolygonMode::Fill
                },
                conservative: false,
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: SCENE_DEPTH_FORMAT,
                depth_write_enabled: Some(key.z_write_enable),
                depth_compare: Some(depth_compare),
                stencil: wgpu::StencilState::default(),
                bias,
            }),
            multisample: wgpu::MultisampleState {
                count: msaa_samples,
                mask: !0,
                alpha_to_coverage_enabled: eff_a2c,
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.scene_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: SCENE_HDR_FORMAT,
                    blend,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &frag_constants,
                    zero_initialize_workgroup_memory: true,
                },
            }),
            multiview_mask: None,
            cache: None,
        })
    }

    /// Ensures a swapchain present pipeline for `surf_format` is cached and returns it.
    pub(crate) fn ensure_present_pipeline(
        &mut self,
        device: &wgpu::Device,
        surf_format: wgpu::TextureFormat,
    ) -> &wgpu::RenderPipeline {
        if !self
            .present_pipelines
            .iter()
            .any(|(f, _)| *f == surf_format)
        {
            let pl = create_blit_pipeline(
                device,
                &self.blit_pipeline_layout,
                &self.blit_shader,
                surf_format,
                false,
                1,
            );
            self.present_pipelines.push((surf_format, pl));
        }
        self.present_pipelines
            .iter()
            .find(|(f, _)| *f == surf_format)
            .map(|(_, pl)| pl)
            .expect("present pipeline cached")
    }

    /// Queues deduplicated, un-cached optional & 3D scene PSO compilation tasks for the active
    /// preset so `loading.rs` can compile them incrementally across loading frames without stalling.
    ///
    /// Returns the total number of queued tasks still needing compilation.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn enqueue_warmup_tasks(
        &mut self,
        msaa_samples: u32,
        shadows_enabled: bool,
        reflections_enabled: bool,
        desktop_prepass_active: bool,
        desktop_ssr_active: bool,
        gtao_enabled: bool,
        bloom_enabled: bool,
        fxaa_enabled: bool,
        opts: WarmupOptions,
    ) -> usize {
        self.warmup_queue.clear();
        let le = CompareFunc::LessEqual as u8;
        let always = CompareFunc::Always as u8;
        let world_shading_mode: u8 = if opts.classic_mode { 1 } else { 2 };
        let alpha_blend = Some((NormBlendFactor::SrcAlpha, NormBlendFactor::OneMinusSrcAlpha));
        let add_src_alpha = Some((NormBlendFactor::SrcAlpha, NormBlendFactor::One));
        let add_one = Some((NormBlendFactor::One, NormBlendFactor::One));

        let mk_key = |topology: GpuTopology,
                      cull_mode: u8,
                      z_write_enable: bool,
                      z_func: u8,
                      decal_depth_bias: bool,
                      alpha_to_coverage: bool,
                      blend: Option<(NormBlendFactor, NormBlendFactor)>,
                      may_discard: bool,
                      shading_mode: u8,
                      shadows_on: bool,
                      reflections_on: bool,
                      has_pbr_maps: bool|
         -> ScenePipelineKey {
            let (blend_enable, src_blend, dst_blend) = match blend {
                Some((s, d)) => (true, s, d),
                None => (false, NormBlendFactor::One, NormBlendFactor::Zero),
            };
            let eff_may_discard = if blend_enable {
                true
            } else {
                may_discard && !alpha_to_coverage
            };
            ScenePipelineKey {
                topology,
                strip_indexed: false,
                cull_mode,
                wireframe: false,
                z_write_enable,
                z_func,
                decal_depth_bias,
                alpha_to_coverage,
                blend_enable,
                src_blend,
                dst_blend,
                may_discard: eff_may_discard,
                shading_mode,
                shadows_on,
                debug_view_on: false,
                reflections_on,
                has_pbr_maps,
            }
        };

        // 0. Optional pass shader bundles needed by the active preset (skipped when unused).
        if !opts.classic_mode && self.light_cull_pipeline.is_none() {
            self.warmup_queue.push_back(WarmupTask::LightCull);
        }
        if shadows_enabled && self.shadow_pipelines.is_none() {
            self.warmup_queue.push_back(WarmupTask::Shadows);
        }
        if desktop_prepass_active && msaa_samples > 1 && self.depth_resolve_pipeline.is_none() {
            self.warmup_queue.push_back(WarmupTask::DepthResolve);
        }
        if desktop_prepass_active && gtao_enabled && self.gtao_pipelines.is_none() {
            self.warmup_queue.push_back(WarmupTask::Gtao);
        }
        if desktop_ssr_active && self.ssr_pipelines.is_none() {
            self.warmup_queue.push_back(WarmupTask::Ssr);
        }
        if bloom_enabled && self.bloom_pipelines.is_none() {
            self.warmup_queue.push_back(WarmupTask::Bloom);
        }
        if fxaa_enabled && msaa_samples == 1 && self.fxaa_pipeline.is_none() {
            self.warmup_queue.push_back(WarmupTask::Fxaa);
        }

        let mut scene_keys: Vec<ScenePipelineKey> = Vec::with_capacity(48);
        let mut prepass_keys: Vec<PrepassPipelineKey> = Vec::with_capacity(12);
        let mut probe_1x_keys: Vec<ScenePipelineKey> = Vec::with_capacity(32);

        let push_scene = |list: &mut Vec<ScenePipelineKey>, k: ScenePipelineKey| {
            if !list.contains(&k) {
                list.push(k);
            }
        };
        let push_prepass = |list: &mut Vec<PrepassPipelineKey>, k: PrepassPipelineKey| {
            if !list.contains(&k) {
                list.push(k);
            }
        };

        // Helper for non-blended Pass 5 world draws: when Desktop Prepass is active, `cull = 0, 1`
        // ALWAYS render with `z_write_enable = false` in Pass 5 + Prepass PSO (skipping dead
        // `z_write_enable = true` duplicates), while mirrors (`cull = 2`) only render in Pass 5
        // (or `PostSsr1x` when SSR is active) with `z_write_enable = true`.
        let push_world_opaque = |scene_keys: &mut Vec<ScenePipelineKey>,
                                 prepass_keys: &mut Vec<PrepassPipelineKey>,
                                 k: ScenePipelineKey| {
            if desktop_prepass_active && k.cull_mode != 2 {
                let mut z_ro = k;
                z_ro.z_write_enable = false;
                push_scene(scene_keys, z_ro);
                push_prepass(prepass_keys, PrepassPipelineKey::from_scene_key(k));
            } else {
                push_scene(scene_keys, k);
            }
        };

        // 1. Opaque & cutout world / vehicle / terrain / unlit meshes (`cull = 0, 1`, plus mirror `cull = 2` when !SSR).
        let world_culls: &[u8] = if desktop_ssr_active {
            &[0, 1]
        } else {
            &[0, 1, 2]
        };
        for &cull in world_culls {
            push_world_opaque(
                &mut scene_keys,
                &mut prepass_keys,
                mk_key(
                    GpuTopology::TriangleList,
                    cull,
                    true,
                    le,
                    false,
                    false,
                    None,
                    false,
                    world_shading_mode,
                    shadows_enabled,
                    reflections_enabled,
                    false,
                ),
            );
            push_world_opaque(
                &mut scene_keys,
                &mut prepass_keys,
                mk_key(
                    GpuTopology::TriangleList,
                    cull,
                    true,
                    le,
                    false,
                    false,
                    None,
                    true,
                    world_shading_mode,
                    shadows_enabled,
                    reflections_enabled,
                    false,
                ),
            );
            if msaa_samples > 1 {
                push_world_opaque(
                    &mut scene_keys,
                    &mut prepass_keys,
                    mk_key(
                        GpuTopology::TriangleList,
                        cull,
                        true,
                        le,
                        false,
                        true,
                        None,
                        false,
                        world_shading_mode,
                        shadows_enabled,
                        reflections_enabled,
                        false,
                    ),
                );
            }
        }
        // Unlit opaque & cutout world meshes (signs, lamps, distant silhouettes: `shading_mode = 0`).
        for cull in [0u8, 1u8] {
            for may_discard in [false, true] {
                push_world_opaque(
                    &mut scene_keys,
                    &mut prepass_keys,
                    mk_key(
                        GpuTopology::TriangleList,
                        cull,
                        true,
                        le,
                        false,
                        false,
                        None,
                        may_discard,
                        0,
                        false,
                        false,
                        false,
                    ),
                );
            }
        }

        // 2. Sky dome & non-Z overlays (`z_func = Always`, `cull = 0, 1`, unlit & Classic sky-lit).
        for cull in [0u8, 1u8] {
            for sm in [0u8, 1u8] {
                push_scene(
                    &mut scene_keys,
                    mk_key(
                        GpuTopology::TriangleList,
                        cull,
                        false,
                        always,
                        false,
                        false,
                        None,
                        false,
                        sm,
                        false,
                        false,
                        false,
                    ),
                );
            }
            push_scene(
                &mut scene_keys,
                mk_key(
                    GpuTopology::TriangleList,
                    cull,
                    false,
                    always,
                    false,
                    false,
                    alpha_blend,
                    true,
                    0,
                    false,
                    false,
                    false,
                ),
            );
            push_scene(
                &mut scene_keys,
                mk_key(
                    GpuTopology::TriangleList,
                    cull,
                    false,
                    always,
                    false,
                    false,
                    alpha_blend,
                    true,
                    1,
                    false,
                    false,
                    false,
                ),
            );
        }

        // 3. Road / shadow decals (`IS_DECAL` depth bias, alpha-blended & additive) + soft translucents.
        //    When `desktop_ssr_active`, soft translucents/decals run in `PostSsr1x` (`1x`), while
        //    Pass 5b `PreSsrEmissive` still draws additive/alpha-blended emissive markers in MSAA.
        let push_translucent = |scene_keys: &mut Vec<ScenePipelineKey>,
                                probe_1x_keys: &mut Vec<ScenePipelineKey>,
                                k: ScenePipelineKey| {
            if desktop_ssr_active {
                push_scene(probe_1x_keys, k);
            } else {
                push_scene(scene_keys, k);
            }
        };
        for cull in [0u8, 1u8] {
            for blend in [alpha_blend, add_src_alpha] {
                push_translucent(
                    &mut scene_keys,
                    &mut probe_1x_keys,
                    mk_key(
                        GpuTopology::TriangleList,
                        cull,
                        false,
                        le,
                        true,
                        false,
                        blend,
                        true,
                        0,
                        false,
                        false,
                        false,
                    ),
                );
            }
            push_translucent(
                &mut scene_keys,
                &mut probe_1x_keys,
                mk_key(
                    GpuTopology::TriangleList,
                    cull,
                    false,
                    le,
                    true,
                    false,
                    alpha_blend,
                    true,
                    world_shading_mode,
                    shadows_enabled,
                    reflections_enabled,
                    false,
                ),
            );
            for blend in [alpha_blend, add_src_alpha, add_one] {
                let k = mk_key(
                    GpuTopology::TriangleList,
                    cull,
                    false,
                    le,
                    false,
                    false,
                    blend,
                    true,
                    0,
                    false,
                    false,
                    false,
                );
                push_translucent(&mut scene_keys, &mut probe_1x_keys, k);
                if desktop_ssr_active {
                    // Pass 5b `PreSsrEmissive` marker/lamp glows draw in MSAA before SSR.
                    push_scene(&mut scene_keys, k);
                }
            }
            // Lit translucent glass / windscreen & Z-writing blended facades (`SolidHighAlpha` / `$$People`).
            for z_write in [false, true] {
                push_translucent(
                    &mut scene_keys,
                    &mut probe_1x_keys,
                    mk_key(
                        GpuTopology::TriangleList,
                        cull,
                        z_write,
                        le,
                        false,
                        false,
                        alpha_blend,
                        true,
                        world_shading_mode,
                        shadows_enabled,
                        reflections_enabled,
                        false,
                    ),
                );
                if z_write {
                    push_translucent(
                        &mut scene_keys,
                        &mut probe_1x_keys,
                        mk_key(
                            GpuTopology::TriangleList,
                            cull,
                            true,
                            le,
                            false,
                            false,
                            alpha_blend,
                            true,
                            0,
                            false,
                            false,
                            false,
                        ),
                    );
                }
            }
        }
        if reflections_enabled && shadows_enabled {
            push_translucent(
                &mut scene_keys,
                &mut probe_1x_keys,
                mk_key(
                    GpuTopology::TriangleList,
                    0,
                    false,
                    le,
                    false,
                    false,
                    alpha_blend,
                    true,
                    0,
                    true,
                    true,
                    false,
                ),
            );
        }

        // 4. 3D Cabin Interior (`ForwardHemi`, `shading_mode = 3`, `shadows_on = false`).
        if !opts.classic_mode {
            for cull in [0u8, 1u8] {
                for z_func in [le, always] {
                    let zw = z_func == le;
                    push_scene(
                        &mut scene_keys,
                        mk_key(
                            GpuTopology::TriangleList,
                            cull,
                            zw,
                            z_func,
                            false,
                            false,
                            None,
                            false,
                            3,
                            false,
                            false,
                            false,
                        ),
                    );
                    push_scene(
                        &mut scene_keys,
                        mk_key(
                            GpuTopology::TriangleList,
                            cull,
                            false,
                            z_func,
                            false,
                            false,
                            alpha_blend,
                            true,
                            3,
                            false,
                            false,
                            false,
                        ),
                    );
                }
                push_scene(
                    &mut scene_keys,
                    mk_key(
                        GpuTopology::TriangleList,
                        cull,
                        true,
                        le,
                        false,
                        false,
                        None,
                        true,
                        3,
                        false,
                        false,
                        false,
                    ),
                );
                // Unlit depth-writing 3D `.glb` cabin meshes (`MirrorGlassL/R`, `Indicator_*`).
                push_scene(
                    &mut scene_keys,
                    mk_key(
                        GpuTopology::TriangleList,
                        cull,
                        true,
                        le,
                        false,
                        false,
                        None,
                        false,
                        0,
                        false,
                        false,
                        false,
                    ),
                );
                if msaa_samples == 1 {
                    push_scene(
                        &mut probe_1x_keys,
                        mk_key(
                            GpuTopology::TriangleList,
                            cull,
                            true,
                            le,
                            false,
                            false,
                            None,
                            false,
                            0,
                            false,
                            false,
                            false,
                        ),
                    );
                }
            }
            // `.glb` 3D cabin `ForwardHemi + HAS_PBR_MAPS` PSOs (opaque, `MASK`, `BLEND + LessEqual`,
            // smooth-alpha `Always`): warmed for non-Classic presets whenever PBR maps are enabled.
            if opts.warm_pbr_maps {
                for cull in [0u8, 1u8] {
                    push_world_opaque(
                        &mut scene_keys,
                        &mut prepass_keys,
                        mk_key(
                            GpuTopology::TriangleList,
                            cull,
                            true,
                            le,
                            false,
                            false,
                            None,
                            false,
                            2,
                            shadows_enabled,
                            reflections_enabled,
                            true,
                        ),
                    );
                    for may_discard in [false, true] {
                        push_scene(
                            &mut scene_keys,
                            mk_key(
                                GpuTopology::TriangleList,
                                cull,
                                true,
                                le,
                                false,
                                false,
                                None,
                                may_discard,
                                3,
                                false,
                                false,
                                true,
                            ),
                        );
                    }
                    // Deviation DEV-051: pre-warm opaque `ForwardHemi` + `HAS_PBR_MAPS`
                    // `z_write = false, Always` PSO for opaque retail CubeMap cabin faces.
                    if cull == 0 {
                        push_scene(
                            &mut scene_keys,
                            mk_key(
                                GpuTopology::TriangleList,
                                cull,
                                false,
                                always,
                                false,
                                false,
                                None,
                                false,
                                3,
                                false,
                                false,
                                true,
                            ),
                        );
                    }
                    // Deviation DEV-046 / DEV-047: pre-warm `ForwardHemi` + `HAS_PBR_MAPS`
                    // blended cabin PSOs (`Always` + `LessEqual`) so PBR interior meshes never hitch.
                    for z_func in [always, le] {
                        push_scene(
                            &mut scene_keys,
                            mk_key(
                                GpuTopology::TriangleList,
                                cull,
                                false,
                                z_func,
                                false,
                                false,
                                alpha_blend,
                                true,
                                3,
                                false,
                                false,
                                true,
                            ),
                        );
                    }
                }
            }
        }

        // 5. `1x` pipelines for `EnvProbe` cubemap faces (`ForwardHemi` + sky + unlit),
        //    offscreen 3D side-mirror RTT passes (`cull = 2` `ForwardHemi` + sky + unlit), and
        //    `PostSsr1x` rear-view mirrors (`cull = 2` sky/opaque/decal/blended + `cull = 0` 3D mirror quads).
        if !opts.classic_mode {
            // 1x `cull = 2` (CCW mirrored projection) `ForwardHemi` side-mirror RTT PSOs.
            for sm in [0u8, 1u8] {
                push_scene(
                    &mut probe_1x_keys,
                    mk_key(
                        GpuTopology::TriangleList,
                        2,
                        false,
                        always,
                        false,
                        false,
                        None,
                        false,
                        sm,
                        false,
                        false,
                        false,
                    ),
                );
            }
            push_scene(
                &mut probe_1x_keys,
                mk_key(
                    GpuTopology::TriangleList,
                    2,
                    false,
                    always,
                    false,
                    false,
                    alpha_blend,
                    true,
                    1,
                    false,
                    false,
                    false,
                ),
            );
            for sm in [0u8, 3u8] {
                for may_discard in [false, true] {
                    push_scene(
                        &mut probe_1x_keys,
                        mk_key(
                            GpuTopology::TriangleList,
                            2,
                            true,
                            le,
                            false,
                            false,
                            None,
                            may_discard,
                            sm,
                            false,
                            false,
                            false,
                        ),
                    );
                }
                push_scene(
                    &mut probe_1x_keys,
                    mk_key(
                        GpuTopology::TriangleList,
                        2,
                        false,
                        le,
                        false,
                        false,
                        alpha_blend,
                        true,
                        sm,
                        false,
                        false,
                        false,
                    ),
                );
            }
            push_scene(
                &mut probe_1x_keys,
                mk_key(
                    GpuTopology::TriangleList,
                    2,
                    false,
                    le,
                    true,
                    false,
                    alpha_blend,
                    true,
                    3,
                    false,
                    false,
                    false,
                ),
            );
            // Retail Pass 5.25b 3D planar mirror quad PSOs (`z_enable = false`, `cull = 0`, unlit):
            // opaque glass quad + alpha-blended sRGB `.msk` bezel quad (both MSAA scene & PostSsr1x).
            for (blend, may_discard) in [(None, false), (alpha_blend, true)] {
                let k = mk_key(
                    GpuTopology::TriangleList,
                    0,
                    false,
                    always,
                    false,
                    false,
                    blend,
                    may_discard,
                    0,
                    false,
                    false,
                    false,
                );
                push_scene(&mut scene_keys, k);
                if desktop_ssr_active {
                    push_scene(&mut probe_1x_keys, k);
                }
            }
        }
        if reflections_enabled {
            for cull in [0u8, 1u8] {
                for sm in [0u8, 1u8] {
                    push_scene(
                        &mut probe_1x_keys,
                        mk_key(
                            GpuTopology::TriangleList,
                            cull,
                            false,
                            always,
                            false,
                            false,
                            None,
                            false,
                            sm,
                            false,
                            false,
                            false,
                        ),
                    );
                }
                push_scene(
                    &mut probe_1x_keys,
                    mk_key(
                        GpuTopology::TriangleList,
                        cull,
                        false,
                        always,
                        false,
                        false,
                        alpha_blend,
                        true,
                        1,
                        false,
                        false,
                        false,
                    ),
                );
                for sm in [0u8, 3u8] {
                    for may_discard in [false, true] {
                        push_scene(
                            &mut probe_1x_keys,
                            mk_key(
                                GpuTopology::TriangleList,
                                cull,
                                true,
                                le,
                                false,
                                false,
                                None,
                                may_discard,
                                sm,
                                false,
                                false,
                                false,
                            ),
                        );
                    }
                    push_scene(
                        &mut probe_1x_keys,
                        mk_key(
                            GpuTopology::TriangleList,
                            cull,
                            true,
                            le,
                            false,
                            false,
                            alpha_blend,
                            true,
                            sm,
                            false,
                            false,
                            false,
                        ),
                    );
                }
                push_scene(
                    &mut probe_1x_keys,
                    mk_key(
                        GpuTopology::TriangleList,
                        cull,
                        false,
                        le,
                        true,
                        false,
                        alpha_blend,
                        true,
                        3,
                        false,
                        false,
                        false,
                    ),
                );
            }
        }
        if desktop_ssr_active {
            // Mirror `cull = 2` sky, unlit, world opaque/cutout, decals, and translucents in `PostSsr1x`.
            for sm in [0u8, 1u8] {
                push_scene(
                    &mut probe_1x_keys,
                    mk_key(
                        GpuTopology::TriangleList,
                        2,
                        false,
                        always,
                        false,
                        false,
                        None,
                        false,
                        sm,
                        false,
                        false,
                        false,
                    ),
                );
            }
            push_scene(
                &mut probe_1x_keys,
                mk_key(
                    GpuTopology::TriangleList,
                    2,
                    false,
                    always,
                    false,
                    false,
                    alpha_blend,
                    true,
                    1,
                    false,
                    false,
                    false,
                ),
            );
            for may_discard in [false, true] {
                push_scene(
                    &mut probe_1x_keys,
                    mk_key(
                        GpuTopology::TriangleList,
                        2,
                        true,
                        le,
                        false,
                        false,
                        None,
                        may_discard,
                        world_shading_mode,
                        shadows_enabled,
                        reflections_enabled,
                        false,
                    ),
                );
                push_scene(
                    &mut probe_1x_keys,
                    mk_key(
                        GpuTopology::TriangleList,
                        2,
                        true,
                        le,
                        false,
                        false,
                        None,
                        may_discard,
                        0,
                        false,
                        false,
                        false,
                    ),
                );
            }
            push_scene(
                &mut probe_1x_keys,
                mk_key(
                    GpuTopology::TriangleList,
                    2,
                    false,
                    le,
                    true,
                    false,
                    alpha_blend,
                    true,
                    world_shading_mode,
                    shadows_enabled,
                    reflections_enabled,
                    false,
                ),
            );
            push_scene(
                &mut probe_1x_keys,
                mk_key(
                    GpuTopology::TriangleList,
                    2,
                    false,
                    le,
                    false,
                    false,
                    alpha_blend,
                    true,
                    0,
                    false,
                    false,
                    false,
                ),
            );
            // `PostSsr1x` side-mirror two-sided cutouts (`cull = 0`) and `z_func = Always` blended overlays (`cull = 0, 1`).
            push_scene(
                &mut probe_1x_keys,
                mk_key(
                    GpuTopology::TriangleList,
                    0,
                    true,
                    le,
                    false,
                    false,
                    None,
                    true,
                    world_shading_mode,
                    shadows_enabled,
                    reflections_enabled,
                    false,
                ),
            );
            for cull in [0u8, 1u8] {
                push_scene(
                    &mut probe_1x_keys,
                    mk_key(
                        GpuTopology::TriangleList,
                        cull,
                        false,
                        always,
                        false,
                        false,
                        alpha_blend,
                        true,
                        0,
                        false,
                        false,
                        false,
                    ),
                );
            }
            if msaa_samples == 1 && !opts.classic_mode {
                for cull in [0u8, 1u8] {
                    push_scene(
                        &mut probe_1x_keys,
                        mk_key(
                            GpuTopology::TriangleList,
                            cull,
                            false,
                            always,
                            false,
                            false,
                            None,
                            false,
                            3,
                            false,
                            false,
                            false,
                        ),
                    );
                    push_scene(
                        &mut probe_1x_keys,
                        mk_key(
                            GpuTopology::TriangleList,
                            cull,
                            false,
                            always,
                            false,
                            false,
                            alpha_blend,
                            true,
                            3,
                            false,
                            false,
                            false,
                        ),
                    );
                }
            }
        }

        // Queue only keys not already present in the caches so repeated loads (`F9`) are instant.
        for k in scene_keys {
            if !self.scene_pipelines.contains_key(&k) {
                self.warmup_queue.push_back(WarmupTask::Scene(k));
            }
        }
        for k in prepass_keys {
            if !self.prepass_pipelines.contains_key(&k) {
                self.warmup_queue.push_back(WarmupTask::Prepass(k));
            }
        }
        for k in probe_1x_keys {
            if !self.env_probe_pipelines.contains_key(&k) {
                self.warmup_queue.push_back(WarmupTask::EnvProbe1x(k));
            }
        }
        self.warmup_queue.len()
    }

    /// Compiles up to `max_tasks` queued warmup PSOs and returns the number of tasks remaining.
    pub(crate) fn step_warmup_tasks(
        &mut self,
        device: &wgpu::Device,
        msaa_samples: u32,
        max_tasks: usize,
    ) -> usize {
        for _ in 0..max_tasks {
            let Some(task) = self.warmup_queue.pop_front() else {
                break;
            };
            match task {
                WarmupTask::LightCull => self.ensure_light_cull_pipeline(device),
                WarmupTask::Shadows => self.ensure_shadow_pipelines(device),
                WarmupTask::DepthResolve => self.ensure_depth_resolve_pipeline(device),
                WarmupTask::Gtao => self.ensure_gtao_pipelines(device),
                WarmupTask::Ssr => self.ensure_ssr_pipelines(device),
                WarmupTask::Bloom => self.ensure_bloom_pipelines(device),
                WarmupTask::Fxaa => self.ensure_fxaa_pipeline(device),
                WarmupTask::Scene(k) => self.ensure_scene_pipeline(device, k, msaa_samples),
                WarmupTask::Prepass(k) => self.ensure_prepass_pipeline(device, k, msaa_samples),
                WarmupTask::EnvProbe1x(k) => self.ensure_env_probe_pipeline(device, k),
            }
        }
        self.warmup_queue.len()
    }

    /// Synchronously compiles all core PSOs for the active preset (used by tests and synchronous callers).
    ///
    /// Returns the total number of cached 3D scene pipelines after warmup.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn warmup_core_pipelines(
        &mut self,
        device: &wgpu::Device,
        msaa_samples: u32,
        shadows_enabled: bool,
        reflections_enabled: bool,
        desktop_prepass_active: bool,
        desktop_ssr_active: bool,
        gtao_enabled: bool,
        bloom_enabled: bool,
        fxaa_enabled: bool,
        opts: WarmupOptions,
    ) -> usize {
        let total = self.enqueue_warmup_tasks(
            msaa_samples,
            shadows_enabled,
            reflections_enabled,
            desktop_prepass_active,
            desktop_ssr_active,
            gtao_enabled,
            bloom_enabled,
            fxaa_enabled,
            opts,
        );
        if total > 0 {
            let _ = self.step_warmup_tasks(device, msaa_samples, total);
        }
        self.scene_pipelines.len()
    }
}

fn create_fullscreen_pso(
    device: &wgpu::Device,
    label: &'static str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &'static str,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    create_fullscreen_pso_with_depth(device, label, layout, module, entry, format, blend, None)
}

#[allow(clippy::too_many_arguments)]
fn create_fullscreen_pso_with_depth(
    device: &wgpu::Device,
    label: &'static str,
    layout: &wgpu::PipelineLayout,
    module: &wgpu::ShaderModule,
    entry: &'static str,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
    depth_stencil: Option<wgpu::DepthStencilState>,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(entry),
            targets: &[Some(wgpu::ColorTargetState {
                format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil,
        multisample: wgpu::MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    })
}

fn create_shadow_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    cutout: bool,
    cull_mode: Option<wgpu::Face>,
    supports_depth_clip_control: bool,
    perspective: bool,
) -> wgpu::RenderPipeline {
    let label = match (perspective, cutout, cull_mode.is_some()) {
        (false, false, false) => "openkor-shadow-opaque-none-pso",
        (false, false, true) => "openkor-shadow-opaque-cw-pso",
        (false, true, false) => "openkor-shadow-cutout-none-pso",
        (false, true, true) => "openkor-shadow-cutout-cw-pso",
        (true, false, false) => "openkor-spot-shadow-opaque-none-pso",
        (true, false, true) => "openkor-spot-shadow-opaque-cw-pso",
        (true, true, false) => "openkor-spot-shadow-cutout-none-pso",
        (true, true, true) => "openkor-spot-shadow-cutout-cw-pso",
    };
    let bias = if perspective {
        wgpu::DepthBiasState {
            constant: 2,
            slope_scale: 2.5,
            clamp: 0.008,
        }
    } else {
        wgpu::DepthBiasState {
            constant: 2,
            slope_scale: 2.0,
            clamp: 0.02,
        }
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(if cutout { "vs_cutout" } else { "vs_opaque" }),
            buffers: &[Some(VERTEX_3D_BUFFER_LAYOUT)],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode,
            unclipped_depth: !perspective && supports_depth_clip_control,
            polygon_mode: wgpu::PolygonMode::Fill,
            conservative: false,
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: SCENE_DEPTH_FORMAT,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias,
        }),
        multisample: wgpu::MultisampleState {
            count: 1,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        fragment: cutout.then(|| wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_cutout"),
            targets: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        multiview_mask: None,
        cache: None,
    })
}
