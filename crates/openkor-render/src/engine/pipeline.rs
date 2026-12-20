//! Unified `FramePipeline` owning all WGSL shader modules, bind group layouts, pipeline caches,
//! MSAA pipeline rebuilds, and loading-screen core PSO warmup (`#![forbid(unsafe_code)]`).

use std::collections::BTreeMap;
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

/// Owns all compiled shader modules, bind group layouts, pipeline layouts, and cached pipelines.
pub(crate) struct FramePipeline {
    pub(crate) scene_shader: wgpu::ShaderModule,
    pub(crate) scene_frame_bgl: wgpu::BindGroupLayout,
    pub(crate) scene_tex_bgl: wgpu::BindGroupLayout,
    pub(crate) scene_obj_mat_bgl: wgpu::BindGroupLayout,
    pub(crate) scene_pipeline_layout: wgpu::PipelineLayout,
    pub(crate) scene_pipelines: BTreeMap<ScenePipelineKey, wgpu::RenderPipeline>,
    pub(crate) env_probe_pipelines: BTreeMap<ScenePipelineKey, wgpu::RenderPipeline>,

    pub(crate) prepass_shader: wgpu::ShaderModule,
    pub(crate) prepass_frame_bgl: wgpu::BindGroupLayout,
    pub(crate) prepass_pipeline_layout: wgpu::PipelineLayout,
    pub(crate) prepass_pipelines: BTreeMap<PrepassPipelineKey, wgpu::RenderPipeline>,

    pub(crate) depth_resolve_bgl: wgpu::BindGroupLayout,
    pub(crate) depth_resolve_pipeline: wgpu::RenderPipeline,

    pub(crate) depth_hiz_from_depth_bgl: wgpu::BindGroupLayout,
    pub(crate) depth_hiz_from_depth_pipeline: wgpu::RenderPipeline,
    pub(crate) depth_hiz_from_hiz_bgl: wgpu::BindGroupLayout,
    pub(crate) depth_hiz_from_hiz_pipeline: wgpu::RenderPipeline,

    pub(crate) ssr_bgl: wgpu::BindGroupLayout,
    pub(crate) ssr_pipeline: wgpu::RenderPipeline,
    pub(crate) ssr_composite_bgl: wgpu::BindGroupLayout,
    pub(crate) ssr_composite_pipeline: wgpu::RenderPipeline,
    pub(crate) ssr_composite_depth_pipeline: wgpu::RenderPipeline,
    pub(crate) cab_composite_pipeline: wgpu::RenderPipeline,
    pub(crate) cab_composite_depth_pipeline: wgpu::RenderPipeline,

    pub(crate) gtao_bgl: wgpu::BindGroupLayout,
    pub(crate) gtao_pipeline: wgpu::RenderPipeline,
    pub(crate) gtao_blur_bgl: wgpu::BindGroupLayout,
    pub(crate) gtao_blur_h_pipeline: wgpu::RenderPipeline,
    pub(crate) gtao_blur_v_pipeline: wgpu::RenderPipeline,

    pub(crate) bloom_downsample_first_pipeline: wgpu::RenderPipeline,
    pub(crate) bloom_downsample_mip_pipeline: wgpu::RenderPipeline,
    pub(crate) bloom_upsample_pipeline: wgpu::RenderPipeline,
    pub(crate) resolve_post_uniform_bgl: wgpu::BindGroupLayout,
    pub(crate) resolve_post_tex_bgl: wgpu::BindGroupLayout,
    pub(crate) resolve_post_pipeline: wgpu::RenderPipeline,
    pub(crate) fxaa_pipeline: wgpu::RenderPipeline,

    pub(crate) light_cull_bgl: wgpu::BindGroupLayout,
    pub(crate) light_cull_pipeline: wgpu::ComputePipeline,

    pub(crate) shadow_pass_bgl: wgpu::BindGroupLayout,
    pub(crate) shadow_obj_bgl: wgpu::BindGroupLayout,
    pub(crate) shadow_opaque_none: wgpu::RenderPipeline,
    pub(crate) shadow_opaque_cw: wgpu::RenderPipeline,
    pub(crate) shadow_cutout_none: wgpu::RenderPipeline,
    pub(crate) shadow_cutout_cw: wgpu::RenderPipeline,
    pub(crate) spot_shadow_opaque_none: wgpu::RenderPipeline,
    pub(crate) spot_shadow_opaque_cw: wgpu::RenderPipeline,
    pub(crate) spot_shadow_cutout_none: wgpu::RenderPipeline,
    pub(crate) spot_shadow_cutout_cw: wgpu::RenderPipeline,
    pub(crate) spot_tile_clear_pipeline: wgpu::RenderPipeline,
    pub(crate) spot_atlas_preview_bgl: wgpu::BindGroupLayout,
    pub(crate) spot_atlas_preview_pipeline: wgpu::RenderPipeline,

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

        // 1a. Optional Desktop Depth + Compact Normal/Roughness Prepass (0 FRAGMENT SSBOs).
        let prepass_src = prepass_wgsl();
        let prepass_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-prepass-wgsl"),
            source: wgpu::ShaderSource::Wgsl(prepass_src.into()),
        });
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

        // 1a2. Single-pass MSAA Depth32Float -> 1x Depth32Float resolve (Reversed-Z max).
        let depth_resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-depth-resolve-wgsl"),
            source: wgpu::ShaderSource::Wgsl(depth_resolve_wgsl().into()),
        });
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
        let depth_resolve_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-depth-resolve-pl"),
            bind_group_layouts: &[Some(&depth_resolve_bgl)],
            immediate_size: 0,
        });
        let depth_resolve_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("openkor-depth-resolve-pso"),
                layout: Some(&depth_resolve_pl),
                vertex: wgpu::VertexState {
                    module: &depth_resolve_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &depth_resolve_shader,
                    entry_point: Some("fs_main"),
                    targets: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: SCENE_DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: 1,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            });

        // 1a2b. Conservative Reversed-Z Max-Z Hi-Z pyramid downsamplers (`Depth32Float` -> `R32Float` mips).
        let depth_hiz_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-depth-hiz-wgsl"),
            source: wgpu::ShaderSource::Wgsl(depth_hiz_wgsl().into()),
        });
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
        let depth_hiz_from_depth_pl =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("openkor-depth-hiz-from-depth-pl"),
                bind_group_layouts: &[Some(&depth_hiz_from_depth_bgl)],
                immediate_size: 0,
            });
        let depth_hiz_from_depth_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("openkor-depth-hiz-from-depth-pso"),
                layout: Some(&depth_hiz_from_depth_pl),
                vertex: wgpu::VertexState {
                    module: &depth_hiz_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &depth_hiz_shader,
                    entry_point: Some("fs_from_depth"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R32Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

        let depth_hiz_mip_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-depth-hiz-mip-wgsl"),
            source: wgpu::ShaderSource::Wgsl(depth_hiz_mip_wgsl().into()),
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
        let depth_hiz_from_hiz_pl =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("openkor-depth-hiz-from-hiz-pl"),
                bind_group_layouts: &[Some(&depth_hiz_from_hiz_bgl)],
                immediate_size: 0,
            });
        let depth_hiz_from_hiz_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("openkor-depth-hiz-from-hiz-pso"),
                layout: Some(&depth_hiz_from_hiz_pl),
                vertex: wgpu::VertexState {
                    module: &depth_hiz_mip_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &depth_hiz_mip_shader,
                    entry_point: Some("fs_from_hiz"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R32Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            });

        // 1a3. Desktop SSR raymarch & hazard-free ROP (One, SrcAlpha) bilateral composite pipelines.
        let ssr_src = ssr_wgsl();
        let ssr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-ssr-wgsl"),
            source: wgpu::ShaderSource::Wgsl(ssr_src.into()),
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
        let ssr_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-ssr-pl"),
            bind_group_layouts: &[Some(&ssr_bgl)],
            immediate_size: 0,
        });
        let ssr_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("openkor-ssr-pso"),
            layout: Some(&ssr_pl),
            vertex: wgpu::VertexState {
                module: &ssr_shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &ssr_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: SCENE_HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });

        let ssr_comp_src = ssr_composite_wgsl();
        let ssr_comp_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-ssr-composite-wgsl"),
            source: wgpu::ShaderSource::Wgsl(ssr_comp_src.into()),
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
        let ssr_comp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-ssr-composite-pl"),
            bind_group_layouts: &[Some(&ssr_composite_bgl)],
            immediate_size: 0,
        });
        let mk_ssr_comp_pipeline =
            |label: &'static str, depth_stencil: Option<wgpu::DepthStencilState>| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&ssr_comp_pl),
                    vertex: wgpu::VertexState {
                        module: &ssr_comp_shader,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &ssr_comp_shader,
                        entry_point: Some("fs_main"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: SCENE_HDR_FORMAT,
                            blend: Some(wgpu::BlendState {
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
                            }),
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
            };
        let ssr_composite_pipeline = mk_ssr_comp_pipeline("openkor-ssr-composite-pso", None);
        let ssr_composite_depth_pipeline = mk_ssr_comp_pipeline(
            "openkor-ssr-composite-depth-pso",
            Some(wgpu::DepthStencilState {
                format: SCENE_DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
        );

        // 1b. Analytical 3D cluster light-culling compute shader & COMPUTE-only bind group layout.
        let light_cull_src = light_cull_wgsl();
        let light_cull_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-light-cull-wgsl"),
            source: wgpu::ShaderSource::Wgsl(light_cull_src.into()),
        });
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
        let light_cull_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-light-cull-pl"),
            bind_group_layouts: &[Some(&light_cull_bgl)],
            immediate_size: 0,
        });
        let light_cull_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("openkor-light-cull-pipeline"),
                layout: Some(&light_cull_pl),
                module: &light_cull_shader,
                entry_point: Some("cs_main"),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });

        // 1c. Depth-only CSM shadow shader & 4 eager sample_count=1 pipelines (independent of MSAA).
        let shadow_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-shadow-depth-wgsl"),
            source: wgpu::ShaderSource::Wgsl(shadow_depth_wgsl().into()),
        });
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
        let shadow_opaque_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-shadow-opaque-pl"),
            bind_group_layouts: &[Some(&shadow_pass_bgl), Some(&shadow_obj_bgl)],
            immediate_size: 0,
        });
        let shadow_cutout_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-shadow-cutout-pl"),
            bind_group_layouts: &[
                Some(&shadow_pass_bgl),
                Some(&shadow_obj_bgl),
                Some(&scene_tex_bgl),
            ],
            immediate_size: 0,
        });
        let shadow_opaque_none = create_shadow_pipeline(
            device,
            &shadow_opaque_pl,
            &shadow_shader,
            false,
            None,
            supports_depth_clip_control,
            false,
        );
        let shadow_opaque_cw = create_shadow_pipeline(
            device,
            &shadow_opaque_pl,
            &shadow_shader,
            false,
            Some(wgpu::Face::Back),
            supports_depth_clip_control,
            false,
        );
        let shadow_cutout_none = create_shadow_pipeline(
            device,
            &shadow_cutout_pl,
            &shadow_shader,
            true,
            None,
            supports_depth_clip_control,
            false,
        );
        let shadow_cutout_cw = create_shadow_pipeline(
            device,
            &shadow_cutout_pl,
            &shadow_shader,
            true,
            Some(wgpu::Face::Back),
            supports_depth_clip_control,
            false,
        );
        let spot_shadow_opaque_none = create_shadow_pipeline(
            device,
            &shadow_opaque_pl,
            &shadow_shader,
            false,
            None,
            false,
            true,
        );
        let spot_shadow_opaque_cw = create_shadow_pipeline(
            device,
            &shadow_opaque_pl,
            &shadow_shader,
            false,
            Some(wgpu::Face::Back),
            false,
            true,
        );
        let spot_shadow_cutout_none = create_shadow_pipeline(
            device,
            &shadow_cutout_pl,
            &shadow_shader,
            true,
            None,
            false,
            true,
        );
        let spot_shadow_cutout_cw = create_shadow_pipeline(
            device,
            &shadow_cutout_pl,
            &shadow_shader,
            true,
            Some(wgpu::Face::Back),
            false,
            true,
        );
        let spot_tile_clear_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-spot-tile-clear-pl"),
            bind_group_layouts: &[],
            immediate_size: 0,
        });
        let spot_tile_clear_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("openkor-spot-tile-clear-pso"),
                layout: Some(&spot_tile_clear_pl),
                vertex: wgpu::VertexState {
                    module: &shadow_shader,
                    entry_point: Some("vs_clear"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: SCENE_DEPTH_FORMAT,
                    depth_write_enabled: Some(true),
                    depth_compare: Some(wgpu::CompareFunction::Always),
                    stencil: wgpu::StencilState::default(),
                    bias: wgpu::DepthBiasState::default(),
                }),
                multisample: wgpu::MultisampleState {
                    count: 1,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                fragment: None,
                multiview_mask: None,
                cache: None,
            });

        let spot_atlas_preview_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-spot-atlas-preview-wgsl"),
            source: wgpu::ShaderSource::Wgsl(spot_atlas_preview_wgsl().into()),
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
        let spot_atlas_preview_pl =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("openkor-spot-atlas-preview-pl"),
                bind_group_layouts: &[Some(&spot_atlas_preview_bgl)],
                immediate_size: 0,
            });
        let spot_atlas_preview_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("openkor-spot-atlas-preview-pso"),
                layout: Some(&spot_atlas_preview_pl),
                vertex: wgpu::VertexState {
                    module: &spot_atlas_preview_shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                },
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleList,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState {
                    count: 1,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                fragment: Some(wgpu::FragmentState {
                    module: &spot_atlas_preview_shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: SCENE_LDR_FORMAT,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: wgpu::PipelineCompilationOptions::default(),
                }),
                multiview_mask: None,
                cache: None,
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
        let mk_cab_comp_pipeline =
            |label: &'static str, depth_stencil: Option<wgpu::DepthStencilState>| {
                device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                    label: Some(label),
                    layout: Some(&blit_pipeline_layout),
                    vertex: wgpu::VertexState {
                        module: &blit_shader,
                        entry_point: Some("vs_main"),
                        buffers: &[],
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                    },
                    fragment: Some(wgpu::FragmentState {
                        module: &blit_shader,
                        entry_point: Some("fs_main"),
                        targets: &[Some(wgpu::ColorTargetState {
                            format: SCENE_HDR_FORMAT,
                            blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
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
            };
        let cab_composite_pipeline = mk_cab_comp_pipeline("openkor-cab-composite-pso", None);
        let cab_composite_depth_pipeline = mk_cab_comp_pipeline(
            "openkor-cab-composite-depth-pso",
            Some(wgpu::DepthStencilState {
                format: SCENE_DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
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

        // 6. Phase 6.1 post-processing PSOs (all 1x, zero storage textures, zero SSBOs;
        //    compiled eagerly at device init to avoid first-toggle shader hitches).
        let gtao_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-gtao-wgsl"),
            source: wgpu::ShaderSource::Wgsl(gtao_wgsl().into()),
        });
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
        let gtao_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-gtao-pl"),
            bind_group_layouts: &[Some(&gtao_bgl)],
            immediate_size: 0,
        });
        let mk_fs_pso = |label: &'static str,
                         layout: &wgpu::PipelineLayout,
                         module: &wgpu::ShaderModule,
                         entry: &'static str,
                         format: wgpu::TextureFormat,
                         blend: Option<wgpu::BlendState>| {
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
                depth_stencil: None,
                multisample: wgpu::MultisampleState {
                    count: 1,
                    mask: !0,
                    alpha_to_coverage_enabled: false,
                },
                multiview_mask: None,
                cache: None,
            })
        };
        let gtao_pipeline = mk_fs_pso(
            "openkor-gtao-pso",
            &gtao_pl,
            &gtao_shader,
            "fs_main",
            wgpu::TextureFormat::R8Unorm,
            None,
        );

        let gtao_blur_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-gtao-blur-wgsl"),
            source: wgpu::ShaderSource::Wgsl(gtao_blur_wgsl().into()),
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
        let gtao_blur_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-gtao-blur-pl"),
            bind_group_layouts: &[Some(&gtao_blur_bgl)],
            immediate_size: 0,
        });
        let gtao_blur_h_pipeline = mk_fs_pso(
            "openkor-gtao-blur-h-pso",
            &gtao_blur_pl,
            &gtao_blur_shader,
            "fs_blur_h",
            wgpu::TextureFormat::R8Unorm,
            None,
        );
        let gtao_blur_v_pipeline = mk_fs_pso(
            "openkor-gtao-blur-v-pso",
            &gtao_blur_pl,
            &gtao_blur_shader,
            "fs_blur_v",
            wgpu::TextureFormat::R8Unorm,
            None,
        );

        let single_tex_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("openkor-post-single-tex-pl"),
            bind_group_layouts: &[Some(&blit_tex_bgl)],
            immediate_size: 0,
        });
        let bloom_down_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-bloom-downsample-wgsl"),
            source: wgpu::ShaderSource::Wgsl(bloom_downsample_wgsl().into()),
        });
        let bloom_downsample_first_pipeline = mk_fs_pso(
            "openkor-bloom-down-first-pso",
            &single_tex_pl,
            &bloom_down_shader,
            "fs_downsample_first",
            SCENE_HDR_FORMAT,
            None,
        );
        let bloom_downsample_mip_pipeline = mk_fs_pso(
            "openkor-bloom-down-mip-pso",
            &single_tex_pl,
            &bloom_down_shader,
            "fs_downsample_mip",
            SCENE_HDR_FORMAT,
            None,
        );
        let bloom_up_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-bloom-upsample-wgsl"),
            source: wgpu::ShaderSource::Wgsl(bloom_upsample_wgsl().into()),
        });
        let bloom_upsample_pipeline = mk_fs_pso(
            "openkor-bloom-up-pso",
            &single_tex_pl,
            &bloom_up_shader,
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
        let resolve_post_pipeline = mk_fs_pso(
            "openkor-resolve-post-pso",
            &resolve_post_pl,
            &resolve_post_shader,
            "fs_main",
            SCENE_LDR_FORMAT,
            None,
        );

        let fxaa_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("openkor-fxaa-wgsl"),
            source: wgpu::ShaderSource::Wgsl(fxaa_wgsl().into()),
        });
        let fxaa_pipeline = mk_fs_pso(
            "openkor-fxaa-pso",
            &single_tex_pl,
            &fxaa_shader,
            "fs_main",
            SCENE_LDR_FORMAT,
            None,
        );

        Self {
            scene_shader,
            scene_frame_bgl,
            scene_tex_bgl,
            scene_obj_mat_bgl,
            scene_pipeline_layout,
            scene_pipelines: BTreeMap::new(),
            env_probe_pipelines: BTreeMap::new(),
            prepass_shader,
            prepass_frame_bgl,
            prepass_pipeline_layout,
            prepass_pipelines: BTreeMap::new(),
            depth_resolve_bgl,
            depth_resolve_pipeline,
            depth_hiz_from_depth_bgl,
            depth_hiz_from_depth_pipeline,
            depth_hiz_from_hiz_bgl,
            depth_hiz_from_hiz_pipeline,
            ssr_bgl,
            ssr_pipeline,
            ssr_composite_bgl,
            ssr_composite_pipeline,
            ssr_composite_depth_pipeline,
            cab_composite_pipeline,
            cab_composite_depth_pipeline,
            gtao_bgl,
            gtao_pipeline,
            gtao_blur_bgl,
            gtao_blur_h_pipeline,
            gtao_blur_v_pipeline,
            bloom_downsample_first_pipeline,
            bloom_downsample_mip_pipeline,
            bloom_upsample_pipeline,
            resolve_post_uniform_bgl,
            resolve_post_tex_bgl,
            resolve_post_pipeline,
            fxaa_pipeline,
            light_cull_bgl,
            light_cull_pipeline,
            shadow_pass_bgl,
            shadow_obj_bgl,
            shadow_opaque_none,
            shadow_opaque_cw,
            shadow_cutout_none,
            shadow_cutout_cw,
            spot_shadow_opaque_none,
            spot_shadow_opaque_cw,
            spot_shadow_cutout_none,
            spot_shadow_cutout_cw,
            spot_tile_clear_pipeline,
            spot_atlas_preview_bgl,
            spot_atlas_preview_pipeline,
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
                module: &self.prepass_shader,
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
                module: &self.prepass_shader,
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
            ("SHADOW_MODE", f64::from(key.shadow_mode)),
            ("HAS_STAGE1", if key.has_stage1 { 1.0 } else { 0.0 }),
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

    /// Pre-compiles the core set of 3D scene PSOs (`Opaque`, `Cutout` / MSAA `alpha_to_coverage`,
    /// `IS_DECAL`, `Translucent`, additive FX, `ForwardHemi` 3D cabin, `EnvProbe`, `PostSsr1x`,
    /// sky, and opt-in `HAS_PBR_MAPS`) during the loading screen to avoid first-frame shader
    /// compilation hitches (strictly zero `unsafe` pipeline caches).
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
        opts: WarmupOptions,
    ) -> usize {
        let le = CompareFunc::LessEqual as u8;
        let always = CompareFunc::Always as u8;
        let world_shading_mode: u8 = if opts.classic_mode { 1 } else { 2 };
        let world_shadow_mode: u8 = if !shadows_enabled {
            0
        } else if opts.classic_mode {
            1
        } else {
            3
        };
        let mut keys = Vec::with_capacity(64);
        let mut post_ssr_1x_keys = Vec::with_capacity(28);

        let mk_key = |topology: GpuTopology,
                      cull_mode: u8,
                      z_write_enable: bool,
                      z_func: u8,
                      decal_depth_bias: bool,
                      alpha_to_coverage: bool,
                      blend: Option<(NormBlendFactor, NormBlendFactor)>,
                      may_discard: bool,
                      shading_mode: u8,
                      shadow_mode: u8,
                      has_stage1: bool,
                      reflections_on: bool,
                      has_pbr_maps: bool|
         -> ScenePipelineKey {
            let (blend_enable, src_blend, dst_blend) = match blend {
                Some((s, d)) => (true, s, d),
                None => (false, NormBlendFactor::One, NormBlendFactor::Zero),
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
                may_discard,
                shading_mode,
                shadow_mode,
                has_stage1,
                debug_view_on: false,
                reflections_on,
                has_pbr_maps,
            }
        };

        // 1. Opaque world / vehicle / terrain / mirror triangles (None / Back / Front culling),
        //    plus multi-textured `has_stage1 = true` road/building meshes (including mirrored cull=2).
        for cull in [0u8, 1u8, 2u8] {
            for topology in [GpuTopology::TriangleList, GpuTopology::TriangleStrip] {
                keys.push(mk_key(
                    topology,
                    cull,
                    true,
                    le,
                    false,
                    false,
                    None,
                    false,
                    world_shading_mode,
                    world_shadow_mode,
                    false,
                    reflections_enabled,
                    false,
                ));
            }
            keys.push(mk_key(
                GpuTopology::TriangleList,
                cull,
                true,
                le,
                false,
                false,
                None,
                false,
                world_shading_mode,
                world_shadow_mode,
                true,
                reflections_enabled,
                false,
            ));
        }
        for cull in [0u8, 1u8] {
            keys.push(mk_key(
                GpuTopology::TriangleList,
                cull,
                true,
                le,
                false,
                false,
                None,
                true,
                world_shading_mode,
                world_shadow_mode,
                true,
                reflections_enabled,
                false,
            ));
        }

        // 2. Cutout foliage / fences / color-key billboards (discard for all MSAA + A2C when MSAA > 1x).
        for cull in [0u8, 1u8, 2u8] {
            keys.push(mk_key(
                GpuTopology::TriangleList,
                cull,
                true,
                le,
                false,
                false,
                None,
                true,
                world_shading_mode,
                world_shadow_mode,
                false,
                reflections_enabled,
                false,
            ));
            if msaa_samples > 1 {
                keys.push(mk_key(
                    GpuTopology::TriangleList,
                    cull,
                    true,
                    le,
                    false,
                    true,
                    None,
                    false,
                    world_shading_mode,
                    world_shadow_mode,
                    false,
                    reflections_enabled,
                    false,
                ));
            }
        }

        // 3. Road / shadow decals (`IS_DECAL` depth bias, unlit & lit alpha-blended).
        let alpha_blend = Some((NormBlendFactor::SrcAlpha, NormBlendFactor::OneMinusSrcAlpha));
        for cull in [0u8, 1u8] {
            let k_unlit = mk_key(
                GpuTopology::TriangleList,
                cull,
                false,
                le,
                true,
                false,
                alpha_blend,
                false,
                0,
                0,
                false,
                false,
                false,
            );
            let k_lit = mk_key(
                GpuTopology::TriangleList,
                cull,
                false,
                le,
                true,
                false,
                alpha_blend,
                false,
                world_shading_mode,
                world_shadow_mode,
                false,
                reflections_enabled,
                false,
            );
            keys.push(k_unlit);
            keys.push(k_lit);
            post_ssr_1x_keys.push(k_unlit);
            post_ssr_1x_keys.push(k_lit);
        }

        // 4. Translucent glass / water / precipitation / headlight cones / flares.
        for (src, dst) in [
            (NormBlendFactor::SrcAlpha, NormBlendFactor::OneMinusSrcAlpha),
            (NormBlendFactor::SrcAlpha, NormBlendFactor::One),
            (NormBlendFactor::One, NormBlendFactor::One),
        ] {
            for cull in [0u8, 1u8] {
                let k = mk_key(
                    GpuTopology::TriangleList,
                    cull,
                    false,
                    le,
                    false,
                    false,
                    Some((src, dst)),
                    false,
                    0,
                    0,
                    false,
                    false,
                    false,
                );
                keys.push(k);
                post_ssr_1x_keys.push(k);
            }
        }
        // Lit translucent glass / windscreen (`may_discard = false` and `true` for `early_alpha_mode = 2`).
        for cull in [0u8, 1u8] {
            for may_discard in [false, true] {
                let k = mk_key(
                    GpuTopology::TriangleList,
                    cull,
                    false,
                    le,
                    false,
                    false,
                    alpha_blend,
                    may_discard,
                    world_shading_mode,
                    world_shadow_mode,
                    false,
                    reflections_enabled,
                    false,
                );
                keys.push(k);
                post_ssr_1x_keys.push(k);
            }
        }
        if reflections_enabled && shadows_enabled {
            // Water (`is_water`, `shading_mode = 0`, `shadow_mode = 1`).
            let k_water = mk_key(
                GpuTopology::TriangleList,
                0,
                false,
                le,
                false,
                false,
                alpha_blend,
                false,
                0,
                1,
                true,
                true,
                false,
            );
            keys.push(k_water);
            post_ssr_1x_keys.push(k_water);
        }

        // 5. 3D Cabin Interior (`ForwardHemi`, `shading_mode = 3`, `shadow_mode = 0`, `reflections_on = false`).
        if !opts.classic_mode {
            for cull in [0u8, 1u8, 2u8] {
                keys.push(mk_key(
                    GpuTopology::TriangleList,
                    cull,
                    true,
                    le,
                    false,
                    false,
                    None,
                    false,
                    3,
                    0,
                    false,
                    false,
                    false,
                ));
            }
            for cull in [0u8, 1u8] {
                keys.push(mk_key(
                    GpuTopology::TriangleList,
                    cull,
                    true,
                    le,
                    false,
                    false,
                    None,
                    false,
                    3,
                    0,
                    true,
                    false,
                    false,
                ));
                keys.push(mk_key(
                    GpuTopology::TriangleList,
                    cull,
                    true,
                    le,
                    false,
                    false,
                    None,
                    true,
                    3,
                    0,
                    false,
                    false,
                    false,
                ));
                // `CabMsaa` forces `alpha_to_coverage = false`; warm cabin A2C only when SSR is inactive.
                if msaa_samples > 1 && !desktop_ssr_active {
                    keys.push(mk_key(
                        GpuTopology::TriangleList,
                        cull,
                        true,
                        le,
                        false,
                        true,
                        None,
                        false,
                        3,
                        0,
                        false,
                        false,
                        false,
                    ));
                }
                for may_discard in [false, true] {
                    keys.push(mk_key(
                        GpuTopology::TriangleList,
                        cull,
                        false,
                        le,
                        false,
                        false,
                        alpha_blend,
                        may_discard,
                        3,
                        0,
                        false,
                        false,
                        false,
                    ));
                }
            }
            // Opt-in `HAS_PBR_MAPS = true` core opaque world + cabin PSOs (skipped for vanilla retail).
            if opts.warm_pbr_maps {
                for cull in [0u8, 1u8, 2u8] {
                    keys.push(mk_key(
                        GpuTopology::TriangleList,
                        cull,
                        true,
                        le,
                        false,
                        false,
                        None,
                        false,
                        2,
                        world_shadow_mode,
                        false,
                        reflections_enabled,
                        true,
                    ));
                }
                for cull in [0u8, 1u8] {
                    keys.push(mk_key(
                        GpuTopology::TriangleList,
                        cull,
                        true,
                        le,
                        false,
                        false,
                        None,
                        false,
                        3,
                        0,
                        false,
                        false,
                        true,
                    ));
                }
            }
        }

        // 6. Sky dome / lens flare (no depth write, depth Always).
        let sky_key = mk_key(
            GpuTopology::TriangleList,
            0,
            false,
            always,
            false,
            false,
            None,
            false,
            0,
            0,
            false,
            false,
            false,
        );
        keys.push(sky_key);

        for key in keys {
            self.ensure_scene_pipeline(device, key, msaa_samples);
            // Skip `cull_mode == 2` (mirrors) and `shading_mode == 3` (cabin) which never run Pass 3 Prepass.
            if desktop_prepass_active
                && !key.blend_enable
                && key.z_write_enable
                && key.shading_mode != 3
                && key.cull_mode != 2
            {
                let mut z_ro = key;
                z_ro.z_write_enable = false;
                self.ensure_scene_pipeline(device, z_ro, msaa_samples);
                self.ensure_prepass_pipeline(
                    device,
                    PrepassPipelineKey::from_scene_key(key),
                    msaa_samples,
                );
            }
        }

        // 7. Warm up `1x` pipelines used by `EnvProbe` cubemap faces (`ForwardHemi` shading_mode=3)
        //    and `PostSsr1x` translucent/mirror/1x-cabin draws so rain, night, and mirrors never stall.
        if reflections_enabled {
            self.ensure_env_probe_pipeline(device, sky_key);
            for cull in [0u8, 1u8] {
                for may_discard in [false, true] {
                    self.ensure_env_probe_pipeline(
                        device,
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
                            0,
                            false,
                            false,
                            false,
                        ),
                    );
                }
            }
        }
        if desktop_ssr_active {
            for k in post_ssr_1x_keys {
                self.ensure_env_probe_pipeline(device, k);
            }
            for cull in [0u8, 1u8, 2u8] {
                for may_discard in [false, true] {
                    self.ensure_env_probe_pipeline(
                        device,
                        mk_key(
                            GpuTopology::TriangleList,
                            cull,
                            true,
                            le,
                            false,
                            false,
                            None,
                            may_discard,
                            world_shading_mode,
                            world_shadow_mode,
                            false,
                            reflections_enabled,
                            false,
                        ),
                    );
                }
            }
            if msaa_samples == 1 && !opts.classic_mode {
                for cull in [0u8, 1u8] {
                    for may_discard in [false, true] {
                        self.ensure_env_probe_pipeline(
                            device,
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
                                0,
                                false,
                                false,
                                false,
                            ),
                        );
                        self.ensure_env_probe_pipeline(
                            device,
                            mk_key(
                                GpuTopology::TriangleList,
                                cull,
                                false,
                                le,
                                false,
                                false,
                                alpha_blend,
                                may_discard,
                                3,
                                0,
                                false,
                                false,
                                false,
                            ),
                        );
                    }
                }
            }
        }
        self.scene_pipelines.len()
    }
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
