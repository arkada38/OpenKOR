use crate::block_on::block_on;
use crate::shaders::{
    CLUSTER_DATA_BUFFER_BYTES, OVERLAY_VERTEX_STRIDE, VERTEX_2D_STRIDE, VERTEX_3D_STRIDE,
};
use crate::types::{AdapterInfo, MSAA_MASK_1X, MSAA_MASK_2X, MSAA_MASK_4X, RenderError};

use super::{PREPASS_NORMAL_ROUGH_FORMAT, SCENE_DEPTH_FORMAT, SCENE_HDR_FORMAT, SCENE_LDR_FORMAT};

pub(super) fn create_instance(mut desc: wgpu::InstanceDescriptor) -> wgpu::Instance {
    let default_backends = if cfg!(target_os = "android") {
        wgpu::Backends::VULKAN
    } else {
        wgpu::Backends::all()
    };
    desc.backends = wgpu::Backends::from_env().unwrap_or(default_backends);
    wgpu::Instance::new(desc)
}

pub(super) fn instance_desc_for_display<D>(display: Option<D>) -> wgpu::InstanceDescriptor
where
    D: wgpu::rwh::HasDisplayHandle + core::fmt::Debug + Send + Sync + 'static,
{
    match display {
        Some(d) => wgpu::InstanceDescriptor::new_with_display_handle(Box::new(d)),
        None => wgpu::InstanceDescriptor::new_without_display_handle(),
    }
}

pub(super) fn request_adapter_and_device(
    instance: &wgpu::Instance,
    compatible_surface: Option<&wgpu::Surface<'_>>,
    force_fallback_adapter: bool,
) -> Result<(wgpu::Adapter, wgpu::Device, wgpu::Queue, AdapterInfo), RenderError> {
    let try_once = |fallback: bool| -> Result<
        (wgpu::Adapter, wgpu::Device, wgpu::Queue, AdapterInfo),
        RenderError,
    > {
        let adapter = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface,
            force_fallback_adapter: fallback,
            apply_limit_buckets: false,
        }))
        .map_err(|_| RenderError::NoAdapter)?;

        let info = adapter.get_info();
        let adapter_features = adapter.features();
        let supports_wireframe = adapter_features.contains(wgpu::Features::POLYGON_MODE_LINE);
        let supports_adapter_format_features =
            adapter_features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES);
        let supports_timestamp_query = adapter_features.contains(wgpu::Features::TIMESTAMP_QUERY);
        let supports_depth_clip_control =
            adapter_features.contains(wgpu::Features::DEPTH_CLIP_CONTROL);
        let mut required_features = wgpu::Features::empty();
        if supports_wireframe {
            required_features |= wgpu::Features::POLYGON_MODE_LINE;
        }
        if supports_adapter_format_features {
            required_features |= wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        }
        if supports_timestamp_query {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }
        if supports_depth_clip_control {
            required_features |= wgpu::Features::DEPTH_CLIP_CONTROL;
        }
        // Request Vulkan-1.1-safe modern limits clamped to adapter capabilities (strictly <= 2
        // storage buffers per shader stage: 1 in VERTEX, 2 in FRAGMENT, 2 in COMPUTE, and
        // 4x4x4 = 64 <= 128 compute workgroup invocations with zero workgroup shared memory).
        // Zero all three `max_storage_textures_*` fields since `wgpu-core` takes the max across them.
        // Leave `base_limits.max_storage_buffer_binding_size` at `downlevel_defaults()` (128 MiB)
        // clamped via `or_worse_values_from` so we never cap it artificially low.
        let adapter_limits = adapter.limits();
        if adapter_limits.max_storage_buffers_per_shader_stage < 2
            || adapter_limits.max_storage_buffers_in_vertex_stage < 1
            || adapter_limits.max_storage_buffers_in_fragment_stage < 2
            || adapter_limits.max_compute_invocations_per_workgroup < 64
            || adapter_limits.max_compute_workgroup_size_x < 4
            || adapter_limits.max_compute_workgroup_size_y < 4
            || adapter_limits.max_compute_workgroup_size_z < 4
            || adapter_limits.max_compute_workgroups_per_dimension < 64
            || adapter_limits.max_storage_buffer_binding_size < CLUSTER_DATA_BUFFER_BYTES
            || adapter_limits.max_texture_array_layers < 6
        {
            return Err(RenderError::DeviceRequest(format!(
                "adapter '{}' lacks required storage/compute/array limits (ssbo={}/{}/{}, wg_inv={}, wg_xyz={}/{}/{}, dispatch={}, ssbo_bind={}, array_layers={}; need >= 2/1/2, 64, 4/4/4, 64, {CLUSTER_DATA_BUFFER_BYTES}, 6)",
                info.name,
                adapter_limits.max_storage_buffers_per_shader_stage,
                adapter_limits.max_storage_buffers_in_vertex_stage,
                adapter_limits.max_storage_buffers_in_fragment_stage,
                adapter_limits.max_compute_invocations_per_workgroup,
                adapter_limits.max_compute_workgroup_size_x,
                adapter_limits.max_compute_workgroup_size_y,
                adapter_limits.max_compute_workgroup_size_z,
                adapter_limits.max_compute_workgroups_per_dimension,
                adapter_limits.max_storage_buffer_binding_size,
                adapter_limits.max_texture_array_layers,
            )));
        }
        let mut base_limits = wgpu::Limits::downlevel_defaults();
        base_limits.max_storage_buffers_per_shader_stage = 2;
        base_limits.max_storage_buffers_in_vertex_stage = 1;
        base_limits.max_storage_buffers_in_fragment_stage = 2;
        base_limits.max_storage_textures_per_shader_stage = 0;
        base_limits.max_storage_textures_in_vertex_stage = 0;
        base_limits.max_storage_textures_in_fragment_stage = 0;
        base_limits.max_compute_invocations_per_workgroup = 128;
        base_limits.max_compute_workgroup_size_x = 128;
        base_limits.max_compute_workgroup_size_y = 128;
        base_limits.max_compute_workgroup_size_z = 64;
        base_limits.max_compute_workgroup_storage_size = 0;
        base_limits.max_compute_workgroups_per_dimension = 65535;
        let required_limits = base_limits
            .using_resolution(adapter_limits.clone())
            .using_alignment(adapter_limits.clone())
            .or_worse_values_from(&adapter_limits);
        let max_tex_2d = required_limits.max_texture_dimension_2d;
        let max_buffer_size = required_limits.max_buffer_size;

        // Probe `MULTISAMPLE_RESOLVE` strictly on `SCENE_HDR_FORMAT` (`Rgba16Float`) and
        // `PREPASS_NORMAL_ROUGH_FORMAT` (`Rgba8Unorm`), never on `Depth32Float` (WebGPU/wgpu
        // forbids hardware depth resolve).
        let hdr_flags = adapter.get_texture_format_features(SCENE_HDR_FORMAT).flags;
        let prepass_flags = adapter
            .get_texture_format_features(PREPASS_NORMAL_ROUGH_FORMAT)
            .flags;
        let depth_flags = adapter
            .get_texture_format_features(SCENE_DEPTH_FORMAT)
            .flags;
        let can_resolve = hdr_flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE)
            && prepass_flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_RESOLVE);
        let mut supported_msaa_mask = MSAA_MASK_1X;
        if can_resolve
            && supports_adapter_format_features
            && hdr_flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X2)
            && prepass_flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X2)
            && depth_flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X2)
        {
            supported_msaa_mask |= MSAA_MASK_2X;
        }
        if can_resolve
            && hdr_flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4)
            && prepass_flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4)
            && depth_flags.contains(wgpu::TextureFormatFeatureFlags::MULTISAMPLE_X4)
        {
            supported_msaa_mask |= MSAA_MASK_4X;
        }

        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("openkor-render-device"),
            required_features,
            required_limits,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            default_queue: wgpu::QueueDescriptor { label: None },
        }))
        .map_err(|e| RenderError::DeviceRequest(e.to_string()))?;

        let adapter_info = AdapterInfo {
            name: info.name,
            backend: format!("{:?}", info.backend),
            is_software: matches!(info.device_type, wgpu::DeviceType::Cpu),
            max_texture_dimension_2d: max_tex_2d,
            max_buffer_size,
            supports_wireframe,
            supports_timestamp_query,
            supports_depth_clip_control,
            supported_msaa_mask,
        };
        Ok((adapter, device, queue, adapter_info))
    };

    if force_fallback_adapter {
        try_once(true)
    } else {
        try_once(false).or_else(|first_err| {
            log::warn!(
                "openkor-render hardware adapter init failed ({first_err}); retrying software fallback"
            );
            try_once(true)
        })
    }
}

/// Chooses the swapchain [`wgpu::PresentMode`] for the requested VSync setting and surface
/// capabilities: `AutoVsync` when `vsync` is true, `Mailbox` when uncapped and supported by the
/// surface (tear-free, zero VBlank stall on Vulkan/DX12/Wayland), else `AutoNoVsync`.
#[must_use]
pub(super) fn select_present_mode(
    vsync: bool,
    supported_modes: &[wgpu::PresentMode],
) -> wgpu::PresentMode {
    if vsync {
        wgpu::PresentMode::AutoVsync
    } else if supported_modes.contains(&wgpu::PresentMode::Mailbox) {
        wgpu::PresentMode::Mailbox
    } else {
        wgpu::PresentMode::AutoNoVsync
    }
}

/// Chooses the swapchain surface configuration for `surface` and `adapter`, returning
/// `(config, supports_mailbox)`.
pub(super) fn select_surface_config(
    surface: &wgpu::Surface<'_>,
    adapter: &wgpu::Adapter,
    width: u32,
    height: u32,
    vsync: bool,
) -> Result<(wgpu::SurfaceConfiguration, bool), RenderError> {
    let caps = surface.get_capabilities(adapter);
    if caps.formats.is_empty() {
        return Err(RenderError::UnsupportedSurface);
    }
    let format = caps
        .formats
        .iter()
        .copied()
        .find(|f| !f.has_srgb_suffix())
        .unwrap_or(caps.formats[0]);
    let alpha_mode = if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
        wgpu::CompositeAlphaMode::Opaque
    } else {
        caps.alpha_modes
            .first()
            .copied()
            .unwrap_or(wgpu::CompositeAlphaMode::Auto)
    };
    let supports_mailbox = caps.present_modes.contains(&wgpu::PresentMode::Mailbox);
    let present_mode = select_present_mode(vsync, &caps.present_modes);
    Ok((
        wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: width.max(1),
            height: height.max(1),
            present_mode,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
            color_space: wgpu::SurfaceColorSpace::Auto,
        },
        supports_mailbox,
    ))
}

pub(super) struct HdrTargets {
    pub hdr: wgpu::Texture,
    pub hdr_view: wgpu::TextureView,
    pub hdr_msaa: Option<(wgpu::Texture, wgpu::TextureView)>,
    pub depth: wgpu::Texture,
    pub depth_view: wgpu::TextureView,
}

pub(super) fn create_scene_hdr_msaa(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    sample_count: u32,
) -> Option<(wgpu::Texture, wgpu::TextureView)> {
    if sample_count <= 1 {
        return None;
    }
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("openkor-scene-hdr-msaa"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count,
        dimension: wgpu::TextureDimension::D2,
        format: SCENE_HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    Some((tex, view))
}

pub(super) fn create_scene_depth(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    sample_count: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let depth = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("openkor-scene-depth"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count,
        dimension: wgpu::TextureDimension::D2,
        format: SCENE_DEPTH_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let depth_view = depth.create_view(&wgpu::TextureViewDescriptor::default());
    (depth, depth_view)
}

pub(super) fn create_hdr_targets(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    sample_count: u32,
) -> HdrTargets {
    let hdr = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("openkor-scene-hdr"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SCENE_HDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let hdr_view = hdr.create_view(&wgpu::TextureViewDescriptor::default());
    let hdr_msaa = create_scene_hdr_msaa(device, width, height, sample_count);
    let (depth, depth_view) = create_scene_depth(device, width, height, sample_count);
    HdrTargets {
        hdr,
        hdr_view,
        hdr_msaa,
        depth,
        depth_view,
    }
}

pub(super) fn create_ldr_target(
    device: &wgpu::Device,
    width: u32,
    height: u32,
) -> (wgpu::Texture, wgpu::TextureView) {
    let ldr = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("openkor-scene-ldr"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: SCENE_LDR_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
        texture_binding_view_dimension: None,
    });
    let ldr_view = ldr.create_view(&wgpu::TextureViewDescriptor::default());
    (ldr, ldr_view)
}

pub(super) fn create_clear_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    write_color: bool,
    write_depth: bool,
    sample_count: u32,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("openkor-clear-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: SCENE_HDR_FORMAT,
                blend: None,
                write_mask: if write_color {
                    wgpu::ColorWrites::ALL
                } else {
                    wgpu::ColorWrites::empty()
                },
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: SCENE_DEPTH_FORMAT,
            depth_write_enabled: Some(write_depth),
            depth_compare: Some(wgpu::CompareFunction::Always),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: sample_count,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    })
}

const VERTEX_3D_ATTRIBUTES: [wgpu::VertexAttribute; 5] = [
    wgpu::VertexAttribute {
        offset: 0,
        shader_location: 0,
        format: wgpu::VertexFormat::Float32x3,
    },
    wgpu::VertexAttribute {
        offset: 12,
        shader_location: 1,
        format: wgpu::VertexFormat::Snorm8x4,
    },
    wgpu::VertexAttribute {
        offset: 16,
        shader_location: 2,
        format: wgpu::VertexFormat::Unorm8x4,
    },
    wgpu::VertexAttribute {
        offset: 20,
        shader_location: 3,
        format: wgpu::VertexFormat::Float32x2,
    },
    wgpu::VertexAttribute {
        offset: 28,
        shader_location: 4,
        format: wgpu::VertexFormat::Float32x2,
    },
];

pub(super) const VERTEX_3D_BUFFER_LAYOUT: wgpu::VertexBufferLayout<'static> =
    wgpu::VertexBufferLayout {
        array_stride: VERTEX_3D_STRIDE,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &VERTEX_3D_ATTRIBUTES,
    };

const VERTEX_2D_ATTRIBUTES: [wgpu::VertexAttribute; 4] = [
    wgpu::VertexAttribute {
        offset: 0,
        shader_location: 0,
        format: wgpu::VertexFormat::Float32x2,
    },
    wgpu::VertexAttribute {
        offset: 8,
        shader_location: 1,
        format: wgpu::VertexFormat::Float32x2,
    },
    wgpu::VertexAttribute {
        offset: 16,
        shader_location: 2,
        format: wgpu::VertexFormat::Unorm8x4,
    },
    wgpu::VertexAttribute {
        offset: 20,
        shader_location: 3,
        format: wgpu::VertexFormat::Unorm16x4,
    },
];

pub(super) const VERTEX_2D_BUFFER_LAYOUT: wgpu::VertexBufferLayout<'static> =
    wgpu::VertexBufferLayout {
        array_stride: VERTEX_2D_STRIDE,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &VERTEX_2D_ATTRIBUTES,
    };

pub(super) fn create_ui_2d_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_is_hdr: bool,
    color_key_blend: bool,
    sample_count: u32,
) -> wgpu::RenderPipeline {
    let blend = if color_key_blend {
        Some(wgpu::BlendState::ALPHA_BLENDING)
    } else {
        None
    };
    let frag_constants = [("TARGET_IS_HDR", if target_is_hdr { 1.0 } else { 0.0 })];
    let target_format = if target_is_hdr {
        SCENE_HDR_FORMAT
    } else {
        SCENE_LDR_FORMAT
    };
    let depth_stencil = target_is_hdr.then_some(wgpu::DepthStencilState {
        format: SCENE_DEPTH_FORMAT,
        depth_write_enabled: Some(false),
        depth_compare: Some(wgpu::CompareFunction::Always),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    });
    let label = match (target_is_hdr, color_key_blend) {
        (true, true) => "openkor-ui-2d-hdr-blend-pipeline",
        (true, false) => "openkor-ui-2d-hdr-opaque-pipeline",
        (false, true) => "openkor-ui-2d-ldr-blend-pipeline",
        (false, false) => "openkor-ui-2d-ldr-opaque-pipeline",
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(VERTEX_2D_BUFFER_LAYOUT)],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &frag_constants,
                ..Default::default()
            },
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            front_face: wgpu::FrontFace::Ccw,
            cull_mode: None,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
            conservative: false,
        },
        depth_stencil,
        multisample: wgpu::MultisampleState {
            count: if target_is_hdr { sample_count } else { 1 },
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    })
}

pub(super) fn create_blit_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
    target_format: wgpu::TextureFormat,
    with_depth: bool,
    sample_count: u32,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("openkor-blit-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: target_format,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            ..Default::default()
        },
        depth_stencil: if with_depth {
            Some(wgpu::DepthStencilState {
                format: SCENE_DEPTH_FORMAT,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::Always),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            })
        } else {
            None
        },
        multisample: wgpu::MultisampleState {
            count: sample_count,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview_mask: None,
        cache: None,
    })
}

pub(super) fn create_overlay_pipeline(
    device: &wgpu::Device,
    layout: &wgpu::PipelineLayout,
    shader: &wgpu::ShaderModule,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("openkor-overlay-pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: OVERLAY_VERTEX_STRIDE,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &[
                    wgpu::VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: wgpu::VertexFormat::Float32x2,
                    },
                    wgpu::VertexAttribute {
                        offset: 8,
                        shader_location: 1,
                        format: wgpu::VertexFormat::Float32x2,
                    },
                    wgpu::VertexAttribute {
                        offset: 16,
                        shader_location: 2,
                        format: wgpu::VertexFormat::Unorm8x4,
                    },
                ],
            })],
            compilation_options: wgpu::PipelineCompilationOptions::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: SCENE_LDR_FORMAT,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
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
}

pub(super) fn create_r8_atlas(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    bgl: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    width: u32,
    height: u32,
    data: &[u8],
) -> (wgpu::Texture, wgpu::TextureView, wgpu::BindGroup) {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("openkor-overlay-atlas-r8"),
        size: wgpu::Extent3d {
            width,
            height,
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
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(width),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("openkor-overlay-atlas-bg"),
        layout: bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    (texture, view, bg)
}

pub(super) fn align_up_u64(value: u64, align: u64) -> u64 {
    let a = align.max(1);
    value.div_ceil(a) * a
}

/// Acquires the next swapchain frame, reconfiguring once on `Outdated`/`Lost`.
/// Returns `Ok(None)` on `Timeout`/`Occluded`, or `Ok(Some((frame, suboptimal)))`.
pub(super) fn acquire_surface_frame(
    device: &wgpu::Device,
    surface: &wgpu::Surface<'_>,
    config: &wgpu::SurfaceConfiguration,
) -> Result<Option<(wgpu::SurfaceTexture, bool)>, RenderError> {
    for reconfigured in [false, true] {
        let suffix = if reconfigured {
            " after reconfigure"
        } else {
            ""
        };
        match surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(tex) => return Ok(Some((tex, false))),
            wgpu::CurrentSurfaceTexture::Suboptimal(tex) => return Ok(Some((tex, true))),
            wgpu::CurrentSurfaceTexture::Timeout => {
                log::warn!("openkor-render surface acquire timed out{suffix}; skipping frame");
                return Ok(None);
            }
            wgpu::CurrentSurfaceTexture::Occluded => return Ok(None),
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost
                if !reconfigured =>
            {
                surface.configure(device, config);
            }
            wgpu::CurrentSurfaceTexture::Outdated => {
                return Err(RenderError::SurfaceAcquire(
                    "surface remained outdated after reconfigure".into(),
                ));
            }
            wgpu::CurrentSurfaceTexture::Lost => {
                return Err(RenderError::SurfaceAcquire(
                    "surface remained lost after reconfigure".into(),
                ));
            }
            wgpu::CurrentSurfaceTexture::Validation => {
                return Err(RenderError::SurfaceAcquire(format!(
                    "surface validation error{suffix}"
                )));
            }
        }
    }
    unreachable!("second iteration always returns")
}

#[cfg(test)]
mod tests {
    use super::select_present_mode;

    #[test]
    fn select_present_mode_prefers_mailbox_when_uncapped_and_supported() {
        use wgpu::PresentMode;

        // VSync on always uses AutoVsync even when Mailbox is available.
        assert_eq!(
            select_present_mode(true, &[PresentMode::Fifo, PresentMode::Mailbox]),
            PresentMode::AutoVsync
        );
        assert_eq!(
            select_present_mode(true, &[PresentMode::Fifo, PresentMode::Immediate]),
            PresentMode::AutoVsync
        );
        // Uncapped prefers Mailbox when advertised by the surface (Vulkan/DX12/Wayland).
        assert_eq!(
            select_present_mode(
                false,
                &[
                    PresentMode::Fifo,
                    PresentMode::Immediate,
                    PresentMode::Mailbox
                ]
            ),
            PresentMode::Mailbox
        );
        // Uncapped falls back to AutoNoVsync when Mailbox is unavailable (e.g. macOS Metal).
        assert_eq!(
            select_present_mode(false, &[PresentMode::Fifo, PresentMode::Immediate]),
            PresentMode::AutoNoVsync
        );
        assert_eq!(select_present_mode(false, &[]), PresentMode::AutoNoVsync);
    }
}
