//! Offscreen scene render targets (`FrameTargets`): decoupled HDR/MSAA/depth, native LDR,
//! `GrabbedScene` snapshot, format-tracked windscreen refraction buffer, and lazy Desktop
//! Prepass / GTAO / SSR / Bloom / FXAA targets.

use std::num::NonZeroU64;

use crate::shaders::{GTAO_UNIFORMS_SIZE, SSR_UNIFORMS_SIZE};
use crate::types::resolve_auto_render_scale;

use super::init::{
    create_hdr_targets, create_ldr_target, create_scene_depth, create_scene_hdr_msaa,
};
use super::resources::create_tex_sampler_bg;
use super::{
    PREPASS_NORMAL_ROUGH_FORMAT, REVERSED_Z_FAR, SCENE_DEPTH_FORMAT, SCENE_HDR_FORMAT,
    SCENE_LDR_FORMAT, sanitize_render_scale, scaled_hdr_dims,
};

/// Lazily allocated Desktop-only Prepass targets shared by GTAO and SSR (`normal_rough`,
/// `scene_depth_1x`, and `depth_resolve_bg`).
pub(crate) struct PrepassTargets {
    pub(crate) hdr_width: u32,
    pub(crate) hdr_height: u32,
    pub(crate) msaa_samples: u32,
    pub(crate) _normal_rough_1x: wgpu::Texture,
    pub(crate) normal_rough_1x_view: wgpu::TextureView,
    pub(crate) normal_rough_msaa: Option<(wgpu::Texture, wgpu::TextureView)>,
    pub(crate) scene_depth_1x: Option<(wgpu::Texture, wgpu::TextureView)>,
    pub(crate) depth_resolve_bg: Option<wgpu::BindGroup>,
}

impl PrepassTargets {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hdr_width: u32,
        hdr_height: u32,
        msaa_samples: u32,
        scene_depth_view: &wgpu::TextureView,
        depth_resolve_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let normal_rough_1x = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("openkor-normal-rough-1x"),
            size: wgpu::Extent3d {
                width: hdr_width,
                height: hdr_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: PREPASS_NORMAL_ROUGH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let normal_rough_1x_view =
            normal_rough_1x.create_view(&wgpu::TextureViewDescriptor::default());

        let normal_rough_msaa = (msaa_samples > 1).then(|| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("openkor-normal-rough-msaa"),
                size: wgpu::Extent3d {
                    width: hdr_width,
                    height: hdr_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: msaa_samples,
                dimension: wgpu::TextureDimension::D2,
                format: PREPASS_NORMAL_ROUGH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        });

        let scene_depth_1x = (msaa_samples > 1).then(|| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("openkor-scene-depth-1x"),
                size: wgpu::Extent3d {
                    width: hdr_width,
                    height: hdr_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SCENE_DEPTH_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        });

        let depth_resolve_bg = (msaa_samples > 1).then(|| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("openkor-depth-resolve-bg"),
                layout: depth_resolve_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(scene_depth_view),
                }],
            })
        });

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("openkor-prepass-targets-init-enc"),
        });
        {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("openkor-normal-rough-1x-clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &normal_rough_1x_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.5,
                            g: 0.5,
                            b: 1.0,
                            a: 0.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
        }
        if let Some((_, depth_1x_view)) = &scene_depth_1x {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("openkor-scene-depth-1x-clear"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: depth_1x_view,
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

        Self {
            hdr_width,
            hdr_height,
            msaa_samples,
            _normal_rough_1x: normal_rough_1x,
            normal_rough_1x_view,
            normal_rough_msaa,
            scene_depth_1x,
            depth_resolve_bg,
        }
    }

    #[inline]
    pub(crate) fn resolved_depth_view<'a>(
        &'a self,
        scene_depth_view: &'a wgpu::TextureView,
    ) -> &'a wgpu::TextureView {
        self.scene_depth_1x
            .as_ref()
            .map_or(scene_depth_view, |(_, v)| v)
    }

    #[inline]
    pub(crate) fn matches(&self, hdr_w: u32, hdr_h: u32, msaa: u32) -> bool {
        self.hdr_width == hdr_w && self.hdr_height == hdr_h && self.msaa_samples == msaa
    }
}

/// Lazily allocated Desktop half-res `R8Unorm` GTAO targets (`ao_raw`, `ao_blur_h`, `ao_final`).
pub(crate) struct AoTargets {
    pub(crate) hdr_width: u32,
    pub(crate) hdr_height: u32,
    pub(crate) msaa_samples: u32,
    pub(crate) ao_width: u32,
    pub(crate) ao_height: u32,
    pub(crate) _ao_raw: wgpu::Texture,
    pub(crate) ao_raw_view: wgpu::TextureView,
    pub(crate) _ao_blur_h: wgpu::Texture,
    pub(crate) ao_blur_h_view: wgpu::TextureView,
    pub(crate) _ao_final: wgpu::Texture,
    pub(crate) ao_final_view: wgpu::TextureView,
    pub(crate) gtao_bg: wgpu::BindGroup,
    pub(crate) gtao_blur_h_bg: wgpu::BindGroup,
    pub(crate) gtao_blur_v_bg: wgpu::BindGroup,
}

impl AoTargets {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hdr_width: u32,
        hdr_height: u32,
        msaa_samples: u32,
        resolved_depth_view: &wgpu::TextureView,
        normal_rough_1x_view: &wgpu::TextureView,
        gtao_ub: &wgpu::Buffer,
        gtao_bgl: &wgpu::BindGroupLayout,
        gtao_blur_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let half_w = (hdr_width / 2).max(1);
        let half_h = (hdr_height / 2).max(1);
        let max_ao = half_w.max(half_h);
        // Cap GTAO long edge at 640 px (exact half-res at 720p; avoids 7x depth-cache thrashing at 4K/Retina).
        let (ao_width, ao_height) = if max_ao > 640 {
            (
                ((half_w * 640) / max_ao).max(1),
                ((half_h * 640) / max_ao).max(1),
            )
        } else {
            (half_w, half_h)
        };
        let mk_ao_tex = |label: &'static str| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: ao_width,
                    height: ao_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (ao_raw, ao_raw_view) = mk_ao_tex("openkor-gtao-raw");
        let (ao_blur_h, ao_blur_h_view) = mk_ao_tex("openkor-gtao-blur-h");
        let (ao_final, ao_final_view) = mk_ao_tex("openkor-gtao-final");

        let gtao_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("openkor-gtao-bg"),
            layout: gtao_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: gtao_ub,
                        offset: 0,
                        size: NonZeroU64::new(GTAO_UNIFORMS_SIZE),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(resolved_depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(normal_rough_1x_view),
                },
            ],
        });
        let mk_blur_bg = |label: &'static str, src_view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: gtao_blur_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: gtao_ub,
                            offset: 0,
                            size: NonZeroU64::new(GTAO_UNIFORMS_SIZE),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(src_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(resolved_depth_view),
                    },
                ],
            })
        };
        let gtao_blur_h_bg = mk_blur_bg("openkor-gtao-blur-h-bg", &ao_raw_view);
        let gtao_blur_v_bg = mk_blur_bg("openkor-gtao-blur-v-bg", &ao_blur_h_view);

        // Clear all three R8Unorm targets to 1.0 (unoccluded) on creation for Vulkan layout safety.
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("openkor-gtao-targets-init-enc"),
        });
        for view in [&ao_raw_view, &ao_blur_h_view, &ao_final_view] {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("openkor-gtao-init-clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
        }
        queue.submit(core::iter::once(encoder.finish()));

        Self {
            hdr_width,
            hdr_height,
            msaa_samples,
            ao_width,
            ao_height,
            _ao_raw: ao_raw,
            ao_raw_view,
            _ao_blur_h: ao_blur_h,
            ao_blur_h_view,
            _ao_final: ao_final,
            ao_final_view,
            gtao_bg,
            gtao_blur_h_bg,
            gtao_blur_v_bg,
        }
    }

    #[inline]
    pub(crate) fn matches(&self, hdr_w: u32, hdr_h: u32, msaa: u32) -> bool {
        self.hdr_width == hdr_w && self.hdr_height == hdr_h && self.msaa_samples == msaa
    }
}

/// Lazily allocated Desktop-only targets for Pass 6 split single-mip Hi-Z + SSR + bilateral
/// composite + MSAA 3D cabin composite buffer `cab_1x`.
pub(crate) struct SsrTargets {
    pub(crate) hdr_width: u32,
    pub(crate) hdr_height: u32,
    pub(crate) msaa_samples: u32,
    pub(crate) ssr_width: u32,
    pub(crate) ssr_height: u32,
    pub(crate) scale_divisor: u32,
    pub(crate) _depth_hiz_0: wgpu::Texture,
    pub(crate) depth_hiz_0_view: wgpu::TextureView,
    pub(crate) hiz_0_dims: (u32, u32),
    pub(crate) hiz_src_0_bg: wgpu::BindGroup,
    pub(crate) _depth_hiz_1: wgpu::Texture,
    pub(crate) depth_hiz_1_view: wgpu::TextureView,
    pub(crate) hiz_1_dims: (u32, u32),
    pub(crate) hiz_src_1_bg: wgpu::BindGroup,
    pub(crate) _ssr_ping: wgpu::Texture,
    pub(crate) ssr_ping_view: wgpu::TextureView,
    pub(crate) _ssr_pong: wgpu::Texture,
    pub(crate) ssr_pong_view: wgpu::TextureView,
    pub(crate) cab_1x: Option<(wgpu::Texture, wgpu::TextureView, wgpu::BindGroup)>,
    pub(crate) ssr_bgs: [wgpu::BindGroup; 2],
    pub(crate) ssr_composite_bgs: [wgpu::BindGroup; 2],
    pub(crate) ssr_curr_index: usize,
    pub(crate) ssr_history_valid: bool,
}

impl SsrTargets {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hdr_width: u32,
        hdr_height: u32,
        msaa_samples: u32,
        scale_divisor: u32,
        scene_hdr_view: &wgpu::TextureView,
        resolved_depth_view: &wgpu::TextureView,
        normal_rough_1x_view: &wgpu::TextureView,
        env_cube_view: &wgpu::TextureView,
        ssr_ub: &wgpu::Buffer,
        env_linear_sampler: &wgpu::Sampler,
        blit_tex_bgl: &wgpu::BindGroupLayout,
        blit_linear_sampler: &wgpu::Sampler,
        depth_hiz_from_depth_bgl: &wgpu::BindGroupLayout,
        depth_hiz_from_hiz_bgl: &wgpu::BindGroupLayout,
        ssr_bgl: &wgpu::BindGroupLayout,
        ssr_composite_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let div = scale_divisor.max(1);
        let ssr_width = (hdr_width / div).max(1);
        let ssr_height = (hdr_height / div).max(1);

        let mk_ssr_tex = |label: &'static str| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: ssr_width,
                    height: ssr_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SCENE_HDR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (ssr_ping, ssr_ping_view) = mk_ssr_tex("openkor-ssr-ping");
        let (ssr_pong, ssr_pong_view) = mk_ssr_tex("openkor-ssr-pong");

        let cab_1x = (msaa_samples > 1).then(|| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("openkor-cab-1x"),
                size: wgpu::Extent3d {
                    width: hdr_width,
                    height: hdr_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SCENE_HDR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let bg = create_tex_sampler_bg(
                device,
                "openkor-cab-1x-blit-bg",
                blit_tex_bgl,
                &view,
                blit_linear_sampler,
            );
            (tex, view, bg)
        });

        // Split single-mip conservative Max-Z Reversed-Z Hi-Z targets (`1/2`, `1/4` res, `R32Float`)
        // to avoid same-texture mip-to-mip barrier stalls on Metal/Vulkan (Deviation DEV-041).
        let hiz_0_dims = ((hdr_width / 2).max(1), (hdr_height / 2).max(1));
        let hiz_1_dims = ((hiz_0_dims.0 / 2).max(1), (hiz_0_dims.1 / 2).max(1));
        let mk_hiz_tex = |label: &'static str, (w, h): (u32, u32)| {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R32Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            (tex, view)
        };
        let (depth_hiz_0, depth_hiz_0_view) = mk_hiz_tex("openkor-depth-hiz-0", hiz_0_dims);
        let (depth_hiz_1, depth_hiz_1_view) = mk_hiz_tex("openkor-depth-hiz-1", hiz_1_dims);
        let hiz_src_0_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("openkor-depth-hiz-src-0-bg"),
            layout: depth_hiz_from_depth_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(resolved_depth_view),
            }],
        });
        let hiz_src_1_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("openkor-depth-hiz-src-1-bg"),
            layout: depth_hiz_from_hiz_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&depth_hiz_0_view),
            }],
        });

        let mk_ssr_bg = |label: &'static str, prev_view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: ssr_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: ssr_ub,
                            offset: 0,
                            size: NonZeroU64::new(SSR_UNIFORMS_SIZE),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(scene_hdr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(resolved_depth_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(normal_rough_1x_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(env_cube_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(prev_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::Sampler(env_linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(&depth_hiz_0_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(&depth_hiz_1_view),
                    },
                ],
            })
        };
        let ssr_bgs = [
            mk_ssr_bg("openkor-ssr-bg-0", &ssr_pong_view),
            mk_ssr_bg("openkor-ssr-bg-1", &ssr_ping_view),
        ];

        let mk_comp_bg = |label: &'static str, curr_view: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: ssr_composite_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: ssr_ub,
                            offset: 0,
                            size: NonZeroU64::new(SSR_UNIFORMS_SIZE),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(curr_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(normal_rough_1x_view),
                    },
                ],
            })
        };
        let ssr_composite_bgs = [
            mk_comp_bg("openkor-ssr-comp-bg-0", &ssr_ping_view),
            mk_comp_bg("openkor-ssr-comp-bg-1", &ssr_pong_view),
        ];

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("openkor-ssr-targets-init-enc"),
        });
        for view in [&ssr_ping_view, &ssr_pong_view] {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("openkor-ssr-init-clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
        }
        if let Some((_, cab_view, _)) = &cab_1x {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("openkor-cab-1x-clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: cab_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                ..Default::default()
            });
        }
        for hiz_view in [&depth_hiz_0_view, &depth_hiz_1_view] {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("openkor-depth-hiz-clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: hiz_view,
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
        queue.submit(core::iter::once(encoder.finish()));

        Self {
            hdr_width,
            hdr_height,
            msaa_samples,
            ssr_width,
            ssr_height,
            scale_divisor: div,
            _depth_hiz_0: depth_hiz_0,
            depth_hiz_0_view,
            hiz_0_dims,
            hiz_src_0_bg,
            _depth_hiz_1: depth_hiz_1,
            depth_hiz_1_view,
            hiz_1_dims,
            hiz_src_1_bg,
            _ssr_ping: ssr_ping,
            ssr_ping_view,
            _ssr_pong: ssr_pong,
            ssr_pong_view,
            cab_1x,
            ssr_bgs,
            ssr_composite_bgs,
            ssr_curr_index: 0,
            ssr_history_valid: false,
        }
    }

    #[inline]
    pub(crate) fn matches(&self, hdr_w: u32, hdr_h: u32, msaa: u32, div: u32) -> bool {
        self.hdr_width == hdr_w
            && self.hdr_height == hdr_h
            && self.msaa_samples == msaa
            && self.scale_divisor == div
    }
}

/// Lazily allocated 4-mip `Rgba16Float` pyramid for energy-conserving HDR Bloom (all 4 OSes).
/// Uses separate per-mip textures (avoiding cross-mip same-texture hazard stalls on Metal/Vulkan)
/// and caps mip-0 long edge at `768` px so Retina/4K displays stay cache-resident.
pub(crate) struct BloomTargets {
    pub(crate) hdr_width: u32,
    pub(crate) hdr_height: u32,
    pub(crate) _mip_textures: Vec<wgpu::Texture>,
    pub(crate) mip_views: Vec<wgpu::TextureView>,
    pub(crate) mip_dims: Vec<(u32, u32)>,
    /// Bind groups for downsample: `[0]` reads `scene_hdr_view`, `[k]` reads `mip_views[k - 1]`.
    pub(crate) down_bgs: Vec<wgpu::BindGroup>,
    /// Bind groups for upsample: `[k]` (`k = 0..mips-1`) reads `mip_views[k + 1]`.
    pub(crate) up_bgs: Vec<wgpu::BindGroup>,
}

impl BloomTargets {
    pub(crate) fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        hdr_width: u32,
        hdr_height: u32,
        scene_hdr_view: &wgpu::TextureView,
        blit_tex_bgl: &wgpu::BindGroupLayout,
        blit_linear_sampler: &wgpu::Sampler,
    ) -> Self {
        let half_w = (hdr_width / 2).max(1);
        let half_h = (hdr_height / 2).max(1);
        let max_half = half_w.max(half_h);
        let (w0, h0) = if max_half > 512 {
            (
                ((half_w * 512) / max_half).max(1),
                ((half_h * 512) / max_half).max(1),
            )
        } else {
            (half_w, half_h)
        };
        let max_levels = (32 - w0.max(h0).leading_zeros()).max(1);
        let mips = max_levels.min(4);
        let mut mip_textures = Vec::with_capacity(mips as usize);
        let mut mip_views = Vec::with_capacity(mips as usize);
        let mut mip_dims = Vec::with_capacity(mips as usize);
        for level in 0..mips {
            let mw = (w0 >> level).max(1);
            let mh = (h0 >> level).max(1);
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("openkor-bloom-mip-tex"),
                size: wgpu::Extent3d {
                    width: mw,
                    height: mh,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SCENE_HDR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            mip_dims.push((mw, mh));
            mip_textures.push(tex);
            mip_views.push(view);
        }
        let mut down_bgs = Vec::with_capacity(mips as usize);
        down_bgs.push(create_tex_sampler_bg(
            device,
            "openkor-bloom-down-0-bg",
            blit_tex_bgl,
            scene_hdr_view,
            blit_linear_sampler,
        ));
        for level in 1..(mips as usize) {
            down_bgs.push(create_tex_sampler_bg(
                device,
                "openkor-bloom-down-mip-bg",
                blit_tex_bgl,
                &mip_views[level - 1],
                blit_linear_sampler,
            ));
        }
        let mut up_bgs = Vec::with_capacity((mips as usize).saturating_sub(1));
        for level in 0..(mips as usize).saturating_sub(1) {
            up_bgs.push(create_tex_sampler_bg(
                device,
                "openkor-bloom-up-mip-bg",
                blit_tex_bgl,
                &mip_views[level + 1],
                blit_linear_sampler,
            ));
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("openkor-bloom-init-enc"),
        });
        for view in &mip_views {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("openkor-bloom-init-clear"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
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
        queue.submit(core::iter::once(encoder.finish()));

        Self {
            hdr_width,
            hdr_height,
            _mip_textures: mip_textures,
            mip_views,
            mip_dims,
            down_bgs,
            up_bgs,
        }
    }

    #[inline]
    pub(crate) fn matches(&self, hdr_w: u32, hdr_h: u32) -> bool {
        self.hdr_width == hdr_w && self.hdr_height == hdr_h
    }
}

/// Lazily allocated native-resolution LDR+luma intermediate target for 3D-only FXAA when `msaa == 1`.
pub(crate) struct FxaaTarget {
    pub(crate) scene_width: u32,
    pub(crate) scene_height: u32,
    pub(crate) _ldr_luma: wgpu::Texture,
    pub(crate) ldr_luma_view: wgpu::TextureView,
    pub(crate) fxaa_bg: wgpu::BindGroup,
}

impl FxaaTarget {
    pub(crate) fn new(
        device: &wgpu::Device,
        scene_width: u32,
        scene_height: u32,
        blit_tex_bgl: &wgpu::BindGroupLayout,
        blit_linear_sampler: &wgpu::Sampler,
    ) -> Self {
        let ldr_luma = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("openkor-fxaa-src-ldr"),
            size: wgpu::Extent3d {
                width: scene_width,
                height: scene_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: SCENE_LDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let ldr_luma_view = ldr_luma.create_view(&wgpu::TextureViewDescriptor::default());
        let fxaa_bg = create_tex_sampler_bg(
            device,
            "openkor-fxaa-src-bg",
            blit_tex_bgl,
            &ldr_luma_view,
            blit_linear_sampler,
        );
        Self {
            scene_width,
            scene_height,
            _ldr_luma: ldr_luma,
            ldr_luma_view,
            fxaa_bg,
        }
    }

    #[inline]
    pub(crate) fn matches(&self, w: u32, h: u32) -> bool {
        self.scene_width == w && self.scene_height == h
    }
}

/// Owns all offscreen scene color/depth render targets and their blit bind groups.
pub(crate) struct FrameTargets {
    pub(crate) scene_width: u32,
    pub(crate) scene_height: u32,
    pub(crate) hdr_width: u32,
    pub(crate) hdr_height: u32,
    pub(crate) render_scale: f32,
    pub(crate) auto_render_scale: bool,
    pub(crate) msaa_samples: u32,
    pub(crate) scene_hdr: wgpu::Texture,
    pub(crate) scene_hdr_view: wgpu::TextureView,
    pub(crate) scene_hdr_msaa: Option<(wgpu::Texture, wgpu::TextureView)>,
    pub(crate) scene_ldr: wgpu::Texture,
    pub(crate) scene_ldr_view: wgpu::TextureView,
    pub(crate) scene_depth: wgpu::Texture,
    pub(crate) scene_depth_view: wgpu::TextureView,
    pub(crate) scene_hdr_blit_bg: wgpu::BindGroup,
    pub(crate) scene_ldr_blit_bg: wgpu::BindGroup,
    pub(crate) prepass: Option<PrepassTargets>,
    pub(crate) ao: Option<AoTargets>,
    pub(crate) ssr: Option<SsrTargets>,
    pub(crate) bloom: Option<BloomTargets>,
    pub(crate) fxaa: Option<FxaaTarget>,
    pub(crate) grabbed_scene: Option<(wgpu::Texture, wgpu::TextureView, u32, u32, u64)>,
    pub(crate) grabbed_valid: bool,
    pub(crate) grabbed_blit_bg: Option<wgpu::BindGroup>,
    pub(crate) glass_env_target: Option<(
        wgpu::Texture,
        wgpu::TextureView,
        u32,
        u32,
        wgpu::TextureFormat,
    )>,
}

impl FrameTargets {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        device: &wgpu::Device,
        blit_tex_bgl: &wgpu::BindGroupLayout,
        blit_linear_sampler: &wgpu::Sampler,
        scene_width: u32,
        scene_height: u32,
        render_scale: f32,
        auto_render_scale: bool,
        msaa_samples: u32,
        max_dim: u32,
    ) -> Self {
        let render_scale = if auto_render_scale {
            resolve_auto_render_scale(scene_width, scene_height)
        } else {
            sanitize_render_scale(render_scale)
        };
        let (hdr_width, hdr_height) =
            scaled_hdr_dims(scene_width, scene_height, render_scale, max_dim);
        let hdr_targets = create_hdr_targets(device, hdr_width, hdr_height, msaa_samples);
        let (scene_ldr, scene_ldr_view) = create_ldr_target(device, scene_width, scene_height);
        let scene_hdr_blit_bg = create_tex_sampler_bg(
            device,
            "openkor-scene-hdr-blit-bg",
            blit_tex_bgl,
            &hdr_targets.hdr_view,
            blit_linear_sampler,
        );
        let scene_ldr_blit_bg = create_tex_sampler_bg(
            device,
            "openkor-scene-ldr-blit-bg",
            blit_tex_bgl,
            &scene_ldr_view,
            blit_linear_sampler,
        );
        Self {
            scene_width,
            scene_height,
            hdr_width,
            hdr_height,
            render_scale,
            auto_render_scale,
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
            prepass: None,
            ao: None,
            ssr: None,
            bloom: None,
            fxaa: None,
            grabbed_scene: None,
            grabbed_valid: false,
            grabbed_blit_bg: None,
            glass_env_target: None,
        }
    }

    /// Reallocates ONLY the HDR/MSAA/depth targets when scaled dimensions change.
    /// Returns `true` when targets were recreated.
    pub(crate) fn update_render_scale(
        &mut self,
        device: &wgpu::Device,
        blit_tex_bgl: &wgpu::BindGroupLayout,
        blit_linear_sampler: &wgpu::Sampler,
        scale: f32,
        max_dim: u32,
    ) -> bool {
        let clamped = sanitize_render_scale(scale);
        self.render_scale = clamped;
        let (new_w, new_h) = scaled_hdr_dims(self.scene_width, self.scene_height, clamped, max_dim);
        if new_w == self.hdr_width && new_h == self.hdr_height {
            return false;
        }
        let hdr_targets = create_hdr_targets(device, new_w, new_h, self.msaa_samples);
        self.hdr_width = new_w;
        self.hdr_height = new_h;
        self.scene_hdr = hdr_targets.hdr;
        self.scene_hdr_view = hdr_targets.hdr_view;
        self.scene_hdr_msaa = hdr_targets.hdr_msaa;
        self.scene_depth = hdr_targets.depth;
        self.scene_depth_view = hdr_targets.depth_view;
        self.scene_hdr_blit_bg = create_tex_sampler_bg(
            device,
            "openkor-scene-hdr-blit-bg",
            blit_tex_bgl,
            &self.scene_hdr_view,
            blit_linear_sampler,
        );
        self.prepass = None;
        self.ao = None;
        self.ssr = None;
        self.bloom = None;
        true
    }

    /// Recreates MSAA color + depth targets for a new sample count while preserving
    /// single-sample `scene_hdr` and `scene_ldr`.
    pub(crate) fn recreate_msaa(&mut self, device: &wgpu::Device, sample_count: u32) {
        self.msaa_samples = sample_count;
        self.scene_hdr_msaa =
            create_scene_hdr_msaa(device, self.hdr_width, self.hdr_height, sample_count);
        let (depth, depth_view) =
            create_scene_depth(device, self.hdr_width, self.hdr_height, sample_count);
        self.scene_depth = depth;
        self.scene_depth_view = depth_view;
        self.prepass = None;
        self.ao = None;
        self.ssr = None;
        if sample_count > 1 {
            self.fxaa = None;
        }
    }

    /// Recreates both native LDR and scaled HDR/MSAA/depth targets after a window resize.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resize(
        &mut self,
        device: &wgpu::Device,
        blit_tex_bgl: &wgpu::BindGroupLayout,
        blit_linear_sampler: &wgpu::Sampler,
        width: u32,
        height: u32,
        max_dim: u32,
    ) {
        if self.auto_render_scale {
            self.render_scale = resolve_auto_render_scale(width, height);
        }
        let (new_hdr_w, new_hdr_h) = scaled_hdr_dims(width, height, self.render_scale, max_dim);
        let hdr_targets = create_hdr_targets(device, new_hdr_w, new_hdr_h, self.msaa_samples);
        let (scene_ldr, scene_ldr_view) = create_ldr_target(device, width, height);
        self.scene_width = width;
        self.scene_height = height;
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
            device,
            "openkor-scene-hdr-blit-bg",
            blit_tex_bgl,
            &self.scene_hdr_view,
            blit_linear_sampler,
        );
        self.scene_ldr_blit_bg = create_tex_sampler_bg(
            device,
            "openkor-scene-ldr-blit-bg",
            blit_tex_bgl,
            &self.scene_ldr_view,
            blit_linear_sampler,
        );
        self.prepass = None;
        self.ao = None;
        self.ssr = None;
        self.bloom = None;
        self.fxaa = None;
    }

    /// Exact byte footprint of all currently allocated `FrameTargets` GPU textures.
    pub(crate) fn estimated_vram_bytes(&self) -> u64 {
        let hdr_px = (self.hdr_width as u64) * (self.hdr_height as u64);
        let scene_px = (self.scene_width as u64) * (self.scene_height as u64);
        let msaa = self.msaa_samples.max(1) as u64;

        let mut total = hdr_px * 8 + hdr_px * 4 * msaa + scene_px * 4;
        if self.scene_hdr_msaa.is_some() {
            total += hdr_px * 8 * msaa;
        }
        if let Some(prepass) = &self.prepass {
            let pp_px = (prepass.hdr_width as u64) * (prepass.hdr_height as u64);
            let pp_msaa = prepass.msaa_samples.max(1) as u64;
            total += pp_px * 4;
            if prepass.normal_rough_msaa.is_some() {
                total += pp_px * 4 * pp_msaa;
            }
            if prepass.scene_depth_1x.is_some() {
                total += pp_px * 4;
            }
        }
        if let Some(ao) = &self.ao {
            let ao_px = (ao.ao_width as u64) * (ao.ao_height as u64);
            total += 3 * ao_px;
        }
        if let Some(ssr) = &self.ssr {
            let ssr_px = (ssr.ssr_width as u64) * (ssr.ssr_height as u64);
            let hiz0_px = (ssr.hiz_0_dims.0 as u64) * (ssr.hiz_0_dims.1 as u64);
            let hiz1_px = (ssr.hiz_1_dims.0 as u64) * (ssr.hiz_1_dims.1 as u64);
            total += 2 * ssr_px * 8 + hiz0_px * 4 + hiz1_px * 4;
            if ssr.cab_1x.is_some() {
                total += (ssr.hdr_width as u64) * (ssr.hdr_height as u64) * 8;
            }
        }
        if let Some(bloom) = &self.bloom {
            for &(mw, mh) in &bloom.mip_dims {
                total += (mw as u64) * (mh as u64) * 8;
            }
        }
        if let Some(fxaa) = &self.fxaa {
            total += (fxaa.scene_width as u64) * (fxaa.scene_height as u64) * 4;
        }
        if let Some((_, _, gw, gh, _)) = &self.grabbed_scene {
            total += (*gw as u64) * (*gh as u64) * 4;
        }
        if let Some((_, _, gw, gh, fmt)) = &self.glass_env_target {
            let bpp = match fmt {
                wgpu::TextureFormat::Rgba16Float => 8u64,
                _ => 4u64,
            };
            total += (*gw as u64) * (*gh as u64) * bpp;
        }
        total
    }
}
