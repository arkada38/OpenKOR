//! Offscreen scene render targets (`FrameTargets`): decoupled HDR/MSAA/depth, native LDR,
//! `GrabbedScene` snapshot, format-tracked windscreen refraction buffer, and lazy Desktop-only
//! Prepass + SSR + MSAA-cab targets (`SsrTargets`).

use std::num::NonZeroU64;

use crate::shaders::SSR_UNIFORMS_SIZE;

use super::init::{
    create_hdr_targets, create_ldr_target, create_scene_depth, create_scene_hdr_msaa,
};
use super::resources::create_tex_sampler_bg;
use super::{
    REVERSED_Z_FAR, SCENE_DEPTH_FORMAT, SCENE_HDR_FORMAT, sanitize_render_scale, scaled_hdr_dims,
};

/// Lazily allocated Desktop-only targets for Pass 3 Prepass, Pass 3.5 Depth Resolve,
/// Pass 6 SSR + bilateral composite, and Pass 8 MSAA 3D cabin compositing.
pub(crate) struct SsrTargets {
    pub(crate) hdr_width: u32,
    pub(crate) hdr_height: u32,
    pub(crate) msaa_samples: u32,
    pub(crate) ssr_width: u32,
    pub(crate) ssr_height: u32,
    pub(crate) scale_divisor: u32,
    pub(crate) _normal_rough_1x: wgpu::Texture,
    pub(crate) normal_rough_1x_view: wgpu::TextureView,
    pub(crate) normal_rough_msaa: Option<(wgpu::Texture, wgpu::TextureView)>,
    pub(crate) scene_depth_1x: Option<(wgpu::Texture, wgpu::TextureView)>,
    pub(crate) _depth_hiz: wgpu::Texture,
    pub(crate) hiz_mip_views: Vec<wgpu::TextureView>,
    pub(crate) hiz_mip_dims: Vec<(u32, u32)>,
    pub(crate) hiz_src_bgs: Vec<wgpu::BindGroup>,
    pub(crate) _ssr_ping: wgpu::Texture,
    pub(crate) ssr_ping_view: wgpu::TextureView,
    pub(crate) _ssr_pong: wgpu::Texture,
    pub(crate) ssr_pong_view: wgpu::TextureView,
    pub(crate) cab_1x: Option<(wgpu::Texture, wgpu::TextureView, wgpu::BindGroup)>,
    pub(crate) depth_resolve_bg: Option<wgpu::BindGroup>,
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
        scene_depth_view: &wgpu::TextureView,
        env_cube_view: &wgpu::TextureView,
        ssr_ub: &wgpu::Buffer,
        env_linear_sampler: &wgpu::Sampler,
        blit_tex_bgl: &wgpu::BindGroupLayout,
        blit_linear_sampler: &wgpu::Sampler,
        depth_resolve_bgl: &wgpu::BindGroupLayout,
        depth_hiz_from_depth_bgl: &wgpu::BindGroupLayout,
        depth_hiz_from_hiz_bgl: &wgpu::BindGroupLayout,
        ssr_bgl: &wgpu::BindGroupLayout,
        ssr_composite_bgl: &wgpu::BindGroupLayout,
    ) -> Self {
        let div = scale_divisor.max(1);
        let ssr_width = (hdr_width / div).max(1);
        let ssr_height = (hdr_height / div).max(1);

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
            format: SCENE_HDR_FORMAT,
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
                format: SCENE_HDR_FORMAT,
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

        let resolved_depth_view = scene_depth_1x.as_ref().map_or(scene_depth_view, |(_, v)| v);

        // Conservative Max-Z Reversed-Z Hi-Z pyramid (`1/2`, `1/4` res, `R32Float`).
        let hiz_w0 = (hdr_width / 2).max(1);
        let hiz_h0 = (hdr_height / 2).max(1);
        let max_levels = (32 - hiz_w0.max(hiz_h0).leading_zeros()).max(1);
        let hiz_mips = max_levels.min(2);
        let depth_hiz = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("openkor-depth-hiz"),
            size: wgpu::Extent3d {
                width: hiz_w0,
                height: hiz_h0,
                depth_or_array_layers: 1,
            },
            mip_level_count: hiz_mips,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
            texture_binding_view_dimension: None,
        });
        let depth_hiz_full_view = depth_hiz.create_view(&wgpu::TextureViewDescriptor::default());
        let mut hiz_mip_views = Vec::with_capacity(hiz_mips as usize);
        let mut hiz_mip_dims = Vec::with_capacity(hiz_mips as usize);
        for level in 0..hiz_mips {
            let mw = (hiz_w0 >> level).max(1);
            let mh = (hiz_h0 >> level).max(1);
            hiz_mip_dims.push((mw, mh));
            hiz_mip_views.push(depth_hiz.create_view(&wgpu::TextureViewDescriptor {
                label: Some("openkor-depth-hiz-mip"),
                base_mip_level: level,
                mip_level_count: Some(1),
                ..Default::default()
            }));
        }
        let mut hiz_src_bgs = Vec::with_capacity(hiz_mips as usize);
        hiz_src_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("openkor-depth-hiz-src-0"),
            layout: depth_hiz_from_depth_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(resolved_depth_view),
            }],
        }));
        for level in 1..(hiz_mips as usize) {
            hiz_src_bgs.push(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("openkor-depth-hiz-src-mip"),
                layout: depth_hiz_from_hiz_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hiz_mip_views[level - 1]),
                }],
            }));
        }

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
                        resource: wgpu::BindingResource::TextureView(&normal_rough_1x_view),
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
                        resource: wgpu::BindingResource::TextureView(&depth_hiz_full_view),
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
                        resource: wgpu::BindingResource::TextureView(&normal_rough_1x_view),
                    },
                ],
            })
        };
        let ssr_composite_bgs = [
            mk_comp_bg("openkor-ssr-comp-bg-0", &ssr_ping_view),
            mk_comp_bg("openkor-ssr-comp-bg-1", &ssr_pong_view),
        ];

        // Explicitly clear freshly created SSR ping/pong and normal/depth/cab targets to prevent
        // Vulkan uninitialized-layout or 0.0 * NaN hazards on frame 0.
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("openkor-ssr-targets-init-enc"),
        });
        for (label, view, clear_color) in [
            (
                "openkor-ssr-ping-clear",
                &ssr_ping_view,
                wgpu::Color::TRANSPARENT,
            ),
            (
                "openkor-ssr-pong-clear",
                &ssr_pong_view,
                wgpu::Color::TRANSPARENT,
            ),
            (
                "openkor-normal-rough-clear",
                &normal_rough_1x_view,
                wgpu::Color {
                    r: 0.0,
                    g: 0.0,
                    b: 1.0,
                    a: 0.0,
                },
            ),
        ] {
            let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(label),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(clear_color),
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
        for hiz_view in &hiz_mip_views {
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
            _normal_rough_1x: normal_rough_1x,
            normal_rough_1x_view,
            normal_rough_msaa,
            scene_depth_1x,
            _depth_hiz: depth_hiz,
            hiz_mip_views,
            hiz_mip_dims,
            hiz_src_bgs,
            _ssr_ping: ssr_ping,
            ssr_ping_view,
            _ssr_pong: ssr_pong,
            ssr_pong_view,
            cab_1x,
            depth_resolve_bg,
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

/// Owns all offscreen scene color/depth render targets and their blit bind groups.
pub(crate) struct FrameTargets {
    pub(crate) scene_width: u32,
    pub(crate) scene_height: u32,
    pub(crate) hdr_width: u32,
    pub(crate) hdr_height: u32,
    pub(crate) render_scale: f32,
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
    pub(crate) ssr: Option<SsrTargets>,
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
        msaa_samples: u32,
        max_dim: u32,
    ) -> Self {
        let render_scale = sanitize_render_scale(render_scale);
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
            ssr: None,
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
        self.ssr = None;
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
        self.ssr = None;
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
        self.ssr = None;
    }
}
