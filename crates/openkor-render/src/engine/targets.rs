//! Offscreen scene render targets (`FrameTargets`): decoupled HDR/MSAA/depth, native LDR,
//! `GrabbedScene` snapshot, and format-tracked windscreen refraction buffer.

use super::init::{
    create_hdr_targets, create_ldr_target, create_scene_depth, create_scene_hdr_msaa,
};
use super::resources::create_tex_sampler_bg;
use super::{sanitize_render_scale, scaled_hdr_dims};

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
    }
}
