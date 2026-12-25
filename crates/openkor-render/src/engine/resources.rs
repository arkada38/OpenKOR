use std::num::NonZeroU64;
use std::sync::{Arc, Mutex};

use crate::math::{PrepassPipelineKey, SamplerKey, ScenePipelineKey, clamp_scissor_rect};
use crate::pixels::{
    convert_surface_to_rgba8, generate_rgba8_mip_srgb, generate_rgba8_mipmaps, max_mip_levels,
    mip_dimensions, pack_rgba8_readback, validate_readback_dst,
};
use crate::shaders::{
    BLIT_UNIFORMS_SIZE, BlitColorMode, CLEAR_UNIFORMS_SIZE, CLUSTER_DATA_BUFFER_BYTES,
    CULL_UNIFORMS_SIZE, FRAME_UNIFORMS_SIZE, GPU_LIGHT_SIZE, GlassRefractMode,
    MATERIAL_UNIFORMS_SIZE, OBJECT_INSTANCE_SIZE, OVERLAY_UNIFORMS_SIZE, SHADOW_PASS_UNIFORMS_SIZE,
    SHADOW_UNIFORMS_SIZE, SPOT_SHADOW_UNIFORMS_SIZE, UI_2D_UNIFORMS_SIZE, VERTEX_3D_WORDS,
    pack_blit_uniforms, pack_blit_uniforms_mode, push_vertex_3d,
};
use crate::types::{
    ReadbackFormat, ReadbackSource, RenderError, Rgba8MipLevel, ScissorRect, StaticBufferId,
    TextureColorSpace, TextureId, TextureMipLevel, TextureUploadDesc, Vertex3D,
};

use super::init::{align_up_u64, create_r8_atlas};
use super::{
    GpuStaticBuffer, GpuTexture, MAX_TEX_BIND_GROUPS, PendingOp, RenderEngine, SCENE_LDR_FORMAT,
    StaticBufferSlot, TexBindGroupKey, TexBindTarget, TextureSlot,
};

impl RenderEngine {
    /// Allocates or updates a texture from one or more retail-format mip levels.
    ///
    /// Pass `existing = TextureId::INVALID` to allocate a new handle, or pass an existing valid
    /// `TextureId` to update it in place (invalidating bind groups if dimensions/mip count change).
    pub fn upload_texture(
        &mut self,
        existing: TextureId,
        levels: &[TextureMipLevel<'_>],
        desc: TextureUploadDesc<'_>,
    ) -> Result<TextureId, RenderError> {
        if levels.is_empty() {
            return Err(RenderError::InvalidInput(
                "upload_texture requires at least base mip level 0".into(),
            ));
        }
        let base = &levels[0];
        let max_dim = self.adapter_info.max_texture_dimension_2d;
        if base.width == 0 || base.height == 0 || base.width > max_dim || base.height > max_dim {
            return Err(RenderError::InvalidInput(format!(
                "invalid texture dimensions {}x{} (max {})",
                base.width, base.height, max_dim
            )));
        }

        let dilate = desc.color_key.is_some() || desc.format.has_alpha_channel();
        let base_rgba = convert_surface_to_rgba8(
            base.data,
            base.width,
            base.height,
            base.pitch,
            desc.format,
            desc.color_key,
            desc.palette,
            dilate,
        )?;

        let mut uploaded_levels: Vec<(u32, u32, Vec<u8>)> = Vec::new();
        let max_mips = max_mip_levels(base.width, base.height);
        if levels.len() > 1 {
            uploaded_levels.push((base.width, base.height, base_rgba));
            for (i, mip) in levels.iter().enumerate().skip(1) {
                if (i as u32) >= max_mips {
                    break;
                }
                let (exp_w, exp_h) = mip_dimensions(base.width, base.height, i as u32);
                if mip.width != exp_w || mip.height != exp_h {
                    break;
                }
                let rgba = convert_surface_to_rgba8(
                    mip.data,
                    mip.width,
                    mip.height,
                    mip.pitch,
                    desc.format,
                    desc.color_key,
                    desc.palette,
                    dilate,
                )?;
                uploaded_levels.push((mip.width, mip.height, rgba));
            }
        } else if desc.generate_mipmaps
            && desc.color_key.is_none()
            && !desc.format.has_alpha_channel()
            && base.width >= 4
            && base.height >= 4
        {
            uploaded_levels = match desc.color_space {
                TextureColorSpace::Srgb => {
                    generate_rgba8_mip_srgb(&base_rgba, base.width, base.height)
                }
                TextureColorSpace::Linear => {
                    generate_rgba8_mipmaps(&base_rgba, base.width, base.height)
                }
            };
        } else {
            uploaded_levels.push((base.width, base.height, base_rgba));
        }

        let has_color_key = desc.color_key.is_some();
        self.upload_rgba8_levels_inner(existing, &uploaded_levels, has_color_key, desc.color_space)
    }

    /// Allocates or updates a linear (`Rgba8Unorm`) texture from pre-decoded tightly packed
    /// `RGBA8` mip levels.
    pub fn upload_rgba8_mips(
        &mut self,
        existing: TextureId,
        levels: &[Rgba8MipLevel<'_>],
        has_color_key: bool,
        generate_mipmaps: bool,
    ) -> Result<TextureId, RenderError> {
        self.upload_rgba8_mips_with_space(
            existing,
            levels,
            has_color_key,
            generate_mipmaps,
            TextureColorSpace::Linear,
        )
    }

    /// Allocates or updates a texture from pre-decoded tightly packed `RGBA8` mip levels in the
    /// requested [`TextureColorSpace`] (`Rgba8UnormSrgb` for `Srgb`, `Rgba8Unorm` for `Linear`),
    /// preserving `has_color_key` cutout alpha-test metadata and mipmap suppression rules.
    pub fn upload_rgba8_mips_with_space(
        &mut self,
        existing: TextureId,
        levels: &[Rgba8MipLevel<'_>],
        has_color_key: bool,
        generate_mipmaps: bool,
        color_space: TextureColorSpace,
    ) -> Result<TextureId, RenderError> {
        if levels.is_empty() {
            return Err(RenderError::InvalidInput(
                "upload_rgba8_mips requires at least base mip level 0".into(),
            ));
        }
        let base = &levels[0];
        let max_dim = self.adapter_info.max_texture_dimension_2d;
        if base.width == 0 || base.height == 0 || base.width > max_dim || base.height > max_dim {
            return Err(RenderError::InvalidInput(format!(
                "invalid RGBA8 texture dimensions {}x{} (max {})",
                base.width, base.height, max_dim
            )));
        }
        let expected_base = (base.width as usize)
            .checked_mul(base.height as usize)
            .and_then(|c| c.checked_mul(4))
            .ok_or_else(|| RenderError::InvalidInput("RGBA8 base size overflow".into()))?;
        if base.data.len() < expected_base {
            return Err(RenderError::InvalidInput(format!(
                "RGBA8 base mip buffer too small: {} < {}",
                base.data.len(),
                expected_base
            )));
        }

        let mut uploaded_levels: Vec<(u32, u32, Vec<u8>)> = Vec::new();
        let max_mips = max_mip_levels(base.width, base.height);
        if levels.len() > 1 {
            uploaded_levels.push((base.width, base.height, base.data[..expected_base].to_vec()));
            for (i, mip) in levels.iter().enumerate().skip(1) {
                if (i as u32) >= max_mips {
                    break;
                }
                let (exp_w, exp_h) = mip_dimensions(base.width, base.height, i as u32);
                if mip.width != exp_w || mip.height != exp_h {
                    break;
                }
                let req = (mip.width as usize)
                    .checked_mul(mip.height as usize)
                    .and_then(|c| c.checked_mul(4))
                    .ok_or_else(|| RenderError::InvalidInput("RGBA8 mip size overflow".into()))?;
                if mip.data.len() < req {
                    return Err(RenderError::InvalidInput(format!(
                        "RGBA8 mip {i} buffer too small: {} < {req}",
                        mip.data.len()
                    )));
                }
                uploaded_levels.push((mip.width, mip.height, mip.data[..req].to_vec()));
            }
        } else if generate_mipmaps && !has_color_key && base.width >= 4 && base.height >= 4 {
            uploaded_levels = match color_space {
                TextureColorSpace::Srgb => {
                    generate_rgba8_mip_srgb(&base.data[..expected_base], base.width, base.height)
                }
                TextureColorSpace::Linear => {
                    generate_rgba8_mipmaps(&base.data[..expected_base], base.width, base.height)
                }
            };
        } else {
            uploaded_levels.push((base.width, base.height, base.data[..expected_base].to_vec()));
        }

        self.upload_rgba8_levels_inner(existing, &uploaded_levels, has_color_key, color_space)
    }

    fn upload_rgba8_levels_inner(
        &mut self,
        existing: TextureId,
        uploaded_levels: &[(u32, u32, Vec<u8>)],
        has_color_key: bool,
        color_space: TextureColorSpace,
    ) -> Result<TextureId, RenderError> {
        let (base_width, base_height, _) = uploaded_levels[0];
        let mip_count = uploaded_levels.len() as u32;

        // Check if updating an existing texture currently referenced in pending commands.
        if let Some((slot_idx, generation)) = existing.parts()
            && let Some(slot) = self.textures.get(slot_idx)
            && slot.generation == generation
            && let Some(tex) = &slot.entry
            && tex.used_in_epoch == self.submit_epoch
        {
            self.flush();
        }

        // Reuse GPU texture when dimensions & mip count match, else recreate and bump view_gen.
        let mut reuse_existing_slot = None;
        if let Some((slot_idx, generation)) = existing.parts()
            && let Some(slot) = self.textures.get(slot_idx)
            && slot.generation == generation
            && slot.entry.is_some()
        {
            reuse_existing_slot = Some(slot_idx);
        }

        let (id, slot_idx) = if let Some(idx) = reuse_existing_slot {
            (existing, idx)
        } else {
            self.alloc_texture_slot()
        };

        let target_format = match color_space {
            TextureColorSpace::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
            TextureColorSpace::Linear => SCENE_LDR_FORMAT,
        };
        let needs_recreate = match &self.textures[slot_idx].entry {
            Some(cur) => {
                cur.width != base_width
                    || cur.height != base_height
                    || cur.mip_count != mip_count
                    || cur.format != target_format
            }
            None => true,
        };

        if needs_recreate {
            let gpu_tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("openkor-user-tex"),
                size: wgpu::Extent3d {
                    width: base_width,
                    height: base_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: mip_count,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: target_format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = gpu_tex.create_view(&wgpu::TextureViewDescriptor::default());
            let view_gen = self.next_view_gen;
            self.next_view_gen = self.next_view_gen.wrapping_add(1);
            // Evict any cached bind groups referencing old texture views for this handle.
            self.evict_tex_bind_groups_for(id);
            self.textures[slot_idx].entry = Some(GpuTexture {
                texture: gpu_tex,
                view,
                format: target_format,
                width: base_width,
                height: base_height,
                mip_count,
                has_color_key,
                view_gen,
                used_in_epoch: 0,
            });
        } else if let Some(cur) = self.textures[slot_idx].entry.as_mut() {
            cur.has_color_key = has_color_key;
        }

        let tex = self.textures[slot_idx]
            .entry
            .as_ref()
            .expect("texture entry just populated");
        for (level, (mw, mh, rgba)) in uploaded_levels.iter().enumerate() {
            self.queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &tex.texture,
                    mip_level: level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                rgba,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(mw * 4),
                    rows_per_image: Some(*mh),
                },
                wgpu::Extent3d {
                    width: *mw,
                    height: *mh,
                    depth_or_array_layers: 1,
                },
            );
        }

        Ok(id)
    }

    /// Destroys a user texture handle (flushing first if used in the active command epoch).
    pub fn destroy_texture(&mut self, id: TextureId) {
        let Some((slot_idx, generation)) = id.parts() else {
            return;
        };
        let used_now = self
            .textures
            .get(slot_idx)
            .filter(|s| s.generation == generation)
            .and_then(|s| s.entry.as_ref())
            .is_some_and(|t| t.used_in_epoch == self.submit_epoch);
        if used_now {
            self.flush();
        }
        if let Some(slot) = self.textures.get_mut(slot_idx)
            && slot.generation == generation
            && slot.entry.is_some()
        {
            slot.entry = None;
            slot.generation = slot.generation.wrapping_add(1).max(1);
            self.evict_tex_bind_groups_for(id);
        }
    }

    /// Returns `(width, height, mip_count, has_color_key)` for a live `TextureId`.
    pub fn texture_info(&self, id: TextureId) -> Option<(u32, u32, u32, bool)> {
        self.get_texture(id)
            .map(|t| (t.width, t.height, t.mip_count, t.has_color_key))
    }

    /// Returns the GPU `wgpu::TextureFormat` (`Rgba8UnormSrgb` or `Rgba8Unorm`) for a live `TextureId`.
    pub fn texture_format(&self, id: TextureId) -> Option<wgpu::TextureFormat> {
        self.get_texture(id).map(|t| t.format)
    }

    /// Uploads an immutable GPU-resident 36-byte [`Vertex3D`] + `u32` index slab buffer, validating
    /// non-empty slices, `max_buffer_size`, and index bounds once at upload time.
    pub fn upload_static_buffer(
        &mut self,
        vertices: &[Vertex3D],
        indices: &[u32],
    ) -> Result<StaticBufferId, RenderError> {
        if vertices.is_empty() || indices.is_empty() {
            return Err(RenderError::InvalidInput(
                "static buffer requires non-empty vertices and indices".into(),
            ));
        }
        let vertex_count = u32::try_from(vertices.len())
            .map_err(|_| RenderError::InvalidInput("static vertex count exceeds u32".into()))?;
        let index_count = u32::try_from(indices.len())
            .map_err(|_| RenderError::InvalidInput("static index count exceeds u32".into()))?;
        for &idx in indices {
            if idx >= vertex_count {
                return Err(RenderError::InvalidInput(format!(
                    "static index {idx} out of bounds for {vertex_count} vertices"
                )));
            }
        }
        let vb_words = vertices.len().checked_mul(VERTEX_3D_WORDS).ok_or_else(|| {
            RenderError::InvalidInput("static vertex buffer byte length overflow".into())
        })?;
        let vb_bytes = (vb_words as u64)
            .checked_mul(core::mem::size_of::<u32>() as u64)
            .ok_or_else(|| {
                RenderError::InvalidInput("static vertex buffer byte length overflow".into())
            })?;
        let ib_bytes = (indices.len() as u64)
            .checked_mul(core::mem::size_of::<u32>() as u64)
            .ok_or_else(|| {
                RenderError::InvalidInput("static index buffer byte length overflow".into())
            })?;
        let max_buf = self.device.limits().max_buffer_size;
        if vb_bytes > max_buf || ib_bytes > max_buf {
            return Err(RenderError::InvalidInput(format!(
                "static buffer size (vb={vb_bytes}, ib={ib_bytes}) exceeds max_buffer_size={max_buf}"
            )));
        }

        let mut packed_verts = Vec::with_capacity(vb_words);
        push_vertex_3d(vertices, &mut packed_verts);
        let vertex_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("openkor-static-vb"),
            size: vb_bytes.max(4),
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&vertex_buffer, 0, bytemuck::cast_slice(&packed_verts));

        let index_buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("openkor-static-ib"),
            size: ib_bytes.max(4),
            usage: wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.queue
            .write_buffer(&index_buffer, 0, bytemuck::cast_slice(indices));

        let gpu_buf = GpuStaticBuffer {
            vertex_buffer,
            index_buffer,
            vertex_count,
            index_count,
            used_in_epoch: 0,
        };
        if let Some((idx, slot)) = self
            .static_buffers
            .iter_mut()
            .enumerate()
            .find(|(_, s)| s.entry.is_none())
        {
            slot.entry = Some(gpu_buf);
            return Ok(StaticBufferId::from_parts(
                (idx + 1) as u32,
                slot.generation,
            ));
        }
        let slot_idx = self.static_buffers.len();
        self.static_buffers.push(StaticBufferSlot {
            generation: 1,
            entry: Some(gpu_buf),
        });
        Ok(StaticBufferId::from_parts((slot_idx + 1) as u32, 1))
    }

    /// Destroys a static slab buffer handle (flushing first if used in the active command epoch).
    pub fn destroy_static_buffer(&mut self, id: StaticBufferId) {
        let Some((slot_idx, generation)) = id.parts() else {
            return;
        };
        let used_now = self
            .static_buffers
            .get(slot_idx)
            .filter(|s| s.generation == generation)
            .and_then(|s| s.entry.as_ref())
            .is_some_and(|b| b.used_in_epoch == self.submit_epoch);
        if used_now {
            self.flush();
        }
        if let Some(slot) = self.static_buffers.get_mut(slot_idx)
            && slot.generation == generation
        {
            slot.entry = None;
            slot.generation = slot.generation.wrapping_add(1).max(1);
        }
    }

    /// Uploads the `dev_menu` `R8Unorm` glyph atlas texture.
    pub fn overlay_upload_atlas_r8(
        &mut self,
        width: u32,
        height: u32,
        data: &[u8],
    ) -> Result<(), RenderError> {
        let max_dim = self.adapter_info.max_texture_dimension_2d;
        if width == 0 || height == 0 || width > max_dim || height > max_dim {
            return Err(RenderError::InvalidInput(format!(
                "invalid R8 overlay atlas dimensions {width}x{height}"
            )));
        }
        let expected = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| RenderError::InvalidInput("R8 atlas size overflow".into()))?;
        if data.len() < expected {
            return Err(RenderError::InvalidInput(format!(
                "R8 atlas buffer too small: {} < {}",
                data.len(),
                expected
            )));
        }
        if self.overlay_atlas_used_epoch == self.submit_epoch {
            self.flush();
        }
        self.overlay_atlas = create_r8_atlas(
            &self.device,
            &self.queue,
            &self.pipeline.overlay_tex_bgl,
            &self.overlay_sampler,
            width,
            height,
            &data[..expected],
        );
        Ok(())
    }

    /// Captures a GPU-to-GPU native-resolution snapshot of `scene_ldr` into `GrabbedScene`.
    ///
    /// Auto-resolves `scene_hdr` → `scene_ldr` (preserving depth/MSAA) if `hdr_dirty` is set.
    pub fn snapshot_scene(&mut self) {
        let needs_recreate = match &self.targets.grabbed_scene {
            Some((_, _, gw, gh, _)) => {
                *gw != self.targets.scene_width || *gh != self.targets.scene_height
            }
            None => true,
        };
        if needs_recreate {
            self.flush();
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("openkor-grabbed-scene"),
                size: wgpu::Extent3d {
                    width: self.targets.scene_width,
                    height: self.targets.scene_height,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SCENE_LDR_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let vgen = self.next_view_gen;
            self.next_view_gen = self.next_view_gen.wrapping_add(1);
            let bg = create_tex_sampler_bg(
                &self.device,
                "openkor-grabbed-blit-bg",
                &self.pipeline.blit_tex_bgl,
                &view,
                &self.blit_linear_sampler,
            );
            self.tex_bind_groups.retain(|k, _| {
                !matches!(k.t0, TexBindTarget::GrabbedScene(_))
                    && !matches!(k.t1, TexBindTarget::GrabbedScene(_))
            });
            self.targets.grabbed_scene = Some((
                tex,
                view,
                self.targets.scene_width,
                self.targets.scene_height,
                vgen,
            ));
            self.targets.grabbed_blit_bg = Some(bg);
        }

        self.auto_resolve_hdr_if_dirty(false);
        self.targets.grabbed_valid = true;
        self.pending_ops.push(PendingOp::SnapshotScene);
    }

    /// Returns `true` when `id` is a live single-mip user texture of `width × height`.
    #[must_use]
    pub fn is_single_mip_texture(&self, id: TextureId, width: u32, height: u32) -> bool {
        self.get_texture(id)
            .is_some_and(|t| t.width == width && t.height == height && t.mip_count == 1)
    }

    /// Returns `true` when `id` is a live user texture uploaded with `has_color_key = true`.
    #[must_use]
    pub fn texture_has_color_key(&self, id: TextureId) -> bool {
        self.get_texture(id).is_some_and(|t| t.has_color_key)
    }

    /// Captures the live resolved `scene_hdr` backbuffer through retail `Dial_Update` wavy
    /// refraction into `target` (`txr\glass_env.txr`, `128×128`) entirely GPU-to-GPU,
    /// matching `target`'s `TextureFormat` (`Rgba8UnormSrgb` or `Rgba8Unorm`) without double-gamma.
    pub fn capture_glass_refraction(&mut self, target: TextureId) -> bool {
        // Retail `Dial_Update` (`weather.cpp:1871-1880`) crops ~2.5% X / ~8.3% Y margins.
        self.capture_glass_refraction_rect(target, [0.025, 0.083, 0.975, 0.917])
    }

    /// Captures a cropped `uv_rect` (`[u0, v0, u1, v1]`) of the resolved `scene_hdr` backbuffer
    /// through retail `Dial_Update` wavy refraction into `target` (`128×128`). Calling this
    /// post-scene (before `resolve_hdr_to_ldr`) avoids splitting the `SceneHDR` MSAA TBDR pass.
    pub fn capture_glass_refraction_rect(&mut self, target: TextureId, uv_rect: [f32; 4]) -> bool {
        let Some((tw, th, fmt)) = self
            .get_texture(target)
            .map(|t| (t.width, t.height, t.format))
        else {
            return false;
        };
        if tw == 0
            || th == 0
            || !matches!(
                fmt,
                wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb
            )
        {
            return false;
        }
        let needs_recreate = match &self.targets.glass_env_target {
            Some((_, _, ew, eh, efmt)) => *ew != tw || *eh != th || *efmt != fmt,
            None => true,
        };
        if needs_recreate {
            if self.targets.glass_env_target.is_some() {
                self.flush();
            }
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("openkor-glass-env-refract"),
                size: wgpu::Extent3d {
                    width: tw,
                    height: th,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: fmt,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.targets.glass_env_target = Some((tex, view, tw, th, fmt));
        }
        self.maybe_flush_for_staging(self.small_uniform_stride_words * 4);
        let refract_mode = if fmt.has_srgb_suffix() {
            GlassRefractMode::ToSrgbHardwareEncoded
        } else {
            GlassRefractMode::ToUnormSrgbEncoded
        };
        let packed =
            pack_blit_uniforms_mode(uv_rect, true, BlitColorMode::LdrIdentity, refract_mode);
        let uniform_offset = push_aligned_uniform(
            &mut self.staging.blit_uniforms,
            self.small_uniform_stride_words,
            &packed,
        );
        self.mark_texture_used_in_epoch(target);
        self.pending_ops.push(PendingOp::CaptureGlassRefraction {
            target,
            uniform_offset,
        });
        true
    }

    /// Reads back `Scene` (`scene_ldr`) or `GrabbedScene` at full native resolution (or crops
    /// `src_rect` and packs into `dst` of `dst_w x dst_h` with `dst_pitch`).
    #[allow(clippy::too_many_arguments)]
    pub fn readback(
        &mut self,
        source: ReadbackSource,
        src_rect: Option<ScissorRect>,
        dst: &mut [u8],
        dst_w: u32,
        dst_h: u32,
        dst_pitch: usize,
        format: ReadbackFormat,
    ) -> Result<(), RenderError> {
        validate_readback_dst(dst, dst_w, dst_h, dst_pitch, format)?;
        if matches!(source, ReadbackSource::Scene) {
            self.auto_resolve_hdr_if_dirty(false);
        }
        self.flush();
        let (src_w, src_h, raw, padded_row) = match source {
            ReadbackSource::Scene => {
                let (w, h) = (self.targets.scene_width, self.targets.scene_height);
                let (buf, row) = self.copy_scene_texture_to_cpu(false, w, h)?;
                (w, h, buf, row)
            }
            ReadbackSource::GrabbedScene => {
                if !self.targets.grabbed_valid {
                    return Err(RenderError::ResourceUnavailable(
                        "GrabbedScene has not been captured".into(),
                    ));
                }
                let (_, _, w, h, _) = self.targets.grabbed_scene.as_ref().ok_or_else(|| {
                    RenderError::ResourceUnavailable("GrabbedScene texture missing".into())
                })?;
                let (w, h) = (*w, *h);
                let (buf, row) = self.copy_scene_texture_to_cpu(true, w, h)?;
                (w, h, buf, row)
            }
        };

        pack_rgba8_readback(
            &raw, src_w, src_h, padded_row, src_rect, dst, dst_w, dst_h, dst_pitch, format,
        )
    }

    /// Hardware-downsamples `src_rect` of `Scene` or `GrabbedScene` via a linear blit pass into a
    /// `dst_w x dst_h` readback target, then copies and packs into `dst`.
    #[allow(clippy::too_many_arguments)]
    pub fn readback_downsampled(
        &mut self,
        source: ReadbackSource,
        src_rect: Option<ScissorRect>,
        dst: &mut [u8],
        dst_w: u32,
        dst_h: u32,
        dst_pitch: usize,
        format: ReadbackFormat,
    ) -> Result<(), RenderError> {
        validate_readback_dst(dst, dst_w, dst_h, dst_pitch, format)?;
        if matches!(source, ReadbackSource::Scene) {
            self.auto_resolve_hdr_if_dirty(false);
        }
        self.flush();

        let (src_w, src_h) = match source {
            ReadbackSource::Scene => (self.targets.scene_width, self.targets.scene_height),
            ReadbackSource::GrabbedScene => {
                if !self.targets.grabbed_valid {
                    return Err(RenderError::ResourceUnavailable(
                        "GrabbedScene has not been captured".into(),
                    ));
                }
                let (_, _, w, h, _) = self.targets.grabbed_scene.as_ref().ok_or_else(|| {
                    RenderError::ResourceUnavailable("GrabbedScene texture missing".into())
                })?;
                (*w, *h)
            }
        };

        let crop = match src_rect {
            Some(r) => clamp_scissor_rect(r, src_w, src_h).ok_or_else(|| {
                RenderError::InvalidInput("downsampled readback src_rect is empty".into())
            })?,
            None => ScissorRect {
                x: 0,
                y: 0,
                width: src_w,
                height: src_h,
            },
        };

        if src_w <= dst_w && src_h <= dst_h && crop.width == src_w && crop.height == src_h {
            return self.readback(source, Some(crop), dst, dst_w, dst_h, dst_pitch, format);
        }

        let max_dim = self.adapter_info.max_texture_dimension_2d;
        if dst_w > max_dim || dst_h > max_dim {
            return Err(RenderError::InvalidInput(
                "downsampled readback target exceeds max_texture_dimension_2d".into(),
            ));
        }

        let needs_recreate = match &self.readback_target {
            Some((_, _, rw, rh)) => *rw != dst_w || *rh != dst_h,
            None => true,
        };
        if needs_recreate {
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("openkor-readback-downsample"),
                size: wgpu::Extent3d {
                    width: dst_w,
                    height: dst_h,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: SCENE_LDR_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
                texture_binding_view_dimension: None,
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            self.readback_target = Some((tex, view, dst_w, dst_h));
        }

        let uv_rect = [
            crop.x as f32 / src_w as f32,
            crop.y as f32 / src_h as f32,
            (crop.x + crop.width) as f32 / src_w as f32,
            (crop.y + crop.height) as f32 / src_h as f32,
        ];
        let uniform_words = pack_blit_uniforms(uv_rect, false, false);
        let u_bytes = bytemuck::cast_slice(&uniform_words);
        let padded_bytes = align_up_u64(u_bytes.len() as u64, 256) as usize;
        let padded_row = align_up_u64(
            u64::from(dst_w) * 4,
            u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
        );
        let copy_size = padded_row * u64::from(dst_h);

        self.ensure_blit_ub(padded_bytes);
        self.ensure_readback_staging(copy_size);

        let (ub, _, ub_bg) = self.buffers.blit_ub.as_ref().expect("blit_ub allocated");
        self.queue.write_buffer(ub, 0, u_bytes);

        let src_bg = match source {
            ReadbackSource::Scene => &self.targets.scene_ldr_blit_bg,
            ReadbackSource::GrabbedScene => {
                self.targets.grabbed_blit_bg.as_ref().ok_or_else(|| {
                    RenderError::ResourceUnavailable("GrabbedScene bind group missing".into())
                })?
            }
        };

        let (rb_tex, rb_view, _, _) = self.readback_target.as_ref().expect("readback_target");
        let (staging_buf, _) = self
            .buffers
            .readback_staging
            .as_ref()
            .expect("readback staging");

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("openkor-readback-downsample-enc"),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("openkor-readback-downsample-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: rb_view,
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
            pass.set_pipeline(&self.pipeline.blit_readback_pipeline);
            pass.set_bind_group(0, ub_bg, &[0]);
            pass.set_bind_group(1, src_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: rb_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row as u32),
                    rows_per_image: Some(dst_h),
                },
            },
            wgpu::Extent3d {
                width: dst_w,
                height: dst_h,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(core::iter::once(encoder.finish()));

        let raw = self.map_readback_staging(copy_size)?;
        pack_rgba8_readback(
            &raw,
            dst_w,
            dst_h,
            padded_row as usize,
            None,
            dst,
            dst_w,
            dst_h,
            dst_pitch,
            format,
        )
    }

    fn copy_scene_texture_to_cpu(
        &mut self,
        from_grabbed: bool,
        width: u32,
        height: u32,
    ) -> Result<(Vec<u8>, usize), RenderError> {
        let padded_row = align_up_u64(
            u64::from(width) * 4,
            u64::from(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT),
        );
        let copy_size = padded_row * u64::from(height);
        self.ensure_readback_staging(copy_size);
        let (staging_buf, _) = self
            .buffers
            .readback_staging
            .as_ref()
            .expect("readback staging");

        let src_tex = if from_grabbed {
            &self
                .targets
                .grabbed_scene
                .as_ref()
                .ok_or_else(|| RenderError::ResourceUnavailable("GrabbedScene missing".into()))?
                .0
        } else {
            &self.targets.scene_ldr
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("openkor-readback-copy-enc"),
            });
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: src_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: staging_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(padded_row as u32),
                    rows_per_image: Some(height),
                },
            },
            wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
        );
        self.queue.submit(core::iter::once(encoder.finish()));

        let raw = self.map_readback_staging(copy_size)?;
        Ok((raw, padded_row as usize))
    }

    fn map_readback_staging(&self, copy_size: u64) -> Result<Vec<u8>, RenderError> {
        let (buf, _) = self
            .buffers
            .readback_staging
            .as_ref()
            .ok_or_else(|| RenderError::ReadbackFailed("missing staging buffer".into()))?;
        let slice = buf.slice(0..copy_size);
        let status: Arc<Mutex<Option<Result<(), wgpu::BufferAsyncError>>>> =
            Arc::new(Mutex::new(None));
        let status_cb = Arc::clone(&status);
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let mut guard = status_cb
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *guard = Some(res);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| RenderError::ReadbackFailed(e.to_string()))?;
        let map_res = status
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
            .ok_or_else(|| RenderError::ReadbackFailed("map_async callback did not fire".into()))?;
        map_res.map_err(|e| RenderError::ReadbackFailed(e.to_string()))?;

        let result = slice
            .get_mapped_range()
            .map(|view| view.to_vec())
            .map_err(|e| RenderError::ReadbackFailed(e.to_string()));
        buf.unmap();
        result
    }

    pub(super) fn alloc_texture_slot(&mut self) -> (TextureId, usize) {
        for (i, slot) in self.textures.iter().enumerate() {
            if slot.entry.is_none() {
                let id = TextureId::from_parts((i + 1) as u32, slot.generation);
                return (id, i);
            }
        }
        let idx = self.textures.len();
        self.textures.push(TextureSlot {
            generation: 1,
            entry: None,
        });
        (TextureId::from_parts((idx + 1) as u32, 1), idx)
    }

    pub(super) fn get_texture(&self, id: TextureId) -> Option<&GpuTexture> {
        let (slot_idx, generation) = id.parts()?;
        let slot = self.textures.get(slot_idx)?;
        if slot.generation != generation {
            return None;
        }
        slot.entry.as_ref()
    }

    pub(super) fn resolve_stage_texture(&self, id: TextureId) -> (TexBindTarget, bool, bool, bool) {
        if let Some(tex) = self.get_texture(id) {
            return (
                TexBindTarget::User(id, tex.view_gen),
                true,
                tex.mip_count > 1,
                tex.has_color_key,
            );
        }
        (TexBindTarget::White, false, false, false)
    }

    pub(super) fn mark_texture_used_in_epoch(&mut self, id: TextureId) {
        let epoch = self.submit_epoch;
        if let Some((slot_idx, generation)) = id.parts()
            && let Some(slot) = self.textures.get_mut(slot_idx)
            && slot.generation == generation
            && let Some(tex) = slot.entry.as_mut()
        {
            tex.used_in_epoch = epoch;
        }
    }

    fn evict_tex_bind_groups_for(&mut self, id: TextureId) {
        self.tex_bind_groups.retain(|k, _| {
            !matches!(k.t0, TexBindTarget::User(tid, _) if tid == id)
                && !matches!(k.t1, TexBindTarget::User(tid, _) if tid == id)
                && !matches!(k.t_pbr_normal, TexBindTarget::User(tid, _) if tid == id)
                && !matches!(k.t_pbr_rm, TexBindTarget::User(tid, _) if tid == id)
                && !matches!(k.t_pbr_emissive, TexBindTarget::User(tid, _) if tid == id)
        });
    }

    fn ensure_sampler(&mut self, key: SamplerKey) {
        if self.samplers.contains_key(&key) {
            return;
        }
        let sampler = self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("openkor-sampler"),
            address_mode_u: map_address(key.addr_u),
            address_mode_v: map_address(key.addr_v),
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: if key.mag_linear {
                wgpu::FilterMode::Linear
            } else {
                wgpu::FilterMode::Nearest
            },
            min_filter: if key.min_linear {
                wgpu::FilterMode::Linear
            } else {
                wgpu::FilterMode::Nearest
            },
            mipmap_filter: if key.mip_linear {
                wgpu::MipmapFilterMode::Linear
            } else {
                wgpu::MipmapFilterMode::Nearest
            },
            lod_max_clamp: if key.mip_linear { 32.0 } else { 0.0 },
            anisotropy_clamp: key.anisotropy,
            ..Default::default()
        });
        self.samplers.insert(key, sampler);
    }

    pub(super) fn ensure_tex_bind_group(&mut self, key: TexBindGroupKey) {
        if self.tex_bind_groups.contains_key(&key) {
            return;
        }
        if self.tex_bind_groups.len() >= MAX_TEX_BIND_GROUPS {
            // Flush queued draws before evicting bind groups they reference.
            self.flush();
            self.tex_bind_groups.clear();
        }
        self.ensure_sampler(key.s0);
        self.ensure_sampler(key.s1);

        let v0 = self.view_for_target(key.t0);
        let v1 = self.view_for_target(key.t1);
        let v_pbr_n = self.view_for_target(key.t_pbr_normal);
        let v_pbr_rm = self.view_for_target(key.t_pbr_rm);
        let v_pbr_em = self.view_for_target(key.t_pbr_emissive);
        let s0 = self.samplers.get(&key.s0).expect("s0 cached");
        let s1 = self.samplers.get(&key.s1).expect("s1 cached");
        let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("openkor-scene-tex-bg"),
            layout: &self.pipeline.scene_tex_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(v0),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(s0),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(v1),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(s1),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(v_pbr_n),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(v_pbr_rm),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(v_pbr_em),
                },
            ],
        });
        self.tex_bind_groups.insert(key, bg);
    }

    fn view_for_target(&self, target: TexBindTarget) -> &wgpu::TextureView {
        match target {
            TexBindTarget::White => &self.white_view,
            TexBindTarget::FlatNormal => &self.flat_normal_view,
            TexBindTarget::Black => &self.black_view,
            TexBindTarget::GrabbedScene(_) => self
                .targets
                .grabbed_scene
                .as_ref()
                .map_or(&self.white_view, |(_, v, _, _, _)| v),
            TexBindTarget::User(id, _) => {
                self.get_texture(id).map_or(&self.white_view, |t| &t.view)
            }
        }
    }

    pub(super) fn ensure_scene_pipeline(&mut self, key: ScenePipelineKey) {
        self.pipeline
            .ensure_scene_pipeline(&self.device, key, self.targets.msaa_samples);
    }

    pub(super) fn ensure_env_probe_pipeline(&mut self, key: ScenePipelineKey) {
        self.pipeline.ensure_env_probe_pipeline(&self.device, key);
    }

    pub(super) fn ensure_prepass_pipeline(&mut self, key: PrepassPipelineKey) {
        self.pipeline
            .ensure_prepass_pipeline(&self.device, key, self.targets.msaa_samples);
    }

    pub(super) fn ensure_scene_vb(&mut self, needed: usize) {
        ensure_raw_buffer(
            &self.device,
            &mut self.buffers.scene_vb,
            needed,
            64 * 1024,
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            "openkor-scene-vb",
        );
    }

    pub(super) fn ensure_scene_ib(&mut self, needed: usize) {
        ensure_raw_buffer(
            &self.device,
            &mut self.buffers.scene_ib,
            needed,
            64 * 1024,
            wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST,
            "openkor-scene-ib",
        );
    }

    pub(super) fn ensure_ui_2d_vb(&mut self, needed: usize) {
        ensure_raw_buffer(
            &self.device,
            &mut self.buffers.ui_2d_vb,
            needed,
            32 * 1024,
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            "openkor-ui-2d-vb",
        );
    }

    pub(super) fn ensure_ui_2d_ub(&mut self, needed: usize) {
        ensure_uniform_buffer(
            &self.device,
            &mut self.buffers.ui_2d_ub,
            &self.pipeline.ui_2d_uniform_bgl,
            needed,
            16 * 1024,
            UI_2D_UNIFORMS_SIZE,
            "openkor-ui-2d-ub",
        );
    }

    /// Lazily allocates the full exact `6_291_456`-byte (`8 × 768 KiB`) `cluster_data_sb` SSBO on
    /// first clustered light-culling dispatch, invalidating `frame_bg` and `compute_bg`.
    pub(super) fn ensure_cluster_data_full(&mut self) -> bool {
        if self.buffers.cluster_data_capacity >= CLUSTER_DATA_BUFFER_BYTES {
            return false;
        }
        self.buffers.cluster_data_sb = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("openkor-cluster-data-sb"),
            size: CLUSTER_DATA_BUFFER_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.buffers.cluster_data_capacity = CLUSTER_DATA_BUFFER_BYTES;
        self.buffers.frame_bg = None;
        self.buffers.env_probe_frame_bg = None;
        self.buffers.compute_bg = None;
        true
    }

    /// Grows `cull_ub`, `lights_sb`, and `cluster_data_sb` (to exact `6_291_456` bytes) and
    /// recreates `compute_bg` whenever any member buffer grows or is not yet bound.
    pub(super) fn ensure_compute_buffers_and_bg(&mut self, cull_bytes: usize, lights_bytes: usize) {
        let cluster_grew = self.ensure_cluster_data_full();
        let cull_grew = ensure_raw_buffer_grown(
            &self.device,
            &mut self.buffers.cull_ub,
            cull_bytes.max(CULL_UNIFORMS_SIZE as usize),
            4096,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            "openkor-cull-ub",
        );
        let lights_grew = ensure_raw_buffer_grown(
            &self.device,
            &mut self.buffers.lights_sb,
            lights_bytes.max(GPU_LIGHT_SIZE as usize),
            16 * 1024,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            "openkor-lights-sb",
        );
        if lights_grew {
            self.buffers.frame_bg = None;
            self.buffers.env_probe_frame_bg = None;
        }
        if cluster_grew || cull_grew || lights_grew || self.buffers.compute_bg.is_none() {
            let (cull_buf, _) = self.buffers.cull_ub.as_ref().expect("cull_ub allocated");
            let (lights_buf, _) = self
                .buffers
                .lights_sb
                .as_ref()
                .expect("lights_sb allocated");
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("openkor-light-cull-bg"),
                layout: &self.pipeline.light_cull_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: cull_buf,
                            offset: 0,
                            size: NonZeroU64::new(CULL_UNIFORMS_SIZE),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: lights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.buffers.cluster_data_sb.as_entire_binding(),
                    },
                ],
            });
            self.buffers.compute_bg = Some(bg);
        }
    }

    /// Grows `frame_ub` and/or `lights_sb` independently and recreates `@group(0)` `frame_bg`
    /// whenever either member buffer grows or is not yet bound.
    pub(super) fn ensure_frame_buffers_and_bg(&mut self, frame_bytes: usize, lights_bytes: usize) {
        let frame_grew = ensure_raw_buffer_grown(
            &self.device,
            &mut self.buffers.frame_ub,
            frame_bytes.max(FRAME_UNIFORMS_SIZE as usize),
            16 * 1024,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            "openkor-frame-ub",
        );
        let lights_grew = ensure_raw_buffer_grown(
            &self.device,
            &mut self.buffers.lights_sb,
            lights_bytes.max(GPU_LIGHT_SIZE as usize),
            16 * 1024,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            "openkor-lights-sb",
        );
        if lights_grew {
            self.buffers.compute_bg = None;
        }
        if frame_grew || lights_grew || self.buffers.frame_bg.is_none() {
            let (frame_buf, _) = self.buffers.frame_ub.as_ref().expect("frame_ub allocated");
            let (lights_buf, _) = self
                .buffers
                .lights_sb
                .as_ref()
                .expect("lights_sb allocated");
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("openkor-scene-frame-bg"),
                layout: &self.pipeline.scene_frame_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: frame_buf,
                            offset: 0,
                            size: NonZeroU64::new(FRAME_UNIFORMS_SIZE),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: lights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.buffers.cluster_data_sb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.shadow_ub,
                            offset: 0,
                            size: NonZeroU64::new(SHADOW_UNIFORMS_SIZE),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(
                            self.shadow_targets.sampling_view(),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&self.shadow_cmp_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(
                            self.spot_shadow_targets.sampling_view(),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.spot_shadow_ub,
                            offset: 0,
                            size: NonZeroU64::new(SPOT_SHADOW_UNIFORMS_SIZE),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(
                            self.env_probe_targets.sampling_view(),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::Sampler(&self.env_linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(
                            self.targets
                                .ao
                                .as_ref()
                                .map_or(&self.dummy_ao_view, |a| &a.ao_final_view),
                        ),
                    },
                ],
            });
            self.buffers.frame_bg = Some(bg);
        }
        if frame_grew || lights_grew || self.buffers.env_probe_frame_bg.is_none() {
            let (frame_buf, _) = self.buffers.frame_ub.as_ref().expect("frame_ub allocated");
            let (lights_buf, _) = self
                .buffers
                .lights_sb
                .as_ref()
                .expect("lights_sb allocated");
            // Companion bind group used exclusively during `EnvProbe` face passes: binds the
            // `1×1×6` dummy cubemap at `@binding(8)` so writing mip 0 of the active cubemap
            // never triggers a WebGPU/Vulkan read-write texture hazard.
            let probe_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("openkor-env-probe-frame-bg"),
                layout: &self.pipeline.scene_frame_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: frame_buf,
                            offset: 0,
                            size: NonZeroU64::new(FRAME_UNIFORMS_SIZE),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: lights_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.buffers.cluster_data_sb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.shadow_ub,
                            offset: 0,
                            size: NonZeroU64::new(SHADOW_UNIFORMS_SIZE),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(
                            self.shadow_targets.sampling_view(),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&self.shadow_cmp_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(
                            self.spot_shadow_targets.sampling_view(),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &self.spot_shadow_ub,
                            offset: 0,
                            size: NonZeroU64::new(SPOT_SHADOW_UNIFORMS_SIZE),
                        }),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(
                            self.env_probe_targets.dummy_view(),
                        ),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: wgpu::BindingResource::Sampler(&self.env_linear_sampler),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: wgpu::BindingResource::TextureView(&self.dummy_ao_view),
                    },
                ],
            });
            self.buffers.env_probe_frame_bg = Some(probe_bg);
        }
        if frame_grew || self.buffers.prepass_frame_bg.is_none() {
            let (frame_buf, _) = self.buffers.frame_ub.as_ref().expect("frame_ub allocated");
            let prepass_bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("openkor-prepass-frame-bg"),
                layout: &self.pipeline.prepass_frame_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: frame_buf,
                        offset: 0,
                        size: NonZeroU64::new(FRAME_UNIFORMS_SIZE),
                    }),
                }],
            });
            self.buffers.prepass_frame_bg = Some(prepass_bg);
        }
    }

    /// Grows `objects_sb` and/or `mat_ub` independently and recreates `@group(2)` `obj_mat_bg`
    /// (and `@group(1)` `shadow_obj_bg` whenever `objects_sb` grows) when needed.
    pub(super) fn ensure_obj_mat_buffers_and_bg(&mut self, objects_bytes: usize, mat_bytes: usize) {
        let obj_grew = ensure_raw_buffer_grown(
            &self.device,
            &mut self.buffers.objects_sb,
            objects_bytes.max(OBJECT_INSTANCE_SIZE as usize),
            64 * 1024,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            "openkor-objects-sb",
        );
        if obj_grew {
            self.buffers.shadow_obj_bg = None;
        }
        let mat_grew = ensure_raw_buffer_grown(
            &self.device,
            &mut self.buffers.mat_ub,
            mat_bytes.max(MATERIAL_UNIFORMS_SIZE as usize),
            64 * 1024,
            wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            "openkor-mat-ub",
        );
        if obj_grew || mat_grew || self.buffers.obj_mat_bg.is_none() {
            let (obj_buf, _) = self
                .buffers
                .objects_sb
                .as_ref()
                .expect("objects_sb allocated");
            let (mat_buf, _) = self.buffers.mat_ub.as_ref().expect("mat_ub allocated");
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("openkor-scene-obj-mat-bg"),
                layout: &self.pipeline.scene_obj_mat_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: obj_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: mat_buf,
                            offset: 0,
                            size: NonZeroU64::new(MATERIAL_UNIFORMS_SIZE),
                        }),
                    },
                ],
            });
            self.buffers.obj_mat_bg = Some(bg);
        }
    }

    /// Ensures `objects_sb` and `@group(1)` `shadow_obj_bg` exist for shadow depth passes
    /// (invalidating `obj_mat_bg` as well whenever `objects_sb` reallocates).
    pub(super) fn ensure_shadow_obj_bg(&mut self, objects_bytes: usize) {
        let obj_grew = ensure_raw_buffer_grown(
            &self.device,
            &mut self.buffers.objects_sb,
            objects_bytes.max(OBJECT_INSTANCE_SIZE as usize),
            64 * 1024,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            "openkor-objects-sb",
        );
        if obj_grew {
            self.buffers.obj_mat_bg = None;
            self.buffers.shadow_obj_bg = None;
        }
        if self.buffers.shadow_obj_bg.is_none() {
            let (obj_buf, _) = self
                .buffers
                .objects_sb
                .as_ref()
                .expect("objects_sb allocated");
            let bg = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("openkor-shadow-obj-bg"),
                layout: &self.pipeline.shadow_obj_bgl,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: obj_buf.as_entire_binding(),
                }],
            });
            self.buffers.shadow_obj_bg = Some(bg);
        }
    }

    pub(super) fn ensure_shadow_pass_ub(&mut self, needed: usize) {
        ensure_uniform_buffer(
            &self.device,
            &mut self.buffers.shadow_pass_ub,
            &self.pipeline.shadow_pass_bgl,
            needed,
            4096,
            SHADOW_PASS_UNIFORMS_SIZE,
            "openkor-shadow-pass-ub",
        );
    }

    pub(super) fn ensure_clear_ub(&mut self, needed: usize) {
        ensure_uniform_buffer(
            &self.device,
            &mut self.buffers.clear_ub,
            &self.pipeline.clear_uniform_bgl,
            needed,
            4096,
            CLEAR_UNIFORMS_SIZE,
            "openkor-clear-ub",
        );
    }

    pub(super) fn ensure_blit_ub(&mut self, needed: usize) {
        ensure_uniform_buffer(
            &self.device,
            &mut self.buffers.blit_ub,
            &self.pipeline.blit_uniform_bgl,
            needed,
            4096,
            BLIT_UNIFORMS_SIZE,
            "openkor-blit-ub",
        );
    }

    pub(super) fn ensure_overlay_ub(&mut self, needed: usize) {
        ensure_uniform_buffer(
            &self.device,
            &mut self.buffers.overlay_ub,
            &self.pipeline.overlay_uniform_bgl,
            needed,
            4096,
            OVERLAY_UNIFORMS_SIZE,
            "openkor-overlay-ub",
        );
    }

    pub(super) fn ensure_overlay_vb(&mut self, needed: usize) {
        ensure_raw_buffer(
            &self.device,
            &mut self.buffers.overlay_vb,
            needed,
            16 * 1024,
            wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            "openkor-overlay-vb",
        );
    }

    fn ensure_readback_staging(&mut self, needed: u64) {
        if self
            .buffers
            .readback_staging
            .as_ref()
            .is_some_and(|(_, cap)| *cap >= needed)
        {
            return;
        }
        let cap = needed.max(4096).next_power_of_two();
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("openkor-readback-staging"),
            size: cap,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        self.buffers.readback_staging = Some((buf, cap));
    }
}

pub(super) fn push_aligned_uniform(
    arena: &mut Vec<u32>,
    stride_words: usize,
    words: &[u32],
) -> u32 {
    let offset_bytes = (arena.len() * 4) as u32;
    let start = arena.len();
    arena.resize(start + stride_words, 0);
    arena[start..start + words.len()].copy_from_slice(words);
    offset_bytes
}

pub(super) fn create_tex_sampler_bg(
    device: &wgpu::Device,
    label: &str,
    layout: &wgpu::BindGroupLayout,
    view: &wgpu::TextureView,
    sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

fn map_address(raw: u8) -> wgpu::AddressMode {
    match raw {
        2 => wgpu::AddressMode::MirrorRepeat,
        3 => wgpu::AddressMode::ClampToEdge,
        _ => wgpu::AddressMode::Repeat,
    }
}

fn ensure_raw_buffer(
    device: &wgpu::Device,
    slot: &mut Option<(wgpu::Buffer, usize)>,
    needed: usize,
    min_cap: usize,
    usage: wgpu::BufferUsages,
    label: &str,
) {
    let _ = ensure_raw_buffer_grown(device, slot, needed, min_cap, usage, label);
}

fn ensure_raw_buffer_grown(
    device: &wgpu::Device,
    slot: &mut Option<(wgpu::Buffer, usize)>,
    needed: usize,
    min_cap: usize,
    usage: wgpu::BufferUsages,
    label: &str,
) -> bool {
    if slot.as_ref().is_some_and(|(_, cap)| *cap >= needed) {
        return false;
    }
    let cap = needed.max(min_cap).next_power_of_two();
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: cap as u64,
        usage,
        mapped_at_creation: false,
    });
    *slot = Some((buf, cap));
    true
}

fn ensure_uniform_buffer(
    device: &wgpu::Device,
    slot: &mut Option<(wgpu::Buffer, usize, wgpu::BindGroup)>,
    layout: &wgpu::BindGroupLayout,
    needed: usize,
    min_cap: usize,
    binding_size: u64,
    label: &str,
) {
    if slot.as_ref().is_some_and(|(_, cap, _)| *cap >= needed) {
        return;
    }
    let cap = needed.max(min_cap).next_power_of_two();
    let buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: cap as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &buf,
                offset: 0,
                size: NonZeroU64::new(binding_size),
            }),
        }],
    });
    *slot = Some((buf, cap, bg));
}
