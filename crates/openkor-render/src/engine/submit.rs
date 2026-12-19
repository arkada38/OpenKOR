use crate::math::{
    SamplerKey, ScenePipelineKey, clamp_pixel_viewport, clamp_scissor_rect, letterbox_rect,
    sanitize_clear_depth, triangulate_fan_indexed, triangulate_fan_non_indexed,
};
use crate::pixels::convert_surface_to_rgba8;
use crate::shaders::{
    DRAW_UNIFORMS_WORDS, GPU_VERTEX_FLOATS, OVERLAY_VERTEX_WORDS, PackedDrawUniforms,
    pack_blit_uniforms, pack_clear_uniforms, pack_overlay_uniforms, push_gpu_vertices,
    push_overlay_vertices,
};
use crate::types::{
    ClearFlags, Draw2DBatchDesc, Draw3DState, FilterMode, GpuVertex, OverlayVertex, PassStoreStats,
    PixelFormat, PrimitiveType, Quad2DSource, RenderError, ScissorRect, StaticBufferId, TexAddress,
    TextureId,
};

use super::init::{acquire_surface_frame, align_up_u64, create_blit_pipeline};
use super::resources::{create_tex_sampler_bg, push_aligned_uniform};
use super::{
    DrawGeometrySource, GpuStaticBuffer, MAX_STAGING_BYTES_PER_FLUSH, PendingOp, REVERSED_Z_FAR,
    RenderEngine, SCENE_LDR_FORMAT, TexBindGroupKey, TexBindTarget,
};

impl RenderEngine {
    /// Clears either the entire scene target (`rect == None`) or a scissored sub-rectangle
    /// (`rect == Some(...)`, clipped to `[0, scene_w] x [0, scene_h]`).
    pub fn clear(
        &mut self,
        flags: ClearFlags,
        color: [f32; 4],
        depth: f32,
        rect: Option<ScissorRect>,
    ) {
        if flags.is_empty() {
            return;
        }
        // Invert logical D3D7 `[0, 1]` depth once on the CPU to hardware Reversed-Z (`1.0` near,
        // `0.0` far); `CLEAR_WGSL` writes `u.depth_pad.x` verbatim.
        let z = 1.0 - sanitize_clear_depth(depth);

        let clamped = match rect {
            None => ScissorRect {
                x: 0,
                y: 0,
                width: self.scene_width,
                height: self.scene_height,
            },
            Some(r) => match clamp_scissor_rect(r, self.scene_width, self.scene_height) {
                Some(c) => c,
                None => return,
            },
        };

        let is_full = clamped.x == 0
            && clamped.y == 0
            && clamped.width == self.scene_width
            && clamped.height == self.scene_height;

        // Route full-frame depth-only clears through the in-pass `clear_depth_pipeline` quad so
        // mid-frame clears (sky -> world, world -> 3D cab) stay inside one render pass instead of
        // splitting TBDR passes with `LoadOp::Load` (color) + `LoadOp::Clear` (depth).
        if is_full && flags.color {
            self.pending_ops.push(PendingOp::ClearFull {
                flags,
                color,
                depth: z,
            });
        } else {
            self.maybe_flush_for_staging(self.small_uniform_stride_words * 4);
            let uniform_offset = self.push_clear_uniform(color, z);
            self.pending_ops.push(PendingOp::ClearSubRect {
                flags,
                scissor: clamped,
                depth: z,
                uniform_offset,
            });
        }
        if flags.color {
            self.hdr_dirty = true;
        }
    }

    /// Resolves pending `scene_hdr` (`Rgba16Float`) rendering into `scene_ldr` (`Rgba8Unorm`,
    /// `1x`) via clamped `[0, 1]` identity and allows TBDR `StoreOp::Discard` on transient HDR
    /// MSAA and depth attachments.
    ///
    /// Idempotent: returns immediately when no HDR writes have occurred since the last resolve or
    /// LDR clear.
    pub fn resolve_hdr_to_ldr(&mut self) {
        if !self.hdr_dirty {
            return;
        }
        self.pending_ops
            .push(PendingOp::ResolveHdrToLdr { discard_hdr: true });
        self.hdr_dirty = false;
    }

    /// Internal helper to auto-resolve `scene_hdr` → `scene_ldr` before LDR consumers.
    pub(super) fn auto_resolve_hdr_if_dirty(&mut self, discard_hdr: bool) {
        if self.hdr_dirty {
            self.pending_ops
                .push(PendingOp::ResolveHdrToLdr { discard_hdr });
            self.hdr_dirty = false;
        }
    }

    /// Clears single-sample `scene_ldr` (`Rgba8Unorm`) directly to `color` without touching
    /// `scene_hdr` or `scene_depth`, routing subsequent 2D draws onto `scene_ldr`.
    pub fn clear_ldr(&mut self, color: [f32; 4]) {
        self.pending_ops.push(PendingOp::ClearLdr { color });
        self.hdr_dirty = false;
    }

    /// Shared pipeline, texture bind group, epoch-marking, and uniform packing for [`Self::draw_3d`]
    /// and [`Self::draw_3d_static`]. Note that `ensure_tex_bind_group` may call `self.flush()`, so
    /// callers must stamp any additional resource epoch usage strictly after this returns.
    fn prepare_3d_draw(
        &mut self,
        state: &Draw3DState,
        clip_remap: [f32; 4],
        is_indexed: bool,
    ) -> (ScenePipelineKey, TexBindGroupKey, u32) {
        let s0_active = state.stages[0].color_op > 1;
        let s1_active = s0_active && state.stages[1].color_op > 1;
        let allow_aniso = !self.adapter_info.is_software;

        let (t0_target, has_tex0, tex0_mips, tex0_keyed) = if s0_active {
            self.resolve_stage_texture(state.stages[0].texture)
        } else {
            (TexBindTarget::White, false, false, false)
        };
        let (t1_target, has_tex1, tex1_mips, _) = if s1_active {
            self.resolve_stage_texture(state.stages[1].texture)
        } else {
            (TexBindTarget::White, false, false, false)
        };

        let s0 = &state.stages[0];
        let s1 = &state.stages[1];
        let s0_key = SamplerKey::new(
            matches!(s0.mag_filter, FilterMode::Linear),
            matches!(s0.min_filter, FilterMode::Linear),
            s0.mip_enabled,
            tex0_mips,
            s0.address_u,
            s0.address_v,
            allow_aniso,
        );
        let s1_key = SamplerKey::new(
            matches!(s1.mag_filter, FilterMode::Linear),
            matches!(s1.min_filter, FilterMode::Linear),
            s1.mip_enabled,
            tex1_mips,
            s1.address_u,
            s1.address_v,
            allow_aniso,
        );
        let tex_bg_key = TexBindGroupKey {
            t0: t0_target,
            s0: s0_key,
            t1: t1_target,
            s1: s1_key,
        };
        self.ensure_tex_bind_group(tex_bg_key);
        if s0_active {
            self.mark_texture_used_in_epoch(state.stages[0].texture);
        }
        if s1_active {
            self.mark_texture_used_in_epoch(state.stages[1].texture);
        }

        let pipeline_key = ScenePipelineKey::from_draw_state(
            state,
            is_indexed,
            self.adapter_info.supports_wireframe,
        );
        self.ensure_scene_pipeline(pipeline_key);

        let packed =
            PackedDrawUniforms::from_draw_3d(state, clip_remap, has_tex0, has_tex1, tex0_keyed);
        let uniform_offset = self.push_draw_uniform(&packed);
        (pipeline_key, tex_bg_key, uniform_offset)
    }

    /// Submits a 3D or `XYZRHW` Direct3D 7 draw call (indexed or non-indexed, including `TriangleFan`).
    pub fn draw_3d(
        &mut self,
        state: &Draw3DState,
        vertices: &[GpuVertex],
        indices: Option<&[u32]>,
    ) -> Result<(), RenderError> {
        let Some(clamped_vp) =
            clamp_pixel_viewport(state.pixel_viewport, self.scene_width, self.scene_height)
        else {
            return Ok(());
        };

        let min_v = state.primitive.min_vertices();
        let draw_count = match indices {
            Some(idx) => idx.len(),
            None => vertices.len(),
        };
        if vertices.is_empty() || draw_count < min_v {
            return Ok(());
        }

        // Validate indices up front before mutating staging arenas.
        if let Some(idx) = indices {
            for &i in idx {
                if (i as usize) >= vertices.len() {
                    return Err(RenderError::InvalidInput(format!(
                        "index {i} out of bounds for {} vertices",
                        vertices.len()
                    )));
                }
            }
        }

        let fan_index_est = if matches!(state.primitive, PrimitiveType::TriangleFan) {
            draw_count.saturating_sub(2) * 3
        } else {
            indices.map_or(0, <[u32]>::len)
        };
        let needed_bytes =
            (vertices.len() * GPU_VERTEX_FLOATS + fan_index_est + self.uniform_stride_words) * 4;
        self.maybe_flush_for_staging(needed_bytes);

        let is_indexed = indices.is_some() || matches!(state.primitive, PrimitiveType::TriangleFan);
        let (pipeline_key, tex_bg_key, uniform_offset) =
            self.prepare_3d_draw(state, clamped_vp.clip_remap, is_indexed);

        let first_vertex = u32::try_from(self.staging.scene_verts.len() / GPU_VERTEX_FLOATS)
            .map_err(|_| RenderError::InvalidInput("scene vertex staging overflow".into()))?;
        let vertex_count = u32::try_from(vertices.len())
            .map_err(|_| RenderError::InvalidInput("vertex count exceeds u32".into()))?;
        if first_vertex.checked_add(vertex_count).is_none() {
            return Err(RenderError::InvalidInput(
                "scene vertex staging index overflow".into(),
            ));
        }
        push_gpu_vertices(vertices, &mut self.staging.scene_verts);

        let index_range = if matches!(state.primitive, PrimitiveType::TriangleFan) {
            let first_idx = self.staging.scene_indices.len() as u32;
            let emitted = match indices {
                Some(idx) => triangulate_fan_indexed(
                    idx,
                    vertices.len(),
                    first_vertex,
                    &mut self.staging.scene_indices,
                )
                .unwrap_or(0),
                None => triangulate_fan_non_indexed(
                    vertices.len(),
                    first_vertex,
                    &mut self.staging.scene_indices,
                ),
            };
            if emitted == 0 {
                return Ok(());
            }
            Some((first_idx, emitted as u32))
        } else if let Some(idx) = indices {
            let first_idx = self.staging.scene_indices.len() as u32;
            self.staging.scene_indices.reserve(idx.len());
            for &i in idx {
                self.staging.scene_indices.push(first_vertex + i);
            }
            Some((first_idx, idx.len() as u32))
        } else {
            None
        };

        self.hdr_dirty = true;
        self.pending_ops.push(PendingOp::DrawScene {
            pipeline_key,
            tex_bg_key,
            viewport: clamped_vp.rect,
            scissor: clamped_vp.rect,
            min_depth: clamped_vp.min_depth,
            max_depth: clamped_vp.max_depth,
            uniform_offset,
            geometry: DrawGeometrySource::Staging {
                first_vertex,
                vertex_count,
                index_range,
            },
        });
        Ok(())
    }

    /// Submits an indexed 3D draw reading directly from an immutable GPU-resident [`StaticBufferId`]
    /// using pre-offset 32-bit indices (`base_vertex == 0`) with zero per-frame vertex/index upload.
    pub fn draw_3d_static(
        &mut self,
        state: &Draw3DState,
        buffer: StaticBufferId,
        first_index: u32,
        index_count: u32,
    ) -> Result<(), RenderError> {
        if matches!(state.primitive, PrimitiveType::TriangleFan) {
            return Err(RenderError::InvalidInput(
                "draw_3d_static does not support TriangleFan topology".into(),
            ));
        }
        let (slot_idx, generation) = buffer
            .parts()
            .ok_or_else(|| RenderError::ResourceUnavailable("invalid StaticBufferId".into()))?;
        let total_indices = self
            .static_buffers
            .get(slot_idx)
            .filter(|s| s.generation == generation)
            .and_then(|s| s.entry.as_ref())
            .map(|b| (b.vertex_count, b.index_count))
            .ok_or_else(|| RenderError::ResourceUnavailable("stale StaticBufferId".into()))?;
        let end_index = first_index
            .checked_add(index_count)
            .ok_or_else(|| RenderError::InvalidInput("static index range overflow".into()))?;
        if end_index > total_indices.1 {
            return Err(RenderError::InvalidInput(format!(
                "static index range {first_index}..{end_index} exceeds index_count={}",
                total_indices.1
            )));
        }
        let Some(clamped_vp) =
            clamp_pixel_viewport(state.pixel_viewport, self.scene_width, self.scene_height)
        else {
            return Ok(());
        };
        if total_indices.0 == 0 || (index_count as usize) < state.primitive.min_vertices() {
            return Ok(());
        }

        let needed_bytes = self.uniform_stride_words * 4;
        self.maybe_flush_for_staging(needed_bytes);

        let (pipeline_key, tex_bg_key, uniform_offset) =
            self.prepare_3d_draw(state, clamped_vp.clip_remap, true);

        // Stamp active-epoch usage strictly AFTER `prepare_3d_draw` (whose `ensure_tex_bind_group`
        // may call `self.flush()` and advance `submit_epoch`).
        if let Some(slot) = self.static_buffers.get_mut(slot_idx)
            && slot.generation == generation
            && let Some(entry) = slot.entry.as_mut()
        {
            entry.used_in_epoch = self.submit_epoch;
        }

        self.hdr_dirty = true;
        self.pending_ops.push(PendingOp::DrawScene {
            pipeline_key,
            tex_bg_key,
            viewport: clamped_vp.rect,
            scissor: clamped_vp.rect,
            min_depth: clamped_vp.min_depth,
            max_depth: clamped_vp.max_depth,
            uniform_offset,
            geometry: DrawGeometrySource::Static {
                buffer,
                first_index,
                index_count,
            },
        });
        Ok(())
    }

    /// Submits a batch of 2D HUD/sprite quad triangles (`Flush2DQuadBatch` equivalent).
    ///
    /// Vertices must be `TriangleList` (multiple of 3) in logical `[0..logical_w] x [0..logical_h]`
    /// coordinates; for `sharp_2d`, each vertex's `spec` carries `[u_min, v_min, u_max, v_max]`
    /// with `u_min <= u_max` and `v_min <= v_max`.
    pub fn draw_2d_quads(&mut self, desc: &Draw2DBatchDesc, vertices: &[GpuVertex]) {
        self.draw_2d_quads_scissored(desc, None, vertices);
    }

    /// Submits a batch of 2D HUD/UI quad triangles with an optional physical-pixel scissor clip
    /// intersected against `desc.output_box` (without altering `desc.output_box` viewport mapping).
    pub fn draw_2d_quads_scissored(
        &mut self,
        desc: &Draw2DBatchDesc,
        scissor: Option<ScissorRect>,
        vertices: &[GpuVertex],
    ) {
        if vertices.len() < 3 {
            return;
        }
        let Some(clamped_box) =
            clamp_scissor_rect(desc.output_box, self.scene_width, self.scene_height)
        else {
            return;
        };
        let eff_scissor = if let Some(sc) = scissor {
            let Some(clamped_sc) = clamp_scissor_rect(sc, self.scene_width, self.scene_height)
            else {
                return;
            };
            let x0 = clamped_box.x.max(clamped_sc.x);
            let y0 = clamped_box.y.max(clamped_sc.y);
            let x1 = (clamped_box.x + clamped_box.width).min(clamped_sc.x + clamped_sc.width);
            let y1 = (clamped_box.y + clamped_box.height).min(clamped_sc.y + clamped_sc.height);
            if x1 <= x0 || y1 <= y0 {
                return;
            }
            ScissorRect {
                x: x0,
                y: y0,
                width: x1 - x0,
                height: y1 - y0,
            }
        } else {
            clamped_box
        };

        let needed_bytes = (vertices.len() * GPU_VERTEX_FLOATS + self.uniform_stride_words) * 4;
        self.maybe_flush_for_staging(needed_bytes);

        let (t0_target, has_tex0) = match desc.source {
            Quad2DSource::Solid => (TexBindTarget::White, false),
            Quad2DSource::Texture(id) => {
                let (target, ok, _, _) = self.resolve_stage_texture(id);
                (target, ok)
            }
            Quad2DSource::GrabbedScene => {
                if let Some((_, _, _, _, vgen)) = &self.grabbed_scene
                    && self.grabbed_valid
                {
                    (TexBindTarget::GrabbedScene(*vgen), true)
                } else {
                    (TexBindTarget::White, false)
                }
            }
        };

        let is_linear = matches!(desc.filter, FilterMode::Linear)
            && !matches!(desc.source, Quad2DSource::GrabbedScene);
        let s0_key = SamplerKey::new(
            is_linear,
            is_linear,
            false,
            false,
            TexAddress::Clamp,
            TexAddress::Clamp,
            false,
        );
        let s1_key = SamplerKey::new(
            false,
            false,
            false,
            false,
            TexAddress::Clamp,
            TexAddress::Clamp,
            false,
        );
        let tex_bg_key = TexBindGroupKey {
            t0: t0_target,
            s0: s0_key,
            t1: TexBindTarget::White,
            s1: s1_key,
        };
        self.ensure_tex_bind_group(tex_bg_key);
        if let Quad2DSource::Texture(id) = desc.source {
            self.mark_texture_used_in_epoch(id);
        }

        let use_sharp = has_tex0
            && desc.sharp_2d
            && is_linear
            && !matches!(desc.source, Quad2DSource::GrabbedScene);
        let packed = PackedDrawUniforms::for_2d_quads(
            desc.logical_width,
            desc.logical_height,
            has_tex0,
            use_sharp,
            desc.color_key,
        );
        let uniform_offset = self.push_draw_uniform(&packed);

        let first_vertex = (self.staging.scene_verts.len() / GPU_VERTEX_FLOATS) as u32;
        push_gpu_vertices(vertices, &mut self.staging.scene_verts);
        let vertex_count = (vertices.len() / 3 * 3) as u32;

        if self.hdr_dirty {
            let pipeline_key = ScenePipelineKey::for_2d_quads(desc.color_key);
            self.ensure_scene_pipeline(pipeline_key);
            self.pending_ops.push(PendingOp::DrawScene {
                pipeline_key,
                tex_bg_key,
                viewport: clamped_box,
                scissor: eff_scissor,
                min_depth: 0.0,
                max_depth: 1.0,
                uniform_offset,
                geometry: DrawGeometrySource::Staging {
                    first_vertex,
                    vertex_count,
                    index_range: None,
                },
            });
        } else {
            self.pending_ops.push(PendingOp::DrawLdr2D {
                color_key: desc.color_key,
                tex_bg_key,
                viewport: clamped_box,
                scissor: eff_scissor,
                uniform_offset,
                first_vertex,
                vertex_count,
            });
        }
    }

    /// Composes a 2D logical framebuffer (`8bpp`, `16bpp`, or `32bpp`) into `scene_color` with
    /// centered 4:3 letterbox (or explicit `dst_rect`) and opaque black borders.
    ///
    /// Does **not** swapchain-present, so `dev_menu` overlays composite cleanly on top before
    /// [`Self::present`].
    #[allow(clippy::too_many_arguments)]
    pub fn present_2d(
        &mut self,
        pixels: &[u8],
        width: u32,
        height: u32,
        src_pitch: usize,
        format: PixelFormat,
        palette: Option<&[[u8; 4]; 256]>,
        dst_rect: Option<ScissorRect>,
    ) -> Result<(), RenderError> {
        let max_dim = self.adapter_info.max_texture_dimension_2d;
        if width == 0 || height == 0 || width > max_dim || height > max_dim {
            return Err(RenderError::InvalidInput(format!(
                "invalid 2D framebuffer dimensions {width}x{height}"
            )));
        }

        let rgba = convert_surface_to_rgba8(
            pixels, width, height, src_pitch, format, None, palette, false,
        )?;

        if self.fb_2d_used_epoch == self.submit_epoch {
            self.flush();
        }

        let needs_recreate = match &self.fb_2d_tex {
            Some((_, _, tw, th, _)) => *tw != width || *th != height,
            None => true,
        };
        if needs_recreate {
            let tex = self.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("openkor-fb-2d"),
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
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let bg = create_tex_sampler_bg(
                &self.device,
                "openkor-fb-2d-bg",
                &self.blit_tex_bgl,
                &view,
                &self.blit_linear_sampler,
            );
            self.fb_2d_tex = Some((tex, view, width, height, bg));
        }

        let (tex, _, _, _, _) = self.fb_2d_tex.as_ref().expect("fb_2d_tex created");
        self.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: tex,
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

        let target_rect = dst_rect
            .unwrap_or_else(|| letterbox_rect(self.scene_width, self.scene_height, width, height));
        let Some(clamped) = clamp_scissor_rect(target_rect, self.scene_width, self.scene_height)
        else {
            return Ok(());
        };

        self.maybe_flush_for_staging(self.small_uniform_stride_words * 4);
        let uniform_offset = self.push_blit_uniform([0.0, 0.0, 1.0, 1.0], true, false);
        self.fb_2d_used_epoch = self.submit_epoch;
        self.hdr_dirty = false;
        self.pending_ops.push(PendingOp::Present2D {
            letterbox: clamped,
            uniform_offset,
        });
        Ok(())
    }

    /// Submits a batch of `dev_menu` R8-atlas overlay triangles with optional top-down scissor.
    pub fn overlay_draw_triangles(
        &mut self,
        vertices: &[OverlayVertex],
        screen_w: u32,
        screen_h: u32,
        scissor: Option<ScissorRect>,
    ) {
        let count = (vertices.len() / 3) * 3;
        if count == 0 {
            return;
        }
        let raw_scissor = scissor.unwrap_or(ScissorRect {
            x: 0,
            y: 0,
            width: self.scene_width,
            height: self.scene_height,
        });
        let Some(clamped_scissor) =
            clamp_scissor_rect(raw_scissor, self.scene_width, self.scene_height)
        else {
            return;
        };

        self.auto_resolve_hdr_if_dirty(false);
        let needed_bytes = (count * OVERLAY_VERTEX_WORDS + self.small_uniform_stride_words) * 4;
        self.maybe_flush_for_staging(needed_bytes);

        let uniform_offset = self.push_overlay_uniform(screen_w, screen_h);
        let first_vertex = (self.staging.overlay_verts.len() / OVERLAY_VERTEX_WORDS) as u32;
        push_overlay_vertices(&vertices[..count], &mut self.staging.overlay_verts);

        self.overlay_atlas_used_epoch = self.submit_epoch;
        self.pending_ops.push(PendingOp::DrawOverlay {
            uniform_offset,
            scissor: clamped_scissor,
            first_vertex,
            vertex_count: count as u32,
        });
    }

    /// Flushes all pending scene commands to the GPU queue, preserving live MSAA and depth state
    /// across mid-frame flushes.
    pub fn flush(&mut self) {
        self.flush_internal(false);
    }

    fn flush_internal(&mut self, discard_transient_end: bool) {
        if self.pending_ops.is_empty() {
            return;
        }

        // Upload staged arenas once per flush.
        if !self.staging.scene_verts.is_empty() {
            let byte_len = self.staging.scene_verts.len() * core::mem::size_of::<f32>();
            self.total_staged_vertex_bytes = self
                .total_staged_vertex_bytes
                .saturating_add(byte_len as u64);
            self.ensure_scene_vb(byte_len);
            if let Some((buf, _)) = &self.buffers.scene_vb {
                self.queue
                    .write_buffer(buf, 0, bytemuck::cast_slice(&self.staging.scene_verts));
            }
        }
        if !self.staging.scene_indices.is_empty() {
            let byte_len = self.staging.scene_indices.len() * core::mem::size_of::<u32>();
            self.ensure_scene_ib(byte_len);
            if let Some((buf, _)) = &self.buffers.scene_ib {
                self.queue
                    .write_buffer(buf, 0, bytemuck::cast_slice(&self.staging.scene_indices));
            }
        }
        if !self.staging.draw_uniforms.is_empty() {
            let byte_len = self.staging.draw_uniforms.len() * core::mem::size_of::<u32>();
            self.ensure_draw_ub(byte_len);
            if let Some((buf, _, _)) = &self.buffers.draw_ub {
                self.queue
                    .write_buffer(buf, 0, bytemuck::cast_slice(&self.staging.draw_uniforms));
            }
        }
        if !self.staging.clear_uniforms.is_empty() {
            let byte_len = self.staging.clear_uniforms.len() * core::mem::size_of::<u32>();
            self.ensure_clear_ub(byte_len);
            if let Some((buf, _, _)) = &self.buffers.clear_ub {
                self.queue
                    .write_buffer(buf, 0, bytemuck::cast_slice(&self.staging.clear_uniforms));
            }
        }
        if !self.staging.blit_uniforms.is_empty() {
            let byte_len = self.staging.blit_uniforms.len() * core::mem::size_of::<u32>();
            self.ensure_blit_ub(byte_len);
            if let Some((buf, _, _)) = &self.buffers.blit_ub {
                self.queue
                    .write_buffer(buf, 0, bytemuck::cast_slice(&self.staging.blit_uniforms));
            }
        }
        if !self.staging.overlay_uniforms.is_empty() {
            let byte_len = self.staging.overlay_uniforms.len() * core::mem::size_of::<u32>();
            self.ensure_overlay_ub(byte_len);
            if let Some((buf, _, _)) = &self.buffers.overlay_ub {
                self.queue.write_buffer(
                    buf,
                    0,
                    bytemuck::cast_slice(&self.staging.overlay_uniforms),
                );
            }
        }
        if !self.staging.overlay_verts.is_empty() {
            let byte_len = self.staging.overlay_verts.len() * core::mem::size_of::<u32>();
            self.ensure_overlay_vb(byte_len);
            if let Some((buf, _)) = &self.buffers.overlay_vb {
                self.queue
                    .write_buffer(buf, 0, bytemuck::cast_slice(&self.staging.overlay_verts));
            }
        }

        enum PlannedSegment {
            SnapshotScene,
            CaptureGlassRefraction {
                target: TextureId,
                uniform_offset: u32,
            },
            ScenePass {
                color_load: wgpu::LoadOp<wgpu::Color>,
                depth_load: wgpu::LoadOp<f32>,
                start: usize,
                end: usize,
            },
            LdrPass {
                color_load: wgpu::LoadOp<wgpu::Color>,
                has_discard_hdr_resolve: bool,
                start: usize,
                end: usize,
            },
        }

        let ops = core::mem::take(&mut self.pending_ops);
        let full_rect = ScissorRect {
            x: 0,
            y: 0,
            width: self.scene_width,
            height: self.scene_height,
        };
        let mut stats = PassStoreStats::default();
        let mut segments: Vec<PlannedSegment> = Vec::with_capacity(4);
        let mut idx = 0usize;
        while idx < ops.len() {
            match &ops[idx] {
                PendingOp::SnapshotScene => {
                    segments.push(PlannedSegment::SnapshotScene);
                    idx += 1;
                }
                PendingOp::CaptureGlassRefraction {
                    target,
                    uniform_offset,
                } => {
                    segments.push(PlannedSegment::CaptureGlassRefraction {
                        target: *target,
                        uniform_offset: *uniform_offset,
                    });
                    idx += 1;
                }
                PendingOp::ResolveHdrToLdr { .. }
                | PendingOp::ClearLdr { .. }
                | PendingOp::Present2D { .. }
                | PendingOp::DrawLdr2D { .. }
                | PendingOp::DrawOverlay { .. } => {
                    let (color_load, has_discard_hdr_resolve, start) = match &ops[idx] {
                        PendingOp::ResolveHdrToLdr { discard_hdr } => {
                            let s = idx;
                            idx += 1;
                            (wgpu::LoadOp::Clear(wgpu::Color::BLACK), *discard_hdr, s)
                        }
                        PendingOp::ClearLdr { color } => {
                            let load = wgpu::LoadOp::Clear(wgpu::Color {
                                r: f64::from(color[0]),
                                g: f64::from(color[1]),
                                b: f64::from(color[2]),
                                a: f64::from(color[3]),
                            });
                            idx += 1;
                            (load, false, idx)
                        }
                        PendingOp::Present2D { .. } => {
                            let s = idx;
                            idx += 1;
                            (wgpu::LoadOp::Clear(wgpu::Color::BLACK), false, s)
                        }
                        _ => {
                            let s = idx;
                            idx += 1;
                            (wgpu::LoadOp::Load, false, s)
                        }
                    };
                    while idx < ops.len()
                        && matches!(
                            ops[idx],
                            PendingOp::DrawLdr2D { .. } | PendingOp::DrawOverlay { .. }
                        )
                    {
                        idx += 1;
                    }
                    segments.push(PlannedSegment::LdrPass {
                        color_load,
                        has_discard_hdr_resolve,
                        start,
                        end: idx,
                    });
                }
                _ => {
                    let (color_load, mut depth_load) = if let PendingOp::ClearFull {
                        flags,
                        color,
                        depth,
                    } = &ops[idx]
                    {
                        let cl = if flags.color {
                            wgpu::LoadOp::Clear(wgpu::Color {
                                r: f64::from(color[0]),
                                g: f64::from(color[1]),
                                b: f64::from(color[2]),
                                a: f64::from(color[3]),
                            })
                        } else {
                            wgpu::LoadOp::Load
                        };
                        let dl = if flags.depth {
                            wgpu::LoadOp::Clear(*depth)
                        } else {
                            wgpu::LoadOp::Load
                        };
                        idx += 1;
                        (cl, dl)
                    } else {
                        (wgpu::LoadOp::Load, wgpu::LoadOp::Load)
                    };
                    let mut start = idx;
                    while idx < ops.len()
                        && matches!(
                            ops[idx],
                            PendingOp::ClearSubRect { .. } | PendingOp::DrawScene { .. }
                        )
                    {
                        idx += 1;
                    }
                    // Promote leading full-frame depth-only ClearSubRects on any pass to hardware LoadOp::Clear.
                    while start < idx
                        && let PendingOp::ClearSubRect {
                            flags: sf,
                            scissor,
                            depth: sd,
                            ..
                        } = &ops[start]
                        && *sf == ClearFlags::DEPTH
                        && *scissor == full_rect
                    {
                        depth_load = wgpu::LoadOp::Clear(*sd);
                        start += 1;
                        stats.promoted_depth_clears += 1;
                    }
                    segments.push(PlannedSegment::ScenePass {
                        color_load,
                        depth_load,
                        start,
                        end: idx,
                    });
                }
            }
        }

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("openkor-flush-enc"),
            });

        let has_msaa = self.scene_hdr_msaa.is_some();
        for seg_idx in 0..segments.len() {
            match segments[seg_idx] {
                PlannedSegment::SnapshotScene => {
                    if let Some((grab_tex, _, gw, gh, _)) = &self.grabbed_scene
                        && *gw == self.scene_width
                        && *gh == self.scene_height
                    {
                        encoder.copy_texture_to_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &self.scene_ldr,
                                mip_level: 0,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            wgpu::TexelCopyTextureInfo {
                                texture: grab_tex,
                                mip_level: 0,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            wgpu::Extent3d {
                                width: self.scene_width,
                                height: self.scene_height,
                                depth_or_array_layers: 1,
                            },
                        );
                    }
                }
                PlannedSegment::CaptureGlassRefraction {
                    target,
                    uniform_offset,
                } => {
                    if let Some((env_tex, env_view, ew, eh)) = &self.glass_env_target
                        && let Some(dst) = self.get_texture(target)
                        && dst.width == *ew
                        && dst.height == *eh
                        && dst.format == SCENE_LDR_FORMAT
                        && let Some((_, _, ub_bg)) = &self.buffers.blit_ub
                    {
                        {
                            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                label: Some("openkor-glass-refract-pass"),
                                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                                    view: env_view,
                                    depth_slice: None,
                                    resolve_target: None,
                                    ops: wgpu::Operations {
                                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                        store: wgpu::StoreOp::Store,
                                    },
                                })],
                                depth_stencil_attachment: None,
                                timestamp_writes: None,
                                occlusion_query_set: None,
                                multiview_mask: None,
                            });
                            pass.set_viewport(0.0, 0.0, *ew as f32, *eh as f32, 0.0, 1.0);
                            pass.set_scissor_rect(0, 0, *ew, *eh);
                            pass.set_pipeline(&self.blit_readback_pipeline);
                            pass.set_bind_group(0, ub_bg, &[uniform_offset]);
                            pass.set_bind_group(1, &self.scene_hdr_blit_bg, &[]);
                            pass.draw(0..3, 0..1);
                        }
                        encoder.copy_texture_to_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: env_tex,
                                mip_level: 0,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            wgpu::TexelCopyTextureInfo {
                                texture: &dst.texture,
                                mip_level: 0,
                                origin: wgpu::Origin3d::ZERO,
                                aspect: wgpu::TextureAspect::All,
                            },
                            wgpu::Extent3d {
                                width: *ew,
                                height: *eh,
                                depth_or_array_layers: 1,
                            },
                        );
                    }
                }
                PlannedSegment::ScenePass {
                    color_load,
                    mut depth_load,
                    start,
                    end,
                } => {
                    enum NextHdrOutcome {
                        DiscardBoth,
                        NextScene {
                            clears_color: bool,
                            clears_depth: bool,
                        },
                        EndOfFlush,
                    }
                    let mut outcome = NextHdrOutcome::EndOfFlush;
                    for s in &segments[(seg_idx + 1)..] {
                        match s {
                            PlannedSegment::LdrPass {
                                has_discard_hdr_resolve: true,
                                ..
                            } => {
                                outcome = NextHdrOutcome::DiscardBoth;
                                break;
                            }
                            PlannedSegment::ScenePass {
                                color_load: nc,
                                depth_load: nd,
                                ..
                            } => {
                                outcome = NextHdrOutcome::NextScene {
                                    clears_color: matches!(nc, wgpu::LoadOp::Clear(_)),
                                    clears_depth: matches!(nd, wgpu::LoadOp::Clear(_)),
                                };
                                break;
                            }
                            _ => {}
                        }
                    }
                    let color_store = if !has_msaa {
                        wgpu::StoreOp::Store
                    } else {
                        match outcome {
                            NextHdrOutcome::DiscardBoth
                            | NextHdrOutcome::NextScene {
                                clears_color: true, ..
                            } => wgpu::StoreOp::Discard,
                            NextHdrOutcome::NextScene {
                                clears_color: false,
                                ..
                            } => wgpu::StoreOp::Store,
                            NextHdrOutcome::EndOfFlush if discard_transient_end => {
                                wgpu::StoreOp::Discard
                            }
                            NextHdrOutcome::EndOfFlush => wgpu::StoreOp::Store,
                        }
                    };
                    let depth_store = match outcome {
                        NextHdrOutcome::DiscardBoth
                        | NextHdrOutcome::NextScene {
                            clears_depth: true, ..
                        } => wgpu::StoreOp::Discard,
                        NextHdrOutcome::NextScene {
                            clears_depth: false,
                            ..
                        } => wgpu::StoreOp::Store,
                        NextHdrOutcome::EndOfFlush if discard_transient_end => {
                            wgpu::StoreOp::Discard
                        }
                        NextHdrOutcome::EndOfFlush => wgpu::StoreOp::Store,
                    };

                    if has_msaa
                        && matches!(color_load, wgpu::LoadOp::Load)
                        && !self.msaa_color_valid
                    {
                        let seed_depth_ops =
                            if !self.depth_valid || matches!(depth_load, wgpu::LoadOp::Clear(_)) {
                                wgpu::Operations {
                                    load: wgpu::LoadOp::Clear(REVERSED_Z_FAR),
                                    store: wgpu::StoreOp::Discard,
                                }
                            } else {
                                wgpu::Operations {
                                    load: wgpu::LoadOp::Load,
                                    store: wgpu::StoreOp::Store,
                                }
                            };
                        self.encode_msaa_seed_pass(&mut encoder, seed_depth_ops);
                        stats.msaa_seed_blits += 1;
                        self.msaa_color_valid = true;
                    }
                    if matches!(depth_load, wgpu::LoadOp::Load) && !self.depth_valid {
                        depth_load = wgpu::LoadOp::Clear(REVERSED_Z_FAR);
                    }

                    self.encode_scene_pass(
                        &mut encoder,
                        color_load,
                        color_store,
                        depth_load,
                        depth_store,
                        &ops[start..end],
                    );

                    stats.scene_passes += 1;
                    if has_msaa && color_store == wgpu::StoreOp::Discard {
                        stats.msaa_color_discards += 1;
                    }
                    if depth_store == wgpu::StoreOp::Discard {
                        stats.depth_discards += 1;
                    }
                    self.msaa_color_valid = !has_msaa || color_store == wgpu::StoreOp::Store;
                    self.depth_valid = depth_store == wgpu::StoreOp::Store;
                }
                PlannedSegment::LdrPass {
                    color_load,
                    start,
                    end,
                    ..
                } => {
                    self.encode_ldr_pass(&mut encoder, color_load, &ops[start..end]);
                }
            }
        }

        self.queue.submit(core::iter::once(encoder.finish()));
        self.staging.clear();
        self.submit_epoch = self.submit_epoch.wrapping_add(1).max(1);
        self.last_flush_stats = stats;
    }

    /// Flushes pending rendering (auto-resolving `scene_hdr` → `scene_ldr` if dirty and
    /// discarding transient MSAA color and depth tiles on the final scene pass) and presents
    /// `scene_ldr` to the attached swapchain surface.
    ///
    /// In offscreen mode (or while surface is suspended/paused), flushes pending GPU work and
    /// returns `Ok(())`.
    pub fn present(&mut self) -> Result<(), RenderError> {
        self.auto_resolve_hdr_if_dirty(true);
        self.flush_internal(true);

        let (surf_format, frame, suboptimal) = {
            let Some(active) = self.surface.as_ref() else {
                return Ok(());
            };
            if active.paused {
                return Ok(());
            }
            let Some((frame, suboptimal)) =
                acquire_surface_frame(&self.device, &active.surface, &active.config)?
            else {
                return Ok(());
            };
            (active.config.format, frame, suboptimal)
        };
        self.present_blit_frame(frame, surf_format, false);
        if suboptimal && let Some(active) = self.surface.as_ref() {
            active.surface.configure(&self.device, &active.config);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    pub(super) fn present_blit_frame(
        &mut self,
        frame: wgpu::SurfaceTexture,
        surf_format: wgpu::TextureFormat,
        is_splash: bool,
    ) {
        let linearize_srgb = surf_format.has_srgb_suffix();
        if !self
            .present_pipelines
            .iter()
            .any(|(f, _)| *f == surf_format)
        {
            let pl = create_blit_pipeline(
                &self.device,
                &self.blit_pipeline_layout,
                &self.blit_shader,
                surf_format,
                false,
                1,
            );
            self.present_pipelines.push((surf_format, pl));
        }

        let uniform_words = pack_blit_uniforms([0.0, 0.0, 1.0, 1.0], true, linearize_srgb);
        let u_bytes = bytemuck::cast_slice(&uniform_words);
        let padded_bytes = align_up_u64(u_bytes.len() as u64, 256) as usize;
        self.ensure_blit_ub(padded_bytes);
        let (ub, _, ub_bg) = self.buffers.blit_ub.as_ref().expect("blit_ub allocated");
        self.queue.write_buffer(ub, 0, u_bytes);

        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let (_, pipeline) = self
            .present_pipelines
            .iter()
            .find(|(f, _)| *f == surf_format)
            .expect("present pipeline cached");
        let src_bg = if is_splash {
            &self.splash.as_ref().expect("splash active").blit_bg
        } else {
            &self.scene_ldr_blit_bg
        };

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some(if is_splash {
                    "openkor-splash-enc"
                } else {
                    "openkor-present-enc"
                }),
            });
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some(if is_splash {
                    "openkor-splash-pass"
                } else {
                    "openkor-present-pass"
                }),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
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
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, ub_bg, &[0]);
            pass.set_bind_group(1, src_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        self.queue.submit(core::iter::once(encoder.finish()));
        self.queue.present(frame);
    }

    fn get_static_buffer(&self, id: StaticBufferId) -> Option<&GpuStaticBuffer> {
        let (slot_idx, generation) = id.parts()?;
        let slot = self.static_buffers.get(slot_idx)?;
        if slot.generation != generation {
            return None;
        }
        slot.entry.as_ref()
    }

    pub(super) fn encode_msaa_seed_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        depth_ops: wgpu::Operations<f32>,
    ) {
        let (Some((_, msaa_view)), Some(pipeline)) =
            (&self.scene_hdr_msaa, &self.blit_hdr_msaa_pipeline)
        else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-msaa-seed-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: msaa_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.scene_depth_view,
                depth_ops: Some(depth_ops),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_viewport(
            0.0,
            0.0,
            self.scene_width as f32,
            self.scene_height as f32,
            0.0,
            1.0,
        );
        pass.set_scissor_rect(0, 0, self.scene_width, self.scene_height);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.identity_blit_bg, &[self.identity_hdr_blit_offset]);
        pass.set_bind_group(1, &self.scene_hdr_blit_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    fn encode_scene_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_load: wgpu::LoadOp<wgpu::Color>,
        color_store: wgpu::StoreOp,
        depth_load: wgpu::LoadOp<f32>,
        depth_store: wgpu::StoreOp,
        ops: &[PendingOp],
    ) {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum BoundBuf {
            Staging,
            Static(StaticBufferId),
        }

        let (color_view, resolve_target) = if let Some((_, msaa_view)) = &self.scene_hdr_msaa {
            (msaa_view, Some(&self.scene_hdr_view))
        } else {
            (&self.scene_hdr_view, None)
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-scene-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                resolve_target,
                ops: wgpu::Operations {
                    load: color_load,
                    store: color_store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.scene_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: depth_load,
                    store: depth_store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });

        let mut last_pipeline: Option<ScenePipelineKey> = None;
        let mut last_tex_bg: Option<TexBindGroupKey> = None;
        let mut last_vb: Option<BoundBuf> = None;
        let mut last_ib: Option<BoundBuf> = None;
        let mut last_viewport: Option<(ScissorRect, u32, u32)> = None;
        let mut last_scissor: Option<ScissorRect> = None;

        for op in ops {
            match op {
                PendingOp::ClearSubRect {
                    flags,
                    scissor,
                    uniform_offset,
                    ..
                } => {
                    let Some((_, _, clear_bg)) = &self.buffers.clear_ub else {
                        continue;
                    };
                    let pl = match (flags.color, flags.depth) {
                        (true, true) => &self.clear_both_pipeline,
                        (true, false) => &self.clear_color_pipeline,
                        (false, true) => &self.clear_depth_pipeline,
                        (false, false) => continue,
                    };
                    pass.set_viewport(
                        0.0,
                        0.0,
                        self.scene_width as f32,
                        self.scene_height as f32,
                        0.0,
                        1.0,
                    );
                    pass.set_scissor_rect(scissor.x, scissor.y, scissor.width, scissor.height);
                    pass.set_pipeline(pl);
                    pass.set_bind_group(0, clear_bg, &[*uniform_offset]);
                    pass.draw(0..3, 0..1);
                    // Incompatible group(0) layout disturbs group(1) under Vulkan/WebGPU rules.
                    last_pipeline = None;
                    last_tex_bg = None;
                    last_viewport = None;
                    last_scissor = None;
                }
                PendingOp::DrawScene {
                    pipeline_key,
                    tex_bg_key,
                    viewport,
                    scissor,
                    min_depth,
                    max_depth,
                    uniform_offset,
                    geometry,
                } => {
                    let (Some(pl), Some(tbg), Some((_, _, ubg))) = (
                        self.scene_pipelines.get(pipeline_key),
                        self.tex_bind_groups.get(tex_bg_key),
                        &self.buffers.draw_ub,
                    ) else {
                        continue;
                    };
                    let (vb_buf, vb_tag, ib_info, draw_range) = match *geometry {
                        DrawGeometrySource::Staging {
                            first_vertex,
                            vertex_count,
                            index_range,
                        } => {
                            let Some((vb, _)) = &self.buffers.scene_vb else {
                                continue;
                            };
                            let ib = if let Some((first_idx, idx_count)) = index_range {
                                let Some((ib, _)) = &self.buffers.scene_ib else {
                                    continue;
                                };
                                Some((ib, BoundBuf::Staging, first_idx, idx_count))
                            } else {
                                None
                            };
                            (vb, BoundBuf::Staging, ib, (first_vertex, vertex_count))
                        }
                        DrawGeometrySource::Static {
                            buffer,
                            first_index,
                            index_count,
                        } => {
                            let Some(sb) = self.get_static_buffer(buffer) else {
                                continue;
                            };
                            (
                                &sb.vertex_buffer,
                                BoundBuf::Static(buffer),
                                Some((
                                    &sb.index_buffer,
                                    BoundBuf::Static(buffer),
                                    first_index,
                                    index_count,
                                )),
                                (0, 0),
                            )
                        }
                    };
                    let vp_key = (*viewport, min_depth.to_bits(), max_depth.to_bits());
                    if last_viewport != Some(vp_key) {
                        let rev_min_depth = (1.0 - *max_depth).clamp(0.0, 1.0);
                        let rev_max_depth = (1.0 - *min_depth).clamp(rev_min_depth, 1.0);
                        pass.set_viewport(
                            viewport.x as f32,
                            viewport.y as f32,
                            viewport.width as f32,
                            viewport.height as f32,
                            rev_min_depth,
                            rev_max_depth,
                        );
                        last_viewport = Some(vp_key);
                    }
                    if last_scissor != Some(*scissor) {
                        pass.set_scissor_rect(scissor.x, scissor.y, scissor.width, scissor.height);
                        last_scissor = Some(*scissor);
                    }
                    if last_pipeline != Some(*pipeline_key) {
                        pass.set_pipeline(pl);
                        last_pipeline = Some(*pipeline_key);
                    }
                    pass.set_bind_group(0, ubg, &[*uniform_offset]);
                    if last_tex_bg != Some(*tex_bg_key) {
                        pass.set_bind_group(1, tbg, &[]);
                        last_tex_bg = Some(*tex_bg_key);
                    }
                    if last_vb != Some(vb_tag) {
                        pass.set_vertex_buffer(0, vb_buf.slice(..));
                        last_vb = Some(vb_tag);
                    }
                    if let Some((ib_buf, ib_tag, first_idx, idx_count)) = ib_info {
                        if last_ib != Some(ib_tag) {
                            pass.set_index_buffer(ib_buf.slice(..), wgpu::IndexFormat::Uint32);
                            last_ib = Some(ib_tag);
                        }
                        // Pre-offset 32-bit indices keep `base_vertex == 0` across all backends.
                        pass.draw_indexed(first_idx..(first_idx + idx_count), 0, 0..1);
                    } else {
                        let (first_vertex, vertex_count) = draw_range;
                        pass.draw(first_vertex..(first_vertex + vertex_count), 0..1);
                    }
                }
                PendingOp::ClearFull { .. }
                | PendingOp::ResolveHdrToLdr { .. }
                | PendingOp::ClearLdr { .. }
                | PendingOp::DrawLdr2D { .. }
                | PendingOp::Present2D { .. }
                | PendingOp::DrawOverlay { .. }
                | PendingOp::SnapshotScene
                | PendingOp::CaptureGlassRefraction { .. } => {}
            }
        }
    }

    fn encode_ldr_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_load: wgpu::LoadOp<wgpu::Color>,
        ops: &[PendingOp],
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-ldr-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.scene_ldr_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: color_load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            ..Default::default()
        });

        let mut last_2d_blend: Option<bool> = None;
        let mut last_tex_bg: Option<TexBindGroupKey> = None;
        let mut last_vb_staging = false;
        let mut last_viewport: Option<ScissorRect> = None;
        let mut last_scissor: Option<ScissorRect> = None;

        for op in ops {
            match op {
                PendingOp::ResolveHdrToLdr { .. } => {
                    pass.set_viewport(
                        0.0,
                        0.0,
                        self.scene_width as f32,
                        self.scene_height as f32,
                        0.0,
                        1.0,
                    );
                    pass.set_scissor_rect(0, 0, self.scene_width, self.scene_height);
                    pass.set_pipeline(&self.blit_readback_pipeline);
                    pass.set_bind_group(0, &self.identity_blit_bg, &[0]);
                    pass.set_bind_group(1, &self.scene_hdr_blit_bg, &[]);
                    pass.draw(0..3, 0..1);
                    last_2d_blend = None;
                    last_tex_bg = None;
                    last_viewport = None;
                    last_scissor = None;
                }
                PendingOp::Present2D {
                    letterbox,
                    uniform_offset,
                } => {
                    let (Some((_, _, ubg)), Some((_, _, _, _, fb_bg))) =
                        (&self.buffers.blit_ub, &self.fb_2d_tex)
                    else {
                        continue;
                    };
                    pass.set_viewport(
                        letterbox.x as f32,
                        letterbox.y as f32,
                        letterbox.width as f32,
                        letterbox.height as f32,
                        0.0,
                        1.0,
                    );
                    pass.set_scissor_rect(
                        letterbox.x,
                        letterbox.y,
                        letterbox.width,
                        letterbox.height,
                    );
                    pass.set_pipeline(&self.blit_readback_pipeline);
                    pass.set_bind_group(0, ubg, &[*uniform_offset]);
                    pass.set_bind_group(1, fb_bg, &[]);
                    pass.draw(0..3, 0..1);
                    last_2d_blend = None;
                    last_tex_bg = None;
                    last_viewport = None;
                    last_scissor = None;
                }
                PendingOp::DrawLdr2D {
                    color_key,
                    tex_bg_key,
                    viewport,
                    scissor,
                    uniform_offset,
                    first_vertex,
                    vertex_count,
                } => {
                    let (Some(tbg), Some((_, _, ubg)), Some((vb, _))) = (
                        self.tex_bind_groups.get(tex_bg_key),
                        &self.buffers.draw_ub,
                        &self.buffers.scene_vb,
                    ) else {
                        continue;
                    };
                    if last_viewport != Some(*viewport) {
                        pass.set_viewport(
                            viewport.x as f32,
                            viewport.y as f32,
                            viewport.width as f32,
                            viewport.height as f32,
                            0.0,
                            1.0,
                        );
                        last_viewport = Some(*viewport);
                    }
                    if last_scissor != Some(*scissor) {
                        pass.set_scissor_rect(scissor.x, scissor.y, scissor.width, scissor.height);
                        last_scissor = Some(*scissor);
                    }
                    if last_2d_blend != Some(*color_key) {
                        let pl = if *color_key {
                            &self.ldr_2d_blend_pipeline
                        } else {
                            &self.ldr_2d_opaque_pipeline
                        };
                        pass.set_pipeline(pl);
                        last_2d_blend = Some(*color_key);
                    }
                    pass.set_bind_group(0, ubg, &[*uniform_offset]);
                    if last_tex_bg != Some(*tex_bg_key) {
                        pass.set_bind_group(1, tbg, &[]);
                        last_tex_bg = Some(*tex_bg_key);
                    }
                    if !last_vb_staging {
                        pass.set_vertex_buffer(0, vb.slice(..));
                        last_vb_staging = true;
                    }
                    pass.draw(*first_vertex..(*first_vertex + *vertex_count), 0..1);
                }
                PendingOp::DrawOverlay {
                    uniform_offset,
                    scissor,
                    first_vertex,
                    vertex_count,
                } => {
                    let (Some((_, _, ubg)), Some((vb, _))) =
                        (&self.buffers.overlay_ub, &self.buffers.overlay_vb)
                    else {
                        continue;
                    };
                    pass.set_viewport(
                        0.0,
                        0.0,
                        self.scene_width as f32,
                        self.scene_height as f32,
                        0.0,
                        1.0,
                    );
                    pass.set_scissor_rect(scissor.x, scissor.y, scissor.width, scissor.height);
                    pass.set_pipeline(&self.overlay_pipeline);
                    pass.set_bind_group(0, ubg, &[*uniform_offset]);
                    pass.set_bind_group(1, &self.overlay_atlas.2, &[]);
                    pass.set_vertex_buffer(0, vb.slice(..));
                    pass.draw(*first_vertex..(*first_vertex + *vertex_count), 0..1);
                    last_2d_blend = None;
                    last_tex_bg = None;
                    last_vb_staging = false;
                    last_viewport = None;
                    last_scissor = None;
                }
                PendingOp::ClearFull { .. }
                | PendingOp::ClearSubRect { .. }
                | PendingOp::DrawScene { .. }
                | PendingOp::ClearLdr { .. }
                | PendingOp::SnapshotScene
                | PendingOp::CaptureGlassRefraction { .. } => {}
            }
        }
    }

    pub(super) fn maybe_flush_for_staging(&mut self, incoming_bytes: usize) {
        if !self.pending_ops.is_empty()
            && self.staging.approx_bytes().saturating_add(incoming_bytes)
                > MAX_STAGING_BYTES_PER_FLUSH
        {
            self.flush();
        }
    }

    fn push_draw_uniform(&mut self, packed: &PackedDrawUniforms) -> u32 {
        let offset_bytes = (self.staging.draw_uniforms.len() * 4) as u32;
        let start = self.staging.draw_uniforms.len();
        self.staging
            .draw_uniforms
            .resize(start + self.uniform_stride_words, 0);
        self.staging.draw_uniforms[start..start + DRAW_UNIFORMS_WORDS]
            .copy_from_slice(&packed.words);
        offset_bytes
    }

    fn push_clear_uniform(&mut self, color: [f32; 4], depth: f32) -> u32 {
        let packed = pack_clear_uniforms(color, depth);
        push_aligned_uniform(
            &mut self.staging.clear_uniforms,
            self.small_uniform_stride_words,
            &packed,
        )
    }

    fn push_blit_uniform(
        &mut self,
        uv_rect: [f32; 4],
        force_opaque_alpha: bool,
        linearize_srgb: bool,
    ) -> u32 {
        let packed = pack_blit_uniforms(uv_rect, force_opaque_alpha, linearize_srgb);
        push_aligned_uniform(
            &mut self.staging.blit_uniforms,
            self.small_uniform_stride_words,
            &packed,
        )
    }

    fn push_overlay_uniform(&mut self, screen_w: u32, screen_h: u32) -> u32 {
        let packed = pack_overlay_uniforms(screen_w, screen_h);
        push_aligned_uniform(
            &mut self.staging.overlay_uniforms,
            self.small_uniform_stride_words,
            &packed,
        )
    }
}
