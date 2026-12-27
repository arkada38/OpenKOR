use crate::math::{
    PrepassPipelineKey, SamplerKey, ScenePipelineKey, camera_fwd_from_view,
    camera_world_pos_from_view, clamp_pixel_viewport, clamp_scissor_rect, letterbox_rect,
    sanitize_clear_depth, triangulate_fan_indexed, triangulate_fan_non_indexed,
};
use crate::pixels::convert_surface_to_rgba8;
use crate::semantic_material::SurfaceFlags;
use crate::shaders::{
    CLUSTER_DIM_X, CLUSTER_DIM_Y, CLUSTER_DIM_Z, CLUSTER_VIEW_WORDS, FrameLightingPack,
    GPU_LIGHT_WORDS, MAX_CLUSTERED_VIEWS_PER_FLUSH, OBJECT_INSTANCE_WORDS, OVERLAY_VERTEX_WORDS,
    POST_FLAG_AO_ACTIVE, POST_FLAG_ATMOS_FOG, POST_FLAG_BLOOM_ACTIVE, PackedFrameUniforms,
    PackedMaterialUniforms, REFLECTION_FLAG_SSR_ACTIVE, SsrUniformParams, VERTEX_2D_WORDS,
    VERTEX_3D_WORDS, pack_blit_uniforms, pack_clear_uniforms, pack_cluster_cull_uniforms,
    pack_gtao_uniforms, pack_overlay_uniforms, pack_resolve_post_uniforms_with_debug,
    pack_shadow_pass_uniforms, pack_shadow_uniforms, pack_spot_shadow_uniforms, pack_ssr_uniforms,
    pack_ui_2d_uniforms, push_gpu_light, push_object_instance, push_overlay_vertices,
    push_vertex_2d, push_vertex_3d, reverse_z_proj_matrix,
};
use crate::shadows::CsmShadowUniforms;
use crate::spot_shadows::SpotShadowUniforms;
use crate::types::{
    ClearFlags, ClusteredViewDesc, CullMode, Draw2DBatchDesc, Draw3DState, FilterMode,
    ForwardHemiViewDesc, InstanceTransform, MAX_SHADER_LIGHTS, OverlayVertex, PBR_MAP_EMISSIVE,
    PBR_MAP_METALLIC, PBR_MAP_NORMAL, PBR_MAP_ROUGHNESS, PassStoreStats, PixelFormat,
    PrimitiveType, Quad2DSource, RenderDebugTiles, RenderDebugView, RenderError, ScissorRect,
    ShadowDrawDesc, SideMirrorSlot, StaticBufferId, TexAddress, TextureId, Vertex2D, Vertex3D,
};

use super::init::acquire_surface_frame;
use super::profiler::{
    BLOOM_PASS_LABEL, CAB_3D_PASS_LABEL, DEPTH_RESOLVE_PASS_LABEL, ENV_PROBE_PASS_LABEL,
    FXAA_PASS_LABEL, GTAO_PASS_LABEL, POST_SSR_1X_PASS_LABEL, PREPASS_PASS_LABEL,
    SHADOW_CSM_PASS_LABEL, SHADOW_SPOT_PASS_LABEL, SIDE_MIRROR_PASS_LABEL, SSR_PASS_LABEL,
};
use super::resources::{create_tex_sampler_bg, push_aligned_uniform};
use super::{
    ActiveEnvProbeFace, ActiveLightingView, ActiveRenderPhase, ActiveShadowCascade,
    ActiveShadowPass, ActiveSideMirror, ActiveSpotShadowTile, ClusteredLightingState,
    DrawGeometrySource, ForwardHemiLightingState, GpuStaticBuffer, MAX_STAGING_BYTES_PER_FLUSH,
    PendingOp, REVERSED_Z_FAR, RenderEngine, SCENE_LDR_FORMAT, TexBindGroupKey, TexBindTarget,
};

#[derive(Clone, Copy, PartialEq, Eq)]
enum ShadowBufTag {
    Staging,
    Static(StaticBufferId),
}

#[derive(Default)]
struct ShadowDrawEncodeState {
    last_pso: Option<(bool, bool)>,
    last_tex_bg: Option<TexBindGroupKey>,
    last_vb: Option<ShadowBufTag>,
    last_ib: Option<ShadowBufTag>,
}

#[inline]
fn record_3d_draw_stats(stats: &mut PassStoreStats, instance_count: u32) {
    stats.draw_calls_3d = stats.draw_calls_3d.saturating_add(1);
    stats.instances_drawn_3d = stats.instances_drawn_3d.saturating_add(instance_count);
    if instance_count > 1 {
        stats.instanced_draw_calls_3d = stats.instanced_draw_calls_3d.saturating_add(1);
    }
}

impl RenderEngine {
    #[inline]
    fn active_aux_1x_dims(&self) -> Option<(u32, u32)> {
        if self.active_env_probe_face.is_some() {
            let res = self.env_probe_targets.active_resolution();
            Some((res, res))
        } else if let Some(mirror) = &self.active_side_mirror {
            self.side_mirror_targets[mirror.slot.index()]
                .as_ref()
                .map(|t| (t.width, t.height))
        } else {
            None
        }
    }

    #[inline]
    fn in_aux_1x_pass(&self) -> bool {
        self.active_env_probe_face.is_some() || self.active_side_mirror.is_some()
    }

    /// Returns `true` when the active render phase will sample mod sidecar PBR maps
    /// (`Prepass` or a modern `Clustered`/`ForwardHemi` view outside `EnvProbe` / `SideMirror`).
    #[inline]
    #[must_use]
    pub fn pbr_sidecars_active(&self) -> bool {
        if self.in_aux_1x_pass() {
            return false;
        }
        self.active_lighting_view.is_some()
            || matches!(self.active_render_phase, ActiveRenderPhase::Prepass { .. })
    }

    /// Returns `true` if `draw_3d*` calls in the current render phase copy `Draw3DState::lights`
    /// per draw (`false` during `Prepass` and while a Clustered/ForwardHemi lighting view is
    /// active, except for `IS_SKY` draws outside `Prepass`).
    #[inline]
    #[must_use]
    pub fn uses_per_draw_lights(&self, is_sky: bool) -> bool {
        if !self.in_aux_1x_pass()
            && matches!(self.active_render_phase, ActiveRenderPhase::Prepass { .. })
        {
            return false;
        }
        self.active_lighting_view.is_none() || is_sky
    }

    /// Sets a single transient `F11` diagnostic visualization mode (fullscreen when non-`Off`).
    pub fn set_render_debug_view(&mut self, view: RenderDebugView) {
        self.render_debug_tiles = RenderDebugTiles::from_single(view);
    }

    /// Returns the primary active transient `F11` diagnostic visualization mode (`Off` when empty).
    #[must_use]
    pub const fn render_debug_view(&self) -> RenderDebugView {
        self.render_debug_tiles.primary_view()
    }

    /// Sets up to `4` simultaneous transient `F11` diagnostic visualization modes via bitmask
    /// (`1` = fullscreen, `2` = `2×1` split, `3..=4` = `2×2` grid).
    pub fn set_render_debug_mask(&mut self, mask: u32) {
        self.render_debug_tiles = RenderDebugTiles::from_mask(mask);
    }

    /// Returns the canonical sanitized `u32` bitmask of active diagnostic visualization modes.
    #[must_use]
    pub const fn render_debug_mask(&self) -> u32 {
        self.render_debug_tiles.mask
    }

    /// Returns the decoded [`RenderDebugTiles`] layout for active diagnostic modes.
    #[must_use]
    pub const fn render_debug_tiles(&self) -> RenderDebugTiles {
        self.render_debug_tiles
    }

    /// Begins a Clustered Forward+ lighting view (main world camera or rear-view mirror), staging
    /// global directional + frustum local lights and queuing an analytical `16×8×24` GPU compute
    /// cull pass that executes before the next `ScenePass` without breaking TBDR render passes.
    pub fn begin_clustered_view(&mut self, desc: &ClusteredViewDesc<'_>) {
        self.active_lighting_view = None;
        let Some(clamped_vp) = clamp_pixel_viewport(
            desc.pixel_viewport,
            self.targets.hdr_width,
            self.targets.hdr_height,
        ) else {
            return;
        };
        let dir_count = desc.directional_lights.len().min(MAX_SHADER_LIGHTS);
        let dir_lights = desc.directional_lights[..dir_count].to_vec();
        let local_lights = desc.local_lights.to_vec();
        let cluster_view_rect = [
            clamped_vp.rect.x as f32,
            clamped_vp.rect.y as f32,
            clamped_vp.rect.width as f32,
            clamped_vp.rect.height as f32,
        ];
        self.active_lighting_view = Some(ActiveLightingView::Clustered(ClusteredLightingState {
            view_matrix: desc.view_matrix,
            proj_matrix: desc.proj_matrix,
            clip_remap: clamped_vp.clip_remap,
            cluster_view_rect,
            near_z: desc.near_z,
            far_z: desc.far_z,
            sky_ambient: desc.sky_ambient,
            ground_ambient: desc.ground_ambient,
            hemi_up: desc.hemi_up,
            dir_lights,
            local_lights,
            dir_light_offset: 0,
            local_light_offset: 0,
            cluster_base_word: 0,
            staged: false,
        }));
    }

    /// Ends the active Clustered Forward+ lighting view, returning subsequent draws to Classic
    /// per-draw lighting unless another view is started.
    pub fn end_clustered_view(&mut self) {
        self.active_lighting_view = None;
    }

    /// Begins a `ForwardHemi` lighting view providing hemisphere ambient plus view-scoped
    /// directional (`<= 8`) and local (`<= 16`) lights without compute cluster culling
    /// (used for `CABINES.B3D` 3D cabin interior `Pass 5.5` in cab-local space).
    pub fn begin_forward_hemi_view(&mut self, desc: &ForwardHemiViewDesc<'_>) {
        self.active_lighting_view = None;
        let dir_count = desc.directional_lights.len().min(MAX_SHADER_LIGHTS);
        let local_count = desc.local_lights.len().min(16);
        self.active_lighting_view =
            Some(ActiveLightingView::ForwardHemi(ForwardHemiLightingState {
                sky_ambient: desc.sky_ambient,
                ground_ambient: desc.ground_ambient,
                hemi_up: desc.hemi_up,
                dir_lights: desc.directional_lights[..dir_count].to_vec(),
                local_lights: desc.local_lights[..local_count].to_vec(),
                dir_light_offset: 0,
                local_light_offset: 0,
                staged: false,
            }));
    }

    /// Ends the active `ForwardHemi` lighting view.
    pub fn end_forward_hemi_view(&mut self) {
        self.active_lighting_view = None;
    }

    /// Lazily stages the active Clustered / ForwardHemi lighting view into the current flush arena
    /// on the first non-sky, non-RHW 3D draw that uses it, avoiding orphaned compute dispatches
    /// and unnecessary 6 MiB cluster-buffer allocations on empty views or post-flush tails.
    fn ensure_active_lighting_view_staged(&mut self, is_rhw: bool, is_sky: bool) {
        if is_rhw || is_sky {
            return;
        }
        let needs_stage = match &self.active_lighting_view {
            Some(ActiveLightingView::Clustered(c)) => !c.staged,
            Some(ActiveLightingView::ForwardHemi(f)) => !f.staged,
            None => false,
        };
        if !needs_stage {
            return;
        }
        let Some(mut active) = self.active_lighting_view.take() else {
            return;
        };
        match &mut active {
            ActiveLightingView::Clustered(c) => {
                if self.clustered_view_slots >= MAX_CLUSTERED_VIEWS_PER_FLUSH {
                    self.flush();
                }
                let needed_bytes = ((c.dir_lights.len() + c.local_lights.len()) * GPU_LIGHT_WORDS
                    + self.cull_uniform_stride_words)
                    * 4;
                self.maybe_flush_for_staging(needed_bytes);
                self.stage_clustered_view_state(c);
                c.staged = true;
            }
            ActiveLightingView::ForwardHemi(f) => {
                let needed_bytes =
                    (f.dir_lights.len() + f.local_lights.len()) * GPU_LIGHT_WORDS * 4;
                self.maybe_flush_for_staging(needed_bytes);
                self.stage_forward_hemi_state(f);
                f.staged = true;
            }
        }
        self.active_lighting_view = Some(active);
    }

    fn stage_clustered_view_state(&mut self, state: &mut ClusteredLightingState) {
        let dir_offset = (self.staging.lights.len() / GPU_LIGHT_WORDS) as u32;
        for l in &state.dir_lights {
            push_gpu_light(l, &mut self.staging.lights);
        }
        let local_offset = (self.staging.lights.len() / GPU_LIGHT_WORDS) as u32;
        for l in &state.local_lights {
            push_gpu_light(l, &mut self.staging.lights);
        }
        let slot = self.clustered_view_slots;
        self.clustered_view_slots += 1;
        let cluster_base_word = (slot as u32) * CLUSTER_VIEW_WORDS;

        let cull_words = pack_cluster_cull_uniforms(
            &state.view_matrix,
            &state.proj_matrix,
            state.clip_remap,
            state.near_z,
            state.far_z,
            local_offset,
            state.local_lights.len() as u32,
            cluster_base_word,
        );
        let cull_uniform_offset = push_aligned_uniform(
            &mut self.staging.cull_uniforms,
            self.cull_uniform_stride_words,
            &cull_words,
        );
        state.dir_light_offset = dir_offset;
        state.local_light_offset = local_offset;
        state.cluster_base_word = cluster_base_word;
        self.pending_ops.push(PendingOp::CullClusteredView {
            cull_uniform_offset,
        });
    }

    fn stage_forward_hemi_state(&mut self, state: &mut ForwardHemiLightingState) {
        let dir_offset = (self.staging.lights.len() / GPU_LIGHT_WORDS) as u32;
        for l in &state.dir_lights {
            push_gpu_light(l, &mut self.staging.lights);
        }
        let local_offset = (self.staging.lights.len() / GPU_LIGHT_WORDS) as u32;
        for l in &state.local_lights {
            push_gpu_light(l, &mut self.staging.lights);
        }
        state.dir_light_offset = dir_offset;
        state.local_light_offset = local_offset;
    }

    /// Uploads the frame's `336`-byte Cascaded Shadow Map uniform block (`@group(0) @binding(3)`).
    ///
    /// Flushes first if `pending_ops` already contains `DrawScene` ops so earlier scene passes
    /// never read overwritten shadow matrices.
    pub fn set_csm_shadow_uniforms(&mut self, uniforms: &CsmShadowUniforms) {
        if self
            .pending_ops
            .iter()
            .any(|op| matches!(op, PendingOp::DrawScene { .. }))
        {
            self.flush_internal(false);
        }
        let packed = pack_shadow_uniforms(uniforms);
        self.queue
            .write_buffer(&self.shadow_ub, 0, bytemuck::cast_slice(&packed));
    }

    /// Uploads the frame's `1552`-byte Spotlight Shadow Atlas uniform block (`@group(0) @binding(7)`).
    ///
    /// Flushes first if `pending_ops` already contains `DrawScene` or final `ResolveHdrToLdr`
    /// (`discard_hdr = true`, which may render the `ShadowAtlas` debug corner preview) so earlier
    /// passes never read overwritten spotlight shadow metadata or matrices.
    pub fn set_spot_shadow_uniforms(&mut self, uniforms: &SpotShadowUniforms) {
        if self.pending_ops.iter().any(|op| {
            matches!(
                op,
                PendingOp::DrawScene { .. } | PendingOp::ResolveHdrToLdr { discard_hdr: true }
            )
        }) {
            self.flush_internal(false);
        }
        let packed = pack_spot_shadow_uniforms(uniforms);
        self.queue
            .write_buffer(&self.spot_shadow_ub, 0, bytemuck::cast_slice(&packed));
    }

    pub(super) fn end_active_shadow_pass(&mut self) {
        match self.active_shadow_pass.take() {
            Some(ActiveShadowPass::Csm(active)) if active.staged => {
                self.pending_ops.push(PendingOp::EndShadowCascade);
            }
            Some(ActiveShadowPass::Spot(active)) if active.staged => {
                self.pending_ops.push(PendingOp::EndSpotShadowTile);
            }
            _ => {}
        }
    }

    /// Opens depth-only shadow rendering for CSM cascade `layer` (`0..active_layers`).
    ///
    /// Clears the target layer to `1.0` on initial entry; if a mid-frame staging or bind-group
    /// flush occurs while the cascade is open, subsequent draws automatically resume the same
    /// layer with `LoadOp::Load` (`clear = false`) so earlier casters are never erased.
    pub fn begin_shadow_cascade(&mut self, layer: u8, light_view_proj: &[f32; 16]) {
        self.end_env_probe_face();
        self.end_side_mirror_pass();
        self.end_active_shadow_pass();
        if u32::from(layer) >= self.shadow_targets.active_layers() {
            return;
        }
        // Flush before opening the new cascade if staging is nearly full so `flush_internal`
        // never clears `needs_clear` on an unstaged cascade.
        let needed_bytes = self.shadow_pass_uniform_stride_words * 4;
        self.maybe_flush_for_staging(needed_bytes);
        self.active_shadow_pass = Some(ActiveShadowPass::Csm(ActiveShadowCascade {
            layer,
            light_view_proj: *light_view_proj,
            staged: false,
            needs_clear: true,
        }));
        // Stage immediately so even an empty cascade clears its depth layer to 1.0 cleanly.
        self.ensure_active_shadow_pass_staged();
    }

    /// Closes the currently open CSM shadow cascade pass (if any).
    pub fn end_shadow_cascade(&mut self) {
        if matches!(self.active_shadow_pass, Some(ActiveShadowPass::Csm(_))) {
            self.end_active_shadow_pass();
        }
    }

    /// Opens incremental depth-only shadow rendering for a dirty spotlight atlas tile.
    ///
    /// Multiple contiguous `begin_spot_shadow_tile` / `end_spot_shadow_tile` calls are coalesced
    /// into ONE `"ShadowSpot"` `RenderPass` with `LoadOp::Load` + scissored depth-clear quads per
    /// dirty tile so untouched cached static tiles remain intact.
    pub fn begin_spot_shadow_tile(
        &mut self,
        slot: u32,
        viewport: [u32; 4],
        light_view_proj: &[f32; 16],
    ) {
        self.end_env_probe_face();
        self.end_side_mirror_pass();
        self.end_active_shadow_pass();
        let layout = self.spot_shadow_targets.active_layout();
        if !layout.is_enabled()
            || (slot as usize) >= layout.max_slots
            || viewport[2] == 0
            || viewport[3] == 0
            || viewport[0].saturating_add(viewport[2]) > layout.width
            || viewport[1].saturating_add(viewport[3]) > layout.height
        {
            return;
        }
        // Flush before opening the new tile if staging is nearly full so `flush_internal`
        // never clears `needs_tile_clear` on an unstaged tile.
        let needed_bytes = self.shadow_pass_uniform_stride_words * 4;
        self.maybe_flush_for_staging(needed_bytes);
        self.active_shadow_pass = Some(ActiveShadowPass::Spot(ActiveSpotShadowTile {
            viewport,
            light_view_proj: *light_view_proj,
            staged: false,
            needs_tile_clear: true,
        }));
        // Stage immediately so even an empty dirty tile clears its depth rect to 1.0 cleanly.
        self.ensure_active_shadow_pass_staged();
    }

    /// Closes the currently open spotlight shadow atlas tile (if any).
    pub fn end_spot_shadow_tile(&mut self) {
        if matches!(self.active_shadow_pass, Some(ActiveShadowPass::Spot(_))) {
            self.end_active_shadow_pass();
        }
    }

    /// Opens `1×` `Rgba16Float` environment cubemap rendering for cube face `face` (`0..6`).
    ///
    /// While a face is open, `draw_3d` / `draw_3d_static` / `clear` route into the active
    /// cubemap face (mip 0) + `1×` scratch `Depth32Float`, forcing `REFLECTIONS_ON = false`,
    /// `SHADOW_MODE = 0`, `DEBUG_VIEW_ON = false`, and ignoring `draw_2d_quads*` calls.
    pub fn begin_env_probe_face(&mut self, face: u8, clear_color: [f32; 4]) {
        self.end_active_shadow_pass();
        self.end_env_probe_face();
        self.end_side_mirror_pass();
        if face >= 6 || self.env_probe_targets.active.is_none() {
            return;
        }
        let lin_hdr = |c: f32| {
            if !c.is_finite() || c <= 0.0 {
                0.0
            } else if c > 1.0 {
                c
            } else {
                crate::pixels::srgb_to_linear_f32(c)
            }
        };
        let linear_color = [
            lin_hdr(clear_color[0]),
            lin_hdr(clear_color[1]),
            lin_hdr(clear_color[2]),
            clear_color[3],
        ];
        // Flush before opening if staging is nearly full so `flush_internal` never clears
        // `needs_clear` on an unstaged face.
        let needed_bytes = self.frame_uniform_stride_words * 4;
        self.maybe_flush_for_staging(needed_bytes);
        self.active_env_probe_face = Some(ActiveEnvProbeFace {
            face,
            clear_color: linear_color,
            staged: false,
            needs_clear: true,
        });
        // Stage immediately so even an empty face clears cleanly to `clear_color`.
        self.ensure_active_env_probe_face_staged();
    }

    /// Closes the currently open environment cubemap face pass and unconditionally schedules
    /// render-pass mip chain generation (`1..mip_count`) for that face.
    pub fn end_env_probe_face(&mut self) {
        if let Some(active) = self.active_env_probe_face.take() {
            if active.staged {
                self.pending_ops.push(PendingOp::EndEnvProbeFace);
            }
            self.pending_ops
                .push(PendingOp::GenerateEnvProbeMips { face: active.face });
        }
    }

    /// Opens an offscreen `1×` `Rgba16Float` + `Depth32Float` 3D side-mirror RTT pass (`ForwardHemi`
    /// only — never `Clustered`) for `slot`, lazily allocating or resizing the slot's HDR, depth,
    /// and resolved `Rgba8UnormSrgb` [`TextureId`] targets to `(width, height)`.
    ///
    /// While open, `draw_3d*` / `clear` route into the mirror target without setting `hdr_dirty`,
    /// latching `primary_view_proj`, or splitting the main 4× MSAA `ScenePass`.
    pub fn begin_side_mirror_pass(
        &mut self,
        slot: SideMirrorSlot,
        width: u32,
        height: u32,
        clear_color: [f32; 4],
    ) {
        self.end_active_shadow_pass();
        self.end_env_probe_face();
        self.end_side_mirror_pass();
        self.end_active_render_phase();
        if width == 0 || height == 0 {
            return;
        }
        self.ensure_side_mirror_target(slot, width, height);
        let lin_hdr = |c: f32| {
            if !c.is_finite() || c <= 0.0 {
                0.0
            } else if c > 1.0 {
                c
            } else {
                crate::pixels::srgb_to_linear_f32(c)
            }
        };
        let linear_color = [
            lin_hdr(clear_color[0]),
            lin_hdr(clear_color[1]),
            lin_hdr(clear_color[2]),
            clear_color[3],
        ];
        let needed_bytes = self.frame_uniform_stride_words * 4;
        self.maybe_flush_for_staging(needed_bytes);
        self.active_side_mirror = Some(ActiveSideMirror {
            slot,
            clear_color: linear_color,
            staged: false,
            needs_clear: true,
        });
        self.ensure_active_side_mirror_staged();
    }

    /// Closes the currently open 3D side-mirror pass and resolves its `Rgba16Float` HDR target
    /// into the slot's `Rgba8UnormSrgb` [`TextureId`] (`ResolveLinearOnly` + hardware sRGB encode).
    pub fn end_side_mirror_pass(&mut self) {
        if let Some(active) = self.active_side_mirror.take() {
            if active.staged {
                self.pending_ops.push(PendingOp::EndSideMirror);
            }
            if let Some(tex_id) = self.side_mirror_texture_id(active.slot) {
                self.mark_texture_used_in_epoch(tex_id);
            }
            self.pending_ops
                .push(PendingOp::ResolveSideMirror { slot: active.slot });
        }
    }

    pub(super) fn end_active_render_phase(&mut self) {
        match self.active_render_phase {
            ActiveRenderPhase::Scene => {}
            ActiveRenderPhase::Prepass { .. } => self.end_prepass(),
            ActiveRenderPhase::PostSsr1x { .. } => self.end_post_ssr_scene_pass(),
            ActiveRenderPhase::CabMsaa { .. } => self.end_cab_msaa_pass(),
        }
    }

    fn ensure_active_render_phase_staged(&mut self) {
        match &mut self.active_render_phase {
            ActiveRenderPhase::Scene => {}
            ActiveRenderPhase::Prepass {
                staged,
                needs_clear,
            } => {
                if *staged {
                    return;
                }
                let clear = *needs_clear;
                *staged = true;
                *needs_clear = false;
                self.pending_ops.push(PendingOp::BeginPrepass { clear });
            }
            ActiveRenderPhase::PostSsr1x { staged } => {
                if *staged {
                    return;
                }
                *staged = true;
                self.pending_ops.push(PendingOp::BeginPostSsr1x);
            }
            ActiveRenderPhase::CabMsaa {
                staged,
                needs_clear,
            } => {
                if *staged {
                    return;
                }
                let clear = *needs_clear;
                *staged = true;
                *needs_clear = false;
                self.pending_ops.push(PendingOp::BeginCabMsaa { clear });
            }
        }
    }

    /// Opens the optional Desktop Depth + Compact Normal/Roughness Prepass (`Pass 3`).
    ///
    /// Returns `false` on Android or when neither Desktop SSR nor Desktop GTAO is enabled,
    /// leaving callers on the single-pass TBDR path with zero Prepass/AO/SSR allocations.
    pub fn begin_prepass(&mut self) -> bool {
        if !self.effective_prepass_active() {
            return false;
        }
        self.end_active_shadow_pass();
        self.end_env_probe_face();
        self.end_side_mirror_pass();
        self.end_active_render_phase();
        self.sync_desktop_and_post_targets();
        if self.targets.prepass.is_none() {
            return false;
        }
        let needed_bytes = self.frame_uniform_stride_words * 4;
        self.maybe_flush_for_staging(needed_bytes);
        self.prepass_ready_this_frame = false;
        self.ao_ready_this_frame = false;
        self.curr_ssr_fog_params = [0.0; 4];
        self.curr_ssr_fog_from_wet = false;
        self.active_render_phase = ActiveRenderPhase::Prepass {
            staged: false,
            needs_clear: true,
        };
        self.ensure_active_render_phase_staged();
        true
    }

    /// Closes Pass 3 Prepass, resolving `normal_rough_msaa -> normal_rough_1x` (if `msaa > 1`),
    /// queuing Pass 3.5 `"DepthResolve"` when `msaa_samples > 1`, executing Pass 4 `"GTAO"` +
    /// separable bilateral blur when Desktop GTAO is enabled, and arming `prepass_ready_this_frame`
    /// (and `ao_ready_this_frame`) for Pass 5 shading.
    pub fn end_prepass(&mut self) {
        let ActiveRenderPhase::Prepass {
            staged,
            needs_clear,
        } = self.active_render_phase
        else {
            return;
        };
        self.active_render_phase = ActiveRenderPhase::Scene;
        if staged {
            self.pending_ops.push(PendingOp::EndPrepass);
        } else if !needs_clear && self.targets.msaa_samples > 1 {
            // A mid-frame flush closed the open MSAA Prepass with `resolve_target: None` and no
            // further draws entered before `end_prepass()`: issue a resume+resolve pass so
            // `normal_rough_msaa` still resolves cleanly into `normal_rough_1x`.
            self.pending_ops
                .push(PendingOp::BeginPrepass { clear: false });
            self.pending_ops.push(PendingOp::EndPrepass);
        }
        if self.targets.msaa_samples > 1 {
            self.pending_ops.push(PendingOp::DepthResolve);
        }
        if self.effective_ao_active() {
            if self
                .pending_ops
                .iter()
                .any(|op| matches!(op, PendingOp::ExecuteGtao))
            {
                self.flush_internal(false);
            }
            if let Some(ao) = &self.targets.ao {
                let packed = pack_gtao_uniforms(
                    &self.curr_view,
                    &self.curr_proj_rev,
                    self.targets.hdr_width,
                    self.targets.hdr_height,
                    ao.ao_width,
                    ao.ao_height,
                );
                self.queue
                    .write_buffer(&self.gtao_ub, 0, bytemuck::cast_slice(&packed));
                self.pending_ops.push(PendingOp::ExecuteGtao);
                self.ao_ready_this_frame = true;
            }
        }
        self.prepass_ready_this_frame = true;
    }

    /// Executes Pass 6 Screen-Space Reflections (`ssr.wgsl` + hazard-free `ssr_composite.wgsl`
    /// onto `scene_hdr`) and clears `prepass_ready_this_frame`/`ao_ready_this_frame` so Pass 7/8
    /// run normal shading.
    pub fn execute_ssr_pass(&mut self) {
        self.prepass_ready_this_frame = false;
        self.ao_ready_this_frame = false;
        if !self.effective_ssr_active() {
            return;
        }
        self.end_active_shadow_pass();
        self.end_env_probe_face();
        self.end_side_mirror_pass();
        self.end_active_render_phase();
        if self.targets.ssr.is_none() {
            return;
        }
        if self
            .pending_ops
            .iter()
            .any(|op| matches!(op, PendingOp::ExecuteSsr { .. }))
        {
            self.flush_internal(false);
        }
        let dx = self.curr_cam_world_pos[0] - self.prev_cam_world_pos[0];
        let dy = self.curr_cam_world_pos[1] - self.prev_cam_world_pos[1];
        let dz = self.curr_cam_world_pos[2] - self.prev_cam_world_pos[2];
        let dist_sq = dx * dx + dy * dy + dz * dz;
        let fwd_dot = self.curr_cam_fwd[0] * self.prev_cam_fwd[0]
            + self.curr_cam_fwd[1] * self.prev_cam_fwd[1]
            + self.curr_cam_fwd[2] * self.prev_cam_fwd[2];
        let camera_cut = !self.has_prev_camera_pose || dist_sq > (15.0 * 15.0) || fwd_dot < 0.7;

        let needs_ssr_ray = self.render_debug_tiles.any_normal_ssr_tile()
            || self
                .render_debug_tiles
                .contains(RenderDebugView::SSRConfidence);
        let run_raymarch = self.surface_wetness > 0.001 && needs_ssr_ray;
        let run_composite = run_raymarch
            || self.render_debug_tiles.contains(RenderDebugView::Normals)
            || self
                .render_debug_tiles
                .contains(RenderDebugView::SSRConfidence);

        let Some(ssr) = self.targets.ssr.as_mut() else {
            return;
        };
        let (curr_idx, history_valid, max_steps) = if run_raymarch {
            let valid = ssr.ssr_history_valid && !camera_cut;
            ssr.ssr_curr_index ^= 1;
            ssr.ssr_history_valid = true;
            let steps = if ssr.scale_divisor <= 1 { 32 } else { 24 };
            (ssr.ssr_curr_index, valid, steps)
        } else {
            ssr.ssr_history_valid = false;
            (ssr.ssr_curr_index, false, 0)
        };
        if run_raymarch || run_composite {
            let ssr_debug_tiles = [
                self.render_debug_tiles.count,
                self.render_debug_tiles.packed_views(),
                u32::from(self.dev_pass_bypass.ssr_only),
                0,
            ];
            let packed = pack_ssr_uniforms(&SsrUniformParams {
                view: self.curr_view,
                proj_rev: self.curr_proj_rev,
                prev_view_proj: self.prev_view_proj,
                cam_world_pos: self.curr_cam_world_pos,
                env_mip_max: self.env_probe_targets.env_mip_max(),
                time_secs: self.frame_time_secs,
                wetness: self.surface_wetness,
                rain_intensity: self.rain_intensity,
                history_valid,
                full_width: self.targets.hdr_width,
                full_height: self.targets.hdr_height,
                ssr_width: ssr.ssr_width,
                ssr_height: ssr.ssr_height,
                scale_divisor: ssr.scale_divisor,
                max_steps,
                debug_view: self.render_debug_tiles.primary_view(),
                frame_index: self.frame_index,
                fog_params: self.curr_ssr_fog_params,
                atmospheric_fog: self.atmospheric_fog_enabled,
                debug_tiles: ssr_debug_tiles,
            });
            self.queue
                .write_buffer(&self.ssr_ub, 0, bytemuck::cast_slice(&packed));
        }
        self.pending_ops.push(PendingOp::ExecuteSsr {
            ssr_index: curr_idx as u8,
            run_raymarch,
            run_composite,
        });
        if run_composite {
            self.hdr_dirty = true;
        }
    }

    /// Opens a `1×` HDR scene pass (`PostSsr1x`: `scene_hdr` + `scene_depth_1x`/`scene_depth`)
    /// for Pass 7 transparents, `Pass 5.25b` side mirrors & 2D bezels, and trailing `Pass 6`
    /// top rear-view mirror. Binds real `frame_bg` and uses `1×` scene/clear/`ui_2d_hdr_1x` PSOs.
    pub fn begin_post_ssr_scene_pass(&mut self) {
        self.prepass_ready_this_frame = false;
        self.ao_ready_this_frame = false;
        self.end_active_shadow_pass();
        self.end_env_probe_face();
        self.end_side_mirror_pass();
        self.end_active_render_phase();
        let needed_bytes = self.frame_uniform_stride_words * 4;
        self.maybe_flush_for_staging(needed_bytes);
        self.active_render_phase = ActiveRenderPhase::PostSsr1x { staged: false };
        self.ensure_active_render_phase_staged();
    }

    /// Closes the currently open `PostSsr1x` `1×` HDR scene pass.
    pub fn end_post_ssr_scene_pass(&mut self) {
        let ActiveRenderPhase::PostSsr1x { staged } = self.active_render_phase else {
            return;
        };
        self.active_render_phase = ActiveRenderPhase::Scene;
        if staged {
            self.pending_ops.push(PendingOp::EndPostSsr1x);
        }
    }

    /// Opens MSAA-preserving 3D cabin rendering (`CabMsaa`: `scene_hdr_msaa` -> `cab_1x` + MSAA
    /// `scene_depth`, `alpha_to_coverage = false`). Returns `false` at `1×` MSAA or when SSR
    /// `cab_1x` is not allocated, preserving the caller's active render phase without forcing an
    /// MSAA re-seed.
    pub fn begin_cab_msaa_pass(&mut self) -> bool {
        self.prepass_ready_this_frame = false;
        self.ao_ready_this_frame = false;
        if self.targets.msaa_samples <= 1
            || self
                .targets
                .ssr
                .as_ref()
                .and_then(|s| s.cab_1x.as_ref())
                .is_none()
        {
            return false;
        }
        self.end_active_shadow_pass();
        self.end_env_probe_face();
        self.end_side_mirror_pass();
        self.end_active_render_phase();
        let needed_bytes = self.frame_uniform_stride_words * 4;
        self.maybe_flush_for_staging(needed_bytes);
        self.active_render_phase = ActiveRenderPhase::CabMsaa {
            staged: false,
            needs_clear: true,
        };
        self.ensure_active_render_phase_staged();
        true
    }

    /// Closes `CabMsaa`, resolving `scene_hdr_msaa -> cab_1x` with `StoreOp::Discard` and
    /// premultiplied-alpha compositing `cab_1x` onto `scene_hdr`.
    pub fn end_cab_msaa_pass(&mut self) {
        let ActiveRenderPhase::CabMsaa {
            staged,
            needs_clear,
        } = self.active_render_phase
        else {
            return;
        };
        self.active_render_phase = ActiveRenderPhase::Scene;
        if staged {
            self.pending_ops.push(PendingOp::EndCabMsaa);
            self.hdr_dirty = true;
        } else if !needs_clear {
            // A mid-frame flush closed the open MSAA Cab pass with `resolve_target: None` and no
            // further draws entered before `end_cab_msaa_pass()`: resume and resolve into `cab_1x`
            // so `CabComposite` still composites the 3D cabin over `scene_hdr`.
            self.pending_ops
                .push(PendingOp::BeginCabMsaa { clear: false });
            self.pending_ops.push(PendingOp::EndCabMsaa);
            self.hdr_dirty = true;
        }
    }

    /// Ensures the active `EnvProbe` face begin op is staged in the current flush arena.
    /// Call strictly AFTER `maybe_flush_for_staging`, `ensure_tex_bind_group`, and
    /// `ensure_active_lighting_view_staged` so mid-frame flushes resume with `LoadOp::Load`.
    fn ensure_active_env_probe_face_staged(&mut self) {
        if let Some(active) = &mut self.active_env_probe_face {
            if active.staged {
                return;
            }
            let face = active.face;
            let clear = active.needs_clear;
            let clear_color = active.clear_color;
            active.staged = true;
            active.needs_clear = false;
            self.pending_ops.push(PendingOp::BeginEnvProbeFace {
                face,
                clear,
                clear_color,
            });
        }
    }

    fn ensure_active_side_mirror_staged(&mut self) {
        if let Some(active) = &mut self.active_side_mirror {
            if active.staged {
                return;
            }
            let slot = active.slot;
            let clear = active.needs_clear;
            let clear_color = active.clear_color;
            active.staged = true;
            active.needs_clear = false;
            self.pending_ops.push(PendingOp::BeginSideMirror {
                slot,
                clear,
                clear_color,
            });
        }
    }

    /// Ensures the active CSM cascade or spotlight tile's begin op and `ShadowPassUniforms` are
    /// staged in the current flush arena. Call strictly AFTER both `maybe_flush_for_staging` and
    /// `ensure_tex_bind_group` so mid-frame flushes resume without re-clearing earlier casters.
    fn ensure_active_shadow_pass_staged(&mut self) {
        match &mut self.active_shadow_pass {
            Some(ActiveShadowPass::Csm(active)) => {
                if active.staged {
                    return;
                }
                let layer = active.layer;
                let clear = active.needs_clear;
                let clamp_near_in_vs = !self.adapter_info.supports_depth_clip_control;
                let words = pack_shadow_pass_uniforms(
                    &active.light_view_proj,
                    15.0 / 255.0,
                    clamp_near_in_vs,
                );
                let pass_ub_off = push_aligned_uniform(
                    &mut self.staging.shadow_pass_uniforms,
                    self.shadow_pass_uniform_stride_words,
                    &words,
                );
                active.staged = true;
                active.needs_clear = false;
                self.pending_ops.push(PendingOp::BeginShadowCascade {
                    layer,
                    clear,
                    pass_ub_off,
                });
            }
            Some(ActiveShadowPass::Spot(active)) => {
                if active.staged {
                    return;
                }
                let viewport = active.viewport;
                let clear_tile = active.needs_tile_clear;
                // Perspective spot shadows MUST clip near plane cleanly (`clamp_near_in_vs = false`).
                let words = pack_shadow_pass_uniforms(&active.light_view_proj, 15.0 / 255.0, false);
                let pass_ub_off = push_aligned_uniform(
                    &mut self.staging.shadow_pass_uniforms,
                    self.shadow_pass_uniform_stride_words,
                    &words,
                );
                active.staged = true;
                active.needs_tile_clear = false;
                self.pending_ops.push(PendingOp::BeginSpotShadowTile {
                    viewport,
                    clear_tile,
                    pass_ub_off,
                });
            }
            None => {}
        }
    }

    fn resolve_shadow_cutout_bg(
        &mut self,
        desc: &ShadowDrawDesc,
    ) -> (bool, Option<TexBindGroupKey>) {
        let Some(tex_id) = desc.cutout_texture else {
            return (false, None);
        };
        let (target, ok, _, has_mipmaps) = self.resolve_stage_texture(tex_id);
        if !ok {
            return (false, None);
        }
        let s0_key = SamplerKey::new(
            true,
            true,
            has_mipmaps,
            has_mipmaps,
            desc.address_u,
            desc.address_v,
            has_mipmaps,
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
        let key = TexBindGroupKey::basic(target, s0_key, TexBindTarget::White, s1_key);
        self.ensure_tex_bind_group(key);
        (true, Some(key))
    }

    /// Submits dynamic 3D triangle geometry into the currently open CSM shadow cascade.
    pub fn draw_shadow_3d(
        &mut self,
        desc: &ShadowDrawDesc,
        vertices: &[Vertex3D],
        indices: Option<&[u32]>,
    ) {
        if self.active_shadow_pass.is_none() || vertices.len() < 3 {
            return;
        }
        let tri_indices: Option<Vec<u32>> = match desc.primitive {
            PrimitiveType::TriangleList => indices.map(|ix| ix.to_vec()),
            PrimitiveType::TriangleStrip => {
                let mut out = Vec::new();
                if let Some(ix) = indices {
                    if ix.len() < 3 {
                        return;
                    }
                    out.reserve((ix.len() - 2) * 3);
                    for i in 0..(ix.len() - 2) {
                        if (i & 1) == 0 {
                            out.extend_from_slice(&[ix[i], ix[i + 1], ix[i + 2]]);
                        } else {
                            out.extend_from_slice(&[ix[i + 1], ix[i], ix[i + 2]]);
                        }
                    }
                } else {
                    out.reserve((vertices.len() - 2) * 3);
                    for i in 0..(vertices.len() - 2) {
                        let a = i as u32;
                        if (i & 1) == 0 {
                            out.extend_from_slice(&[a, a + 1, a + 2]);
                        } else {
                            out.extend_from_slice(&[a + 1, a, a + 2]);
                        }
                    }
                }
                Some(out)
            }
            PrimitiveType::TriangleFan => {
                let mut fan = Vec::new();
                match indices {
                    Some(ix) => {
                        if triangulate_fan_indexed(ix, vertices.len(), 0, &mut fan).is_none() {
                            return;
                        }
                    }
                    None => {
                        triangulate_fan_non_indexed(vertices.len(), 0, &mut fan);
                    }
                }
                if fan.len() < 3 {
                    return;
                }
                Some(fan)
            }
            PrimitiveType::PointList | PrimitiveType::LineList | PrimitiveType::LineStrip => {
                return;
            }
        };
        let idx_count = tri_indices.as_ref().map_or(0, Vec::len);
        if tri_indices.is_some() && idx_count < 3 {
            return;
        }

        let obj_bytes = OBJECT_INSTANCE_WORDS * 4;
        let needed_bytes =
            (vertices.len() * VERTEX_3D_WORDS + idx_count + self.shadow_pass_uniform_stride_words)
                * 4
                + obj_bytes;
        self.maybe_flush_for_staging_with_objects(needed_bytes, obj_bytes);
        let (cutout, tex_bg_key) = self.resolve_shadow_cutout_bg(desc);
        // Strictly AFTER both `maybe_flush_for_staging_with_objects` and `ensure_tex_bind_group`.
        self.ensure_active_shadow_pass_staged();
        if cutout && let Some(tex_id) = desc.cutout_texture {
            self.mark_texture_used_in_epoch(tex_id);
        }

        let object_index = (self.staging.objects.len() / OBJECT_INSTANCE_WORDS) as u32;
        push_object_instance(
            &desc.world_matrix,
            [1.0, 1.0, 1.0, 1.0],
            0,
            0,
            0,
            &mut self.staging.objects,
        );
        let first_vertex = (self.staging.scene_verts.len() / VERTEX_3D_WORDS) as u32;
        push_vertex_3d(vertices, &mut self.staging.scene_verts);
        let index_range = if let Some(ix) = tri_indices {
            let first_idx = self.staging.scene_indices.len() as u32;
            let count = (ix.len() / 3 * 3) as u32;
            for &raw_i in &ix[..count as usize] {
                self.staging
                    .scene_indices
                    .push(first_vertex.saturating_add(raw_i));
            }
            Some((first_idx, count))
        } else {
            None
        };
        let vertex_count = (vertices.len() / 3 * 3) as u32;
        self.pending_ops.push(PendingOp::DrawShadow {
            cutout,
            cull_cw: matches!(desc.cull_mode, CullMode::Cw),
            tex_bg_key,
            object_index,
            instance_count: 1,
            geometry: DrawGeometrySource::Staging {
                first_vertex,
                vertex_count,
                index_range,
            },
        });
    }

    /// Submits a GPU-resident static slab slice into the currently open CSM or spotlight shadow
    /// pass (single-instance wrapper over [`Self::draw_shadow_3d_static_instanced`]).
    pub fn draw_shadow_3d_static(
        &mut self,
        desc: &ShadowDrawDesc,
        buffer: StaticBufferId,
        first_index: u32,
        index_count: u32,
    ) -> Result<(), RenderError> {
        self.draw_shadow_3d_static_instanced(
            desc,
            buffer,
            first_index,
            index_count,
            &[desc.world_matrix],
        )
    }

    /// Submits multiple hardware-instanced copies of a GPU-resident static slab slice into the
    /// currently open CSM or spotlight shadow pass, chunking safely across staging flushes.
    pub fn draw_shadow_3d_static_instanced(
        &mut self,
        desc: &ShadowDrawDesc,
        buffer: StaticBufferId,
        first_index: u32,
        index_count: u32,
        world_matrices: &[[f32; 16]],
    ) -> Result<(), RenderError> {
        if self.active_shadow_pass.is_none() || world_matrices.is_empty() {
            return Ok(());
        }
        if !matches!(desc.primitive, PrimitiveType::TriangleList) {
            return Err(RenderError::InvalidInput(
                "draw_shadow_3d_static requires TriangleList topology".into(),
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
        if total_indices.0 == 0 || index_count < 3 {
            return Ok(());
        }

        let max_obj_bytes = self.max_objects_staging_bytes();
        let max_instances_per_chunk = (max_obj_bytes / (OBJECT_INSTANCE_WORDS * 4)).max(1);
        let cull_cw = matches!(desc.cull_mode, CullMode::Cw);
        for chunk in world_matrices.chunks(max_instances_per_chunk) {
            let obj_bytes = chunk.len() * OBJECT_INSTANCE_WORDS * 4;
            let needed_bytes = obj_bytes + self.shadow_pass_uniform_stride_words * 4;
            self.maybe_flush_for_staging_with_objects(needed_bytes, obj_bytes);
            let (cutout, tex_bg_key) = self.resolve_shadow_cutout_bg(desc);
            // Strictly AFTER both `maybe_flush_for_staging_with_objects` and `ensure_tex_bind_group`.
            self.ensure_active_shadow_pass_staged();
            if cutout && let Some(tex_id) = desc.cutout_texture {
                self.mark_texture_used_in_epoch(tex_id);
            }
            if let Some(slot) = self.static_buffers.get_mut(slot_idx)
                && slot.generation == generation
                && let Some(entry) = slot.entry.as_mut()
            {
                entry.used_in_epoch = self.submit_epoch;
            }

            let object_index = (self.staging.objects.len() / OBJECT_INSTANCE_WORDS) as u32;
            self.staging
                .objects
                .reserve(chunk.len() * OBJECT_INSTANCE_WORDS);
            for world in chunk {
                push_object_instance(
                    world,
                    [1.0, 1.0, 1.0, 1.0],
                    0,
                    0,
                    0,
                    &mut self.staging.objects,
                );
            }
            self.pending_ops.push(PendingOp::DrawShadow {
                cutout,
                cull_cw,
                tex_bg_key,
                object_index,
                instance_count: chunk.len() as u32,
                geometry: DrawGeometrySource::Static {
                    buffer,
                    first_index,
                    index_count,
                },
            });
        }
        Ok(())
    }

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
        // Linearize sRGB clear colors in `[0, 1]` for linear `scene_hdr` (`Rgba16Float`),
        // preserving explicit HDR linear values `> 1.0` and linear alpha.
        let lin_hdr = |c: f32| {
            if !c.is_finite() || c <= 0.0 {
                0.0
            } else if c > 1.0 {
                c
            } else {
                crate::pixels::srgb_to_linear_f32(c)
            }
        };
        let linear_color = [
            lin_hdr(color[0]),
            lin_hdr(color[1]),
            lin_hdr(color[2]),
            color[3],
        ];

        if let Some((aux_w, aux_h)) = self.active_aux_1x_dims() {
            if aux_w == 0 || aux_h == 0 {
                return;
            }
            let clamped = match rect {
                None => ScissorRect {
                    x: 0,
                    y: 0,
                    width: aux_w,
                    height: aux_h,
                },
                Some(r) => match clamp_scissor_rect(r, aux_w, aux_h) {
                    Some(c) => c,
                    None => return,
                },
            };
            self.maybe_flush_for_staging(self.small_uniform_stride_words * 4);
            if self.active_env_probe_face.is_some() {
                self.ensure_active_env_probe_face_staged();
            } else {
                self.ensure_active_side_mirror_staged();
            }
            let uniform_offset = self.push_clear_uniform(linear_color, z);
            self.pending_ops.push(PendingOp::ClearEnvProbe {
                flags,
                scissor: clamped,
                uniform_offset,
            });
            return;
        }

        if matches!(self.active_render_phase, ActiveRenderPhase::Prepass { .. }) {
            return;
        }

        let clamped = match rect {
            None => ScissorRect {
                x: 0,
                y: 0,
                width: self.targets.hdr_width,
                height: self.targets.hdr_height,
            },
            Some(r) => {
                match clamp_scissor_rect(r, self.targets.hdr_width, self.targets.hdr_height) {
                    Some(c) => c,
                    None => return,
                }
            }
        };

        if matches!(
            self.active_render_phase,
            ActiveRenderPhase::PostSsr1x { .. }
        ) {
            self.maybe_flush_for_staging(self.small_uniform_stride_words * 4);
            self.ensure_active_render_phase_staged();
            let post_color = if self.magenta_clear_mode && flags.color {
                [1.0, 0.0, 1.0, 1.0]
            } else {
                linear_color
            };
            let uniform_offset = self.push_clear_uniform(post_color, z);
            self.pending_ops.push(PendingOp::ClearPostSsr1x {
                flags,
                scissor: clamped,
                uniform_offset,
            });
            if flags.color {
                self.hdr_dirty = true;
            }
            return;
        }

        if matches!(self.active_render_phase, ActiveRenderPhase::CabMsaa { .. }) {
            self.maybe_flush_for_staging(self.small_uniform_stride_words * 4);
            self.ensure_active_render_phase_staged();
            let uniform_offset = self.push_clear_uniform(linear_color, z);
            self.pending_ops.push(PendingOp::ClearCabMsaa {
                flags,
                scissor: clamped,
                uniform_offset,
            });
            return;
        }

        let is_full = clamped.x == 0
            && clamped.y == 0
            && clamped.width == self.targets.hdr_width
            && clamped.height == self.targets.hdr_height;

        if is_full && flags.depth {
            self.prepass_ready_this_frame = false;
            self.ao_ready_this_frame = false;
        }

        let main_color = if self.magenta_clear_mode && flags.color {
            [1.0, 0.0, 1.0, 1.0]
        } else {
            linear_color
        };

        // Route full-frame depth-only clears through the in-pass `clear_depth_pipeline` quad so
        // mid-frame clears (sky -> world, world -> 3D cab) stay inside one render pass instead of
        // splitting TBDR passes with `LoadOp::Load` (color) + `LoadOp::Clear` (depth).
        if is_full && flags.color {
            self.pending_ops.push(PendingOp::ClearFull {
                flags,
                color: main_color,
                depth: z,
            });
        } else {
            self.maybe_flush_for_staging(self.small_uniform_stride_words * 4);
            let uniform_offset = self.push_clear_uniform(main_color, z);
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
        self.end_active_render_phase();
        self.prepass_ready_this_frame = false;
        self.ao_ready_this_frame = false;
        if !self.hdr_dirty {
            return;
        }
        self.pending_ops
            .push(PendingOp::ResolveHdrToLdr { discard_hdr: true });
        self.hdr_dirty = false;
    }

    /// Internal helper to auto-resolve `scene_hdr` → `scene_ldr` before LDR consumers.
    pub(super) fn auto_resolve_hdr_if_dirty(&mut self, discard_hdr: bool) {
        self.end_active_render_phase();
        self.prepass_ready_this_frame = false;
        self.ao_ready_this_frame = false;
        if self.hdr_dirty {
            self.pending_ops
                .push(PendingOp::ResolveHdrToLdr { discard_hdr });
            self.hdr_dirty = false;
        }
    }

    /// Clears single-sample `scene_ldr` (`Rgba8Unorm`) directly to `color` without touching
    /// `scene_hdr` or `scene_depth`, routing subsequent 2D draws onto `scene_ldr`.
    pub fn clear_ldr(&mut self, color: [f32; 4]) {
        let eff_color = if self.magenta_clear_mode {
            [1.0, 0.0, 1.0, 1.0]
        } else {
            color
        };
        self.pending_ops
            .push(PendingOp::ClearLdr { color: eff_color });
        self.hdr_dirty = false;
    }

    /// Shared prepass pipeline/bind-group/uniform packing for `draw_3d*` and `draw_3d_static*`
    /// while `ActiveRenderPhase::Prepass` is active. Returns `None` for any draw excluded by the
    /// strictly non-blended Z-writer rule (`!z_write_enable || blend_enable || is_rhw || is_sky`).
    fn prepare_prepass_draw_instanced(
        &mut self,
        state: &Draw3DState,
        clip_remap: [f32; 4],
        is_indexed: bool,
        instances: &[InstanceTransform],
    ) -> Option<(PrepassPipelineKey, TexBindGroupKey, u32, u32, u32)> {
        let is_sky = (state.semantic_material.flags & SurfaceFlags::IS_SKY) != 0;
        if state.is_rhw || is_sky {
            return None;
        }
        let base_key = ScenePipelineKey::from_draw_state(
            state,
            is_indexed,
            self.adapter_info.supports_wireframe,
            self.targets.msaa_samples,
        );
        if !base_key.z_write_enable || base_key.blend_enable {
            return None;
        }

        let s0_active = state.stages[0].color_op > 1;
        let allow_aniso = !self.adapter_info.is_software;
        let (t0_target, has_tex0, tex0_mips, tex0_keyed) = if s0_active {
            self.resolve_stage_texture(state.stages[0].texture)
        } else {
            (TexBindTarget::White, false, false, false)
        };
        let s0 = &state.stages[0];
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
            false,
            false,
            false,
            false,
            TexAddress::Clamp,
            TexAddress::Clamp,
            false,
        );
        let (pbr_n_target, has_pbr_n) = if (state.pbr_maps.mask & PBR_MAP_NORMAL) != 0 && s0_active
        {
            let (tgt, ok, _, _) = self.resolve_stage_texture(state.pbr_maps.normal);
            if ok {
                (tgt, true)
            } else {
                (TexBindTarget::FlatNormal, false)
            }
        } else {
            (TexBindTarget::FlatNormal, false)
        };
        let (pbr_rm_target, has_pbr_rm) =
            if (state.pbr_maps.mask & PBR_MAP_ROUGHNESS) != 0 && s0_active {
                let (tgt, ok, _, _) = self.resolve_stage_texture(state.pbr_maps.roughness_metallic);
                if ok {
                    (tgt, true)
                } else {
                    (TexBindTarget::White, false)
                }
            } else {
                (TexBindTarget::White, false)
            };
        let prepass_pbr_mask: u8 = (if has_pbr_n { PBR_MAP_NORMAL } else { 0 })
            | (if has_pbr_rm { PBR_MAP_ROUGHNESS } else { 0 });
        let tex_bg_key = TexBindGroupKey {
            t0: t0_target,
            s0: s0_key,
            t1: TexBindTarget::White,
            s1: s1_key,
            t_pbr_normal: pbr_n_target,
            t_pbr_rm: pbr_rm_target,
            t_pbr_emissive: TexBindTarget::Black,
        };
        self.ensure_tex_bind_group(tex_bg_key);
        self.ensure_active_render_phase_staged();
        if s0_active {
            self.mark_texture_used_in_epoch(state.stages[0].texture);
        }
        if has_pbr_n {
            self.mark_texture_used_in_epoch(state.pbr_maps.normal);
        }
        if has_pbr_rm {
            self.mark_texture_used_in_epoch(state.pbr_maps.roughness_metallic);
        }

        let mut lighting_pack = FrameLightingPack::classic(RenderDebugView::Off);
        lighting_pack.time_secs = self.frame_time_secs;
        lighting_pack.wetness = self.surface_wetness;
        lighting_pack.rain_intensity = self.rain_intensity;
        lighting_pack.env_mip_max = self.env_probe_targets.env_mip_max();
        lighting_pack.reflection_flags = self.reflection_quality.shader_flags();

        let (packed_frame, view_proj) = PackedFrameUniforms::from_draw_3d(
            state,
            clip_remap,
            &self.prev_view_proj,
            self.frame_index,
            &lighting_pack,
        );
        if !self.primary_view_proj_latched {
            self.curr_view = state.view_matrix;
            self.curr_proj_rev = reverse_z_proj_matrix(&state.proj_matrix);
            self.curr_view_proj = view_proj;
            self.curr_cam_world_pos = camera_world_pos_from_view(&state.view_matrix);
            self.curr_cam_fwd = camera_fwd_from_view(&state.view_matrix);
            self.primary_view_proj_latched = true;
        }
        let frame_uniform_offset = if let Some((last_frame, last_off)) = &self.last_frame_uniform
            && *last_frame == packed_frame
        {
            *last_off
        } else {
            let off = push_aligned_uniform(
                &mut self.staging.frame_uniforms,
                self.frame_uniform_stride_words,
                &packed_frame.words,
            );
            self.last_frame_uniform = Some((packed_frame, off));
            off
        };

        let object_index = (self.staging.objects.len() / OBJECT_INSTANCE_WORDS) as u32;
        self.staging
            .objects
            .reserve(instances.len() * OBJECT_INSTANCE_WORDS);
        for inst in instances {
            push_object_instance(
                &inst.world_matrix,
                inst.tint_rgba,
                0,
                0,
                state.semantic_material.flags,
                &mut self.staging.objects,
            );
        }

        let packed_mat = PackedMaterialUniforms::from_draw_3d(
            state,
            has_tex0,
            false,
            tex0_keyed,
            base_key.alpha_to_coverage,
            prepass_pbr_mask,
        );
        let prepass_key = PrepassPipelineKey::from_scene_key(base_key.with_shader_spec(
            packed_mat.may_discard(),
            0,
            false,
            false,
            false,
            prepass_pbr_mask != 0,
        ));
        self.ensure_prepass_pipeline(prepass_key);
        let mat_uniform_offset = if let Some((last_mat, last_off)) = &self.last_mat_uniform
            && *last_mat == packed_mat
        {
            *last_off
        } else {
            let off = push_aligned_uniform(
                &mut self.staging.mat_uniforms,
                self.mat_uniform_stride_words,
                &packed_mat.words,
            );
            self.last_mat_uniform = Some((packed_mat, off));
            off
        };

        Some((
            prepass_key,
            tex_bg_key,
            frame_uniform_offset,
            mat_uniform_offset,
            object_index,
        ))
    }

    /// Shared pipeline, texture bind group, epoch-marking, and 3-group uniform/storage packing
    /// for [`Self::draw_3d`], [`Self::draw_3d_instanced`], [`Self::draw_3d_static`], and
    /// [`Self::draw_3d_static_instanced`]. Note that `ensure_tex_bind_group` may call
    /// `self.flush()`, so callers must stamp any additional resource epoch usage strictly after
    /// this returns.
    fn prepare_3d_draw_instanced(
        &mut self,
        state: &Draw3DState,
        clip_remap: [f32; 4],
        is_indexed: bool,
        instances: &[InstanceTransform],
    ) -> (ScenePipelineKey, TexBindGroupKey, u32, u32, u32) {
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
        let is_sky = (state.semantic_material.flags & SurfaceFlags::IS_SKY) != 0;
        let in_aux_1x = self.in_aux_1x_pass();
        let pbr_eligible = !in_aux_1x
            && !is_sky
            && !state.is_rhw
            && s0_active
            && self.active_lighting_view.is_some()
            && !state.pbr_maps.is_empty();
        let (pbr_n_target, has_pbr_n) =
            if pbr_eligible && (state.pbr_maps.mask & PBR_MAP_NORMAL) != 0 {
                let (tgt, ok, _, _) = self.resolve_stage_texture(state.pbr_maps.normal);
                if ok {
                    (tgt, true)
                } else {
                    (TexBindTarget::FlatNormal, false)
                }
            } else {
                (TexBindTarget::FlatNormal, false)
            };
        let (pbr_rm_target, has_pbr_rm) = if pbr_eligible
            && (state.pbr_maps.mask & (PBR_MAP_ROUGHNESS | PBR_MAP_METALLIC)) != 0
        {
            let (tgt, ok, _, _) = self.resolve_stage_texture(state.pbr_maps.roughness_metallic);
            if ok {
                (tgt, true)
            } else {
                (TexBindTarget::White, false)
            }
        } else {
            (TexBindTarget::White, false)
        };
        let (pbr_em_target, has_pbr_em) =
            if pbr_eligible && (state.pbr_maps.mask & PBR_MAP_EMISSIVE) != 0 {
                let (tgt, ok, _, _) = self.resolve_stage_texture(state.pbr_maps.emissive);
                if ok {
                    (tgt, true)
                } else {
                    (TexBindTarget::Black, false)
                }
            } else {
                (TexBindTarget::Black, false)
            };
        let effective_pbr_mask: u8 = (if has_pbr_n { PBR_MAP_NORMAL } else { 0 })
            | (if has_pbr_rm {
                state.pbr_maps.mask & (PBR_MAP_ROUGHNESS | PBR_MAP_METALLIC)
            } else {
                0
            })
            | (if has_pbr_em { PBR_MAP_EMISSIVE } else { 0 });

        let tex_bg_key = TexBindGroupKey {
            t0: t0_target,
            s0: s0_key,
            t1: t1_target,
            s1: s1_key,
            t_pbr_normal: pbr_n_target,
            t_pbr_rm: pbr_rm_target,
            t_pbr_emissive: pbr_em_target,
        };
        self.ensure_tex_bind_group(tex_bg_key);
        self.ensure_active_lighting_view_staged(state.is_rhw, is_sky);
        let in_post_ssr_1x = !in_aux_1x
            && matches!(
                self.active_render_phase,
                ActiveRenderPhase::PostSsr1x { .. }
            );
        let in_cab_msaa =
            !in_aux_1x && matches!(self.active_render_phase, ActiveRenderPhase::CabMsaa { .. });
        if self.active_env_probe_face.is_some() {
            // Strictly AFTER `maybe_flush_for_staging`, `ensure_tex_bind_group`, and
            // `ensure_active_lighting_view_staged` so a mid-frame flush resumes cleanly.
            self.ensure_active_env_probe_face_staged();
        } else if self.active_side_mirror.is_some() {
            self.ensure_active_side_mirror_staged();
        } else if in_post_ssr_1x || in_cab_msaa {
            self.ensure_active_render_phase_staged();
        }
        if s0_active {
            self.mark_texture_used_in_epoch(state.stages[0].texture);
        }
        if s1_active {
            self.mark_texture_used_in_epoch(state.stages[1].texture);
        }
        if has_pbr_n {
            self.mark_texture_used_in_epoch(state.pbr_maps.normal);
        }
        if has_pbr_rm {
            self.mark_texture_used_in_epoch(state.pbr_maps.roughness_metallic);
        }
        if has_pbr_em {
            self.mark_texture_used_in_epoch(state.pbr_maps.emissive);
        }

        // In `CabMsaa`, force `alpha_to_coverage = false` (falling back to `MAY_DISCARD` +
        // `FORCE_OPAQUE_ALPHA`) so A2C never double-attenuates resolved alpha in `cab_1x`.
        let key_msaa = if in_aux_1x || in_post_ssr_1x || in_cab_msaa {
            1
        } else {
            self.targets.msaa_samples
        };
        let base_pipeline_key = ScenePipelineKey::from_draw_state(
            state,
            is_indexed,
            self.adapter_info.supports_wireframe,
            key_msaa,
        );

        // 1. FrameUniforms (@group(0) @binding(0)), deduplicated across consecutive draws.
        let eff_debug_tiles = if in_aux_1x {
            RenderDebugTiles::default()
        } else {
            self.render_debug_tiles
        };
        let eff_debug_view = eff_debug_tiles.primary_view();
        let (mut lighting_pack, copy_per_draw_lights) = if state.is_rhw || is_sky {
            (FrameLightingPack::classic(eff_debug_view), !state.is_rhw)
        } else {
            match &self.active_lighting_view {
                None => (FrameLightingPack::classic(eff_debug_view), true),
                Some(ActiveLightingView::Clustered(c)) => {
                    if !in_aux_1x && state.view_matrix == c.view_matrix {
                        (
                            FrameLightingPack {
                                lighting_mode: 1,
                                debug_view: eff_debug_view,
                                sky_ambient: Some(c.sky_ambient),
                                ground_ambient: c.ground_ambient,
                                hemi_up: c.hemi_up,
                                cluster_view_rect: c.cluster_view_rect,
                                near_z: c.near_z,
                                far_z: c.far_z,
                                cluster_meta: [
                                    c.cluster_base_word,
                                    c.dir_light_offset,
                                    c.dir_lights.len() as u32,
                                    c.local_light_offset,
                                ],
                                time_secs: 0.0,
                                wetness: 0.0,
                                rain_intensity: 0.0,
                                env_mip_max: 0.0,
                                reflection_flags: 0,
                                post_flags: 0,
                                inv_hdr_size: [0.0, 0.0],
                                debug_tiles: [0, 0, 0, 0],
                            },
                            false,
                        )
                    } else {
                        // In-world planar mirror portal rendered inside an active clustered view:
                        // view matrix differs from the culled frustum, so fall back safely to
                        // `ForwardHemi` with already-staged directional lights + hemisphere ambient.
                        (
                            FrameLightingPack {
                                lighting_mode: 2,
                                debug_view: eff_debug_view,
                                sky_ambient: Some(c.sky_ambient),
                                ground_ambient: c.ground_ambient,
                                hemi_up: c.hemi_up,
                                cluster_view_rect: c.cluster_view_rect,
                                near_z: c.near_z,
                                far_z: c.far_z,
                                cluster_meta: [0, c.dir_light_offset, c.dir_lights.len() as u32, 0],
                                time_secs: 0.0,
                                wetness: 0.0,
                                rain_intensity: 0.0,
                                env_mip_max: 0.0,
                                reflection_flags: 0,
                                post_flags: 0,
                                inv_hdr_size: [0.0, 0.0],
                                debug_tiles: [0, 0, 0, 0],
                            },
                            false,
                        )
                    }
                }
                Some(ActiveLightingView::ForwardHemi(f)) => (
                    FrameLightingPack {
                        lighting_mode: 2,
                        debug_view: eff_debug_view,
                        sky_ambient: Some(f.sky_ambient),
                        ground_ambient: f.ground_ambient,
                        hemi_up: f.hemi_up,
                        cluster_view_rect: [0.0, 0.0, 1.0, 1.0],
                        near_z: 0.05,
                        far_z: 200.0,
                        cluster_meta: [
                            f.local_lights.len() as u32,
                            f.dir_light_offset,
                            f.dir_lights.len() as u32,
                            f.local_light_offset,
                        ],
                        time_secs: 0.0,
                        wetness: 0.0,
                        rain_intensity: 0.0,
                        env_mip_max: 0.0,
                        reflection_flags: 0,
                        post_flags: 0,
                        inv_hdr_size: [0.0, 0.0],
                        debug_tiles: [0, 0, 0, 0],
                    },
                    false,
                ),
            }
        };
        if !in_aux_1x {
            lighting_pack.time_secs = self.frame_time_secs;
            lighting_pack.wetness = self.surface_wetness;
            lighting_pack.rain_intensity = self.rain_intensity;
            lighting_pack.env_mip_max = self.env_probe_targets.env_mip_max();
            lighting_pack.inv_hdr_size = [
                1.0 / (self.targets.hdr_width.max(1) as f32),
                1.0 / (self.targets.hdr_height.max(1) as f32),
            ];
            lighting_pack.debug_tiles = [
                eff_debug_tiles.count,
                eff_debug_tiles.packed_views(),
                u32::from(self.dev_pass_bypass.ssr_only),
                0,
            ];
            let mut refl_flags = self.reflection_quality.shader_flags();
            let ssr_active_for_draw = !in_post_ssr_1x
                && !in_cab_msaa
                && self.effective_ssr_frame_active()
                && self.prepass_ready_this_frame
                && lighting_pack.lighting_mode != 2
                && !is_sky
                && !state.is_rhw;
            if ssr_active_for_draw {
                refl_flags |= REFLECTION_FLAG_SSR_ACTIVE;
                let is_wet = (state.semantic_material.flags & SurfaceFlags::WET_SURFACE) != 0;
                if is_wet || !self.curr_ssr_fog_from_wet {
                    let fog_mode_u32 = if state.fog_enable { state.fog_mode } else { 0 };
                    self.curr_ssr_fog_params = [
                        state.fog_start,
                        state.fog_end,
                        state.fog_density,
                        fog_mode_u32 as f32,
                    ];
                    if is_wet {
                        self.curr_ssr_fog_from_wet = true;
                    }
                }
            }
            lighting_pack.reflection_flags = refl_flags;
            let ao_active_for_draw = !in_post_ssr_1x
                && !in_cab_msaa
                && self.ao_ready_this_frame
                && lighting_pack.lighting_mode != 2
                && !is_sky
                && !state.is_rhw;
            if ao_active_for_draw {
                lighting_pack.post_flags |= POST_FLAG_AO_ACTIVE;
            }
            if self.effective_bloom_emissive_gain_active() {
                lighting_pack.post_flags |= POST_FLAG_BLOOM_ACTIVE;
            }
        }
        // Enable per-pixel atmospheric height/horizon fog across both main world and EnvProbe
        // cubemap faces so reflections match horizon fog cleanly (off in Classic mode).
        if self.atmospheric_fog_enabled {
            lighting_pack.post_flags |= POST_FLAG_ATMOS_FOG;
        }

        let (packed_frame, view_proj) = PackedFrameUniforms::from_draw_3d(
            state,
            clip_remap,
            &self.prev_view_proj,
            self.frame_index,
            &lighting_pack,
        );
        if !in_aux_1x && !in_cab_msaa && !state.is_rhw && !self.primary_view_proj_latched {
            self.curr_view = state.view_matrix;
            self.curr_proj_rev = reverse_z_proj_matrix(&state.proj_matrix);
            self.curr_view_proj = view_proj;
            self.curr_cam_world_pos = camera_world_pos_from_view(&state.view_matrix);
            self.curr_cam_fwd = camera_fwd_from_view(&state.view_matrix);
            self.primary_view_proj_latched = true;
        }
        let frame_uniform_offset = if let Some((last_frame, last_off)) = &self.last_frame_uniform
            && *last_frame == packed_frame
        {
            *last_off
        } else {
            let off = push_aligned_uniform(
                &mut self.staging.frame_uniforms,
                self.frame_uniform_stride_words,
                &packed_frame.words,
            );
            self.last_frame_uniform = Some((packed_frame, off));
            off
        };

        // 2. Per-draw active lights appended into @group(0) @binding(1) `lights` SSBO (skipped
        // when a view-scoped Clustered/ForwardHemi view is active, except for `IS_SKY` draws).
        let lighting_on = state.lighting_enable && !state.is_rhw && state.has_normal;
        let light_count = if lighting_on && copy_per_draw_lights {
            state.light_count.min(MAX_SHADER_LIGHTS)
        } else {
            0
        };
        let light_offset = if light_count > 0 {
            let off = (self.staging.lights.len() / GPU_LIGHT_WORDS) as u32;
            for l in state.lights.iter().take(light_count) {
                push_gpu_light(l, &mut self.staging.lights);
            }
            off
        } else {
            0
        };

        // 3. ObjectInstance records appended into @group(2) @binding(0) `objects` SSBO.
        let object_index = (self.staging.objects.len() / OBJECT_INSTANCE_WORDS) as u32;
        self.staging
            .objects
            .reserve(instances.len() * OBJECT_INSTANCE_WORDS);
        for inst in instances {
            push_object_instance(
                &inst.world_matrix,
                inst.tint_rgba,
                light_offset,
                light_count as u32,
                state.semantic_material.flags,
                &mut self.staging.objects,
            );
        }

        // 4. MaterialUniforms (@group(2) @binding(1), 176 B <= 256 B).
        let final_pbr_mask = if lighting_pack.lighting_mode == 0 {
            0
        } else {
            effective_pbr_mask
        };
        let packed_mat = PackedMaterialUniforms::from_draw_3d(
            state,
            has_tex0,
            has_tex1,
            tex0_keyed,
            base_pipeline_key.alpha_to_coverage,
            final_pbr_mask,
        );
        let debug_view_on = !in_aux_1x && !self.render_debug_tiles.is_empty();
        let shading_mode: u8 = if !lighting_on {
            0
        } else {
            match lighting_pack.lighting_mode {
                0 => 1,
                1 => 2,
                _ => 3,
            }
        };
        let is_water = (state.semantic_material.flags & SurfaceFlags::IS_WATER) != 0;
        // Key `SHADOWS_ON` off static `shadow_quality` rather than per-frame day/night, headlight
        // toggles, or per-material `RECEIVES_SHADOW` (all of which `scene_3d.wgsl` checks
        // coherently via uniforms), eliminating mid-game PSO splits across material/weather changes
        // while keeping `ShadowQuality::Off` at `false`.
        let shadows_active = self.shadow_quality != crate::ShadowQuality::Off;
        let shadows_on = !in_aux_1x
            && lighting_pack.lighting_mode != 2
            && !is_sky
            && !state.is_rhw
            && shadows_active
            && (lighting_on || is_water || debug_view_on);
        let reflections_on = !in_aux_1x
            && self.reflection_quality.is_enabled()
            && lighting_pack.lighting_mode != 2
            && !is_sky
            && !state.is_rhw
            && (lighting_on || is_water);
        let mut pipeline_key = base_pipeline_key.with_shader_spec(
            packed_mat.may_discard(),
            shading_mode,
            shadows_on,
            debug_view_on,
            reflections_on,
            final_pbr_mask != 0,
        );
        // Pass 5 depth-equal optimization: preserve `PackedMaterialUniforms` and `decal_depth_bias`
        // from unmodified `Draw3DState`, and ONLY disable depth writes on non-blended originally
        // Z-writing draws (keeping `z_func = LessEqual` -> hardware `GreaterEqual`).
        if !in_aux_1x
            && !in_post_ssr_1x
            && !in_cab_msaa
            && self.prepass_ready_this_frame
            && !base_pipeline_key.blend_enable
            && state.z_enable
            && state.z_write_enable
        {
            pipeline_key.z_write_enable = false;
        }
        if in_aux_1x || in_post_ssr_1x {
            self.ensure_env_probe_pipeline(pipeline_key);
        } else {
            self.ensure_scene_pipeline(pipeline_key);
        }
        let mat_uniform_offset = if let Some((last_mat, last_off)) = &self.last_mat_uniform
            && *last_mat == packed_mat
        {
            *last_off
        } else {
            let off = push_aligned_uniform(
                &mut self.staging.mat_uniforms,
                self.mat_uniform_stride_words,
                &packed_mat.words,
            );
            self.last_mat_uniform = Some((packed_mat, off));
            off
        };

        (
            pipeline_key,
            tex_bg_key,
            frame_uniform_offset,
            mat_uniform_offset,
            object_index,
        )
    }

    /// Submits a 3D or legacy `XYZRHW` Direct3D 7 draw call (indexed or non-indexed, including
    /// `TriangleFan`) using compact 36-byte [`Vertex3D`].
    pub fn draw_3d(
        &mut self,
        state: &Draw3DState,
        vertices: &[Vertex3D],
        indices: Option<&[u32]>,
    ) -> Result<(), RenderError> {
        let aux_dims = self.active_aux_1x_dims();
        let in_env_probe = aux_dims.is_some();
        let (vp_w, vp_h) = aux_dims.unwrap_or((self.targets.hdr_width, self.targets.hdr_height));
        let Some(clamped_vp) = clamp_pixel_viewport(state.pixel_viewport, vp_w, vp_h) else {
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
        let lights_words_est = state.light_count.min(MAX_SHADER_LIGHTS) * GPU_LIGHT_WORDS;
        let obj_bytes = OBJECT_INSTANCE_WORDS * 4;
        let needed_bytes = (vertices.len() * VERTEX_3D_WORDS
            + fan_index_est
            + self.frame_uniform_stride_words
            + self.mat_uniform_stride_words
            + lights_words_est)
            * 4
            + obj_bytes;
        self.maybe_flush_for_staging_with_objects(needed_bytes, obj_bytes);

        let single_inst = [InstanceTransform {
            world_matrix: state.world_matrix,
            tint_rgba: state.unlit_tint_rgba,
        }];
        let vertex_count = u32::try_from(vertices.len())
            .map_err(|_| RenderError::InvalidInput("vertex count exceeds u32".into()))?;
        let is_indexed = indices.is_some() || matches!(state.primitive, PrimitiveType::TriangleFan);
        let in_prepass =
            !in_env_probe && matches!(self.active_render_phase, ActiveRenderPhase::Prepass { .. });
        if in_prepass {
            let Some((
                prepass_key,
                tex_bg_key,
                frame_uniform_offset,
                mat_uniform_offset,
                object_index,
            )) = self.prepare_prepass_draw_instanced(
                state,
                clamped_vp.clip_remap,
                is_indexed,
                &single_inst,
            )
            else {
                return Ok(());
            };
            let Some(geometry) =
                self.stage_3d_geometry(state.primitive, vertices, vertex_count, indices)?
            else {
                return Ok(());
            };
            self.pending_ops.push(PendingOp::DrawPrepass {
                pipeline_key: prepass_key,
                tex_bg_key,
                viewport: clamped_vp.rect,
                scissor: clamped_vp.rect,
                min_depth: clamped_vp.min_depth,
                max_depth: clamped_vp.max_depth,
                frame_uniform_offset,
                mat_uniform_offset,
                object_index,
                instance_count: 1,
                geometry,
            });
            return Ok(());
        }

        let (pipeline_key, tex_bg_key, frame_uniform_offset, mat_uniform_offset, object_index) =
            self.prepare_3d_draw_instanced(state, clamped_vp.clip_remap, is_indexed, &single_inst);
        let Some(geometry) =
            self.stage_3d_geometry(state.primitive, vertices, vertex_count, indices)?
        else {
            return Ok(());
        };

        self.push_active_3d_op(
            in_env_probe,
            pipeline_key,
            tex_bg_key,
            clamped_vp,
            frame_uniform_offset,
            mat_uniform_offset,
            object_index,
            1,
            geometry,
        );
        Ok(())
    }

    /// Submits a hardware-instanced dynamic 3D draw sharing a single local-space vertex/index
    /// slice across `instances`, chunking safely across staging flushes.
    pub fn draw_3d_instanced(
        &mut self,
        state: &Draw3DState,
        vertices: &[Vertex3D],
        indices: Option<&[u32]>,
        instances: &[InstanceTransform],
    ) -> Result<(), RenderError> {
        if instances.is_empty() {
            return Ok(());
        }
        let aux_dims = self.active_aux_1x_dims();
        let in_env_probe = aux_dims.is_some();
        let (vp_w, vp_h) = aux_dims.unwrap_or((self.targets.hdr_width, self.targets.hdr_height));
        let Some(clamped_vp) = clamp_pixel_viewport(state.pixel_viewport, vp_w, vp_h) else {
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

        // Pre-triangulate TriangleFan once before chunking so each chunk stages flat indices.
        let fan_indices = if matches!(state.primitive, PrimitiveType::TriangleFan) {
            let mut fan = Vec::new();
            let emitted = match indices {
                Some(idx) => triangulate_fan_indexed(idx, vertices.len(), 0, &mut fan).unwrap_or(0),
                None => triangulate_fan_non_indexed(vertices.len(), 0, &mut fan),
            };
            if emitted == 0 {
                return Ok(());
            }
            Some(fan)
        } else {
            None
        };
        let eff_indices = fan_indices.as_deref().or(indices);
        let is_indexed = eff_indices.is_some();
        let vertex_count = u32::try_from(vertices.len())
            .map_err(|_| RenderError::InvalidInput("vertex count exceeds u32".into()))?;
        let verts_bytes = vertices.len().saturating_mul(VERTEX_3D_WORDS * 4);
        let idx_bytes = eff_indices.map_or(0, |ix| ix.len().saturating_mul(4));
        let lights_words_est = state.light_count.min(MAX_SHADER_LIGHTS) * GPU_LIGHT_WORDS;
        let base_uniform_bytes =
            (self.frame_uniform_stride_words + self.mat_uniform_stride_words + lights_words_est)
                * 4;
        let max_obj_bytes = self.max_objects_staging_bytes();
        let total_budget = MAX_STAGING_BYTES_PER_FLUSH.saturating_sub(
            verts_bytes
                .saturating_add(idx_bytes)
                .saturating_add(base_uniform_bytes),
        );
        let avail_obj_bytes = max_obj_bytes.min(total_budget);
        let chunk_cap = (avail_obj_bytes / (OBJECT_INSTANCE_WORDS * 4)).max(1);
        let eff_primitive = if fan_indices.is_some() {
            PrimitiveType::TriangleList
        } else {
            state.primitive
        };
        let in_prepass =
            !in_env_probe && matches!(self.active_render_phase, ActiveRenderPhase::Prepass { .. });

        for chunk in instances.chunks(chunk_cap) {
            let obj_bytes = chunk.len() * OBJECT_INSTANCE_WORDS * 4;
            let needed_bytes = verts_bytes
                .saturating_add(idx_bytes)
                .saturating_add(base_uniform_bytes)
                .saturating_add(obj_bytes);
            self.maybe_flush_for_staging_with_objects(needed_bytes, obj_bytes);

            if in_prepass {
                let Some((
                    prepass_key,
                    tex_bg_key,
                    frame_uniform_offset,
                    mat_uniform_offset,
                    object_index,
                )) = self.prepare_prepass_draw_instanced(
                    state,
                    clamped_vp.clip_remap,
                    is_indexed,
                    chunk,
                )
                else {
                    return Ok(());
                };
                // Stage vertices and indices strictly AFTER `maybe_flush_*` and `prepare_*`.
                let Some(geometry) =
                    self.stage_3d_geometry(eff_primitive, vertices, vertex_count, eff_indices)?
                else {
                    return Ok(());
                };
                self.pending_ops.push(PendingOp::DrawPrepass {
                    pipeline_key: prepass_key,
                    tex_bg_key,
                    viewport: clamped_vp.rect,
                    scissor: clamped_vp.rect,
                    min_depth: clamped_vp.min_depth,
                    max_depth: clamped_vp.max_depth,
                    frame_uniform_offset,
                    mat_uniform_offset,
                    object_index,
                    instance_count: chunk.len() as u32,
                    geometry,
                });
                continue;
            }

            let (pipeline_key, tex_bg_key, frame_uniform_offset, mat_uniform_offset, object_index) =
                self.prepare_3d_draw_instanced(state, clamped_vp.clip_remap, is_indexed, chunk);
            let Some(geometry) =
                self.stage_3d_geometry(eff_primitive, vertices, vertex_count, eff_indices)?
            else {
                return Ok(());
            };
            self.push_active_3d_op(
                in_env_probe,
                pipeline_key,
                tex_bg_key,
                clamped_vp,
                frame_uniform_offset,
                mat_uniform_offset,
                object_index,
                chunk.len() as u32,
                geometry,
            );
        }
        Ok(())
    }

    fn stage_3d_geometry(
        &mut self,
        primitive: PrimitiveType,
        vertices: &[Vertex3D],
        vertex_count: u32,
        indices: Option<&[u32]>,
    ) -> Result<Option<DrawGeometrySource>, RenderError> {
        let first_vertex = u32::try_from(self.staging.scene_verts.len() / VERTEX_3D_WORDS)
            .map_err(|_| RenderError::InvalidInput("scene vertex staging overflow".into()))?;
        if first_vertex.checked_add(vertex_count).is_none() {
            return Err(RenderError::InvalidInput(
                "scene vertex staging index overflow".into(),
            ));
        }
        push_vertex_3d(vertices, &mut self.staging.scene_verts);
        let index_range = if matches!(primitive, PrimitiveType::TriangleFan) {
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
                return Ok(None);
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
        Ok(Some(DrawGeometrySource::Staging {
            first_vertex,
            vertex_count,
            index_range,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    fn push_active_3d_op(
        &mut self,
        in_env_probe: bool,
        pipeline_key: ScenePipelineKey,
        tex_bg_key: TexBindGroupKey,
        clamped_vp: crate::math::ClampedViewport,
        frame_uniform_offset: u32,
        mat_uniform_offset: u32,
        object_index: u32,
        instance_count: u32,
        geometry: DrawGeometrySource,
    ) {
        if in_env_probe {
            self.pending_ops.push(PendingOp::DrawEnvProbe {
                pipeline_key,
                tex_bg_key,
                viewport: clamped_vp.rect,
                scissor: clamped_vp.rect,
                min_depth: clamped_vp.min_depth,
                max_depth: clamped_vp.max_depth,
                frame_uniform_offset,
                mat_uniform_offset,
                object_index,
                instance_count,
                geometry,
            });
        } else if matches!(
            self.active_render_phase,
            ActiveRenderPhase::PostSsr1x { .. }
        ) {
            self.hdr_dirty = true;
            self.pending_ops.push(PendingOp::DrawPostSsr1x {
                pipeline_key,
                tex_bg_key,
                viewport: clamped_vp.rect,
                scissor: clamped_vp.rect,
                min_depth: clamped_vp.min_depth,
                max_depth: clamped_vp.max_depth,
                frame_uniform_offset,
                mat_uniform_offset,
                object_index,
                instance_count,
                geometry,
            });
        } else if matches!(self.active_render_phase, ActiveRenderPhase::CabMsaa { .. }) {
            self.pending_ops.push(PendingOp::DrawCabMsaa {
                pipeline_key,
                tex_bg_key,
                viewport: clamped_vp.rect,
                scissor: clamped_vp.rect,
                min_depth: clamped_vp.min_depth,
                max_depth: clamped_vp.max_depth,
                frame_uniform_offset,
                mat_uniform_offset,
                object_index,
                instance_count,
                geometry,
            });
        } else {
            self.hdr_dirty = true;
            self.pending_ops.push(PendingOp::DrawScene {
                pipeline_key,
                tex_bg_key,
                viewport: clamped_vp.rect,
                scissor: clamped_vp.rect,
                min_depth: clamped_vp.min_depth,
                max_depth: clamped_vp.max_depth,
                frame_uniform_offset,
                mat_uniform_offset,
                object_index,
                instance_count,
                geometry,
            });
        }
    }

    /// Submits an indexed 3D draw reading directly from an immutable GPU-resident [`StaticBufferId`]
    /// using pre-offset 32-bit indices (`base_vertex == 0`) with zero per-frame vertex/index upload
    /// (single-instance wrapper over [`Self::draw_3d_static_instanced`]).
    pub fn draw_3d_static(
        &mut self,
        state: &Draw3DState,
        buffer: StaticBufferId,
        first_index: u32,
        index_count: u32,
    ) -> Result<(), RenderError> {
        self.draw_3d_static_instanced(
            state,
            buffer,
            first_index,
            index_count,
            &[InstanceTransform {
                world_matrix: state.world_matrix,
                tint_rgba: state.unlit_tint_rgba,
            }],
        )
    }

    /// Submits multiple hardware-instanced copies of an indexed slice from an immutable GPU-resident
    /// [`StaticBufferId`], chunking safely across staging flushes.
    pub fn draw_3d_static_instanced(
        &mut self,
        state: &Draw3DState,
        buffer: StaticBufferId,
        first_index: u32,
        index_count: u32,
        instances: &[InstanceTransform],
    ) -> Result<(), RenderError> {
        if instances.is_empty() {
            return Ok(());
        }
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
        let aux_dims = self.active_aux_1x_dims();
        let in_env_probe = aux_dims.is_some();
        let (vp_w, vp_h) = aux_dims.unwrap_or((self.targets.hdr_width, self.targets.hdr_height));
        let Some(clamped_vp) = clamp_pixel_viewport(state.pixel_viewport, vp_w, vp_h) else {
            return Ok(());
        };
        if total_indices.0 == 0 || (index_count as usize) < state.primitive.min_vertices() {
            return Ok(());
        }

        let lights_words_est = state.light_count.min(MAX_SHADER_LIGHTS) * GPU_LIGHT_WORDS;
        let base_uniform_bytes =
            (self.frame_uniform_stride_words + self.mat_uniform_stride_words + lights_words_est)
                * 4;
        let max_obj_bytes = self.max_objects_staging_bytes();
        let max_instances_per_chunk = (max_obj_bytes / (OBJECT_INSTANCE_WORDS * 4)).max(1);
        let in_prepass =
            !in_env_probe && matches!(self.active_render_phase, ActiveRenderPhase::Prepass { .. });
        let geometry = DrawGeometrySource::Static {
            buffer,
            first_index,
            index_count,
        };

        for chunk in instances.chunks(max_instances_per_chunk) {
            let obj_bytes = chunk.len() * OBJECT_INSTANCE_WORDS * 4;
            let needed_bytes = base_uniform_bytes.saturating_add(obj_bytes);
            self.maybe_flush_for_staging_with_objects(needed_bytes, obj_bytes);

            if in_prepass {
                let Some((
                    prepass_key,
                    tex_bg_key,
                    frame_uniform_offset,
                    mat_uniform_offset,
                    object_index,
                )) = self.prepare_prepass_draw_instanced(state, clamped_vp.clip_remap, true, chunk)
                else {
                    return Ok(());
                };
                if let Some(slot) = self.static_buffers.get_mut(slot_idx)
                    && slot.generation == generation
                    && let Some(entry) = slot.entry.as_mut()
                {
                    entry.used_in_epoch = self.submit_epoch;
                }
                self.pending_ops.push(PendingOp::DrawPrepass {
                    pipeline_key: prepass_key,
                    tex_bg_key,
                    viewport: clamped_vp.rect,
                    scissor: clamped_vp.rect,
                    min_depth: clamped_vp.min_depth,
                    max_depth: clamped_vp.max_depth,
                    frame_uniform_offset,
                    mat_uniform_offset,
                    object_index,
                    instance_count: chunk.len() as u32,
                    geometry,
                });
                continue;
            }

            let (pipeline_key, tex_bg_key, frame_uniform_offset, mat_uniform_offset, object_index) =
                self.prepare_3d_draw_instanced(state, clamped_vp.clip_remap, true, chunk);

            // Stamp active-epoch usage strictly AFTER `prepare_3d_draw_instanced` (whose
            // `ensure_tex_bind_group` may call `self.flush()` and advance `submit_epoch`).
            if let Some(slot) = self.static_buffers.get_mut(slot_idx)
                && slot.generation == generation
                && let Some(entry) = slot.entry.as_mut()
            {
                entry.used_in_epoch = self.submit_epoch;
            }

            self.push_active_3d_op(
                in_env_probe,
                pipeline_key,
                tex_bg_key,
                clamped_vp,
                frame_uniform_offset,
                mat_uniform_offset,
                object_index,
                chunk.len() as u32,
                geometry,
            );
        }
        Ok(())
    }

    /// Submits a batch of 2D HUD/sprite quad triangles (`Flush2DQuadBatch` equivalent) using
    /// compact 28-byte [`Vertex2D`] and dedicated `ui_2d.wgsl` pipelines.
    pub fn draw_2d_quads(&mut self, desc: &Draw2DBatchDesc, vertices: &[Vertex2D]) {
        self.draw_2d_quads_scissored(desc, None, vertices);
    }

    /// Submits a batch of 2D HUD/UI quad triangles with an optional physical-pixel scissor clip
    /// intersected against `desc.output_box` (without altering `desc.output_box` viewport mapping).
    pub fn draw_2d_quads_scissored(
        &mut self,
        desc: &Draw2DBatchDesc,
        scissor: Option<ScissorRect>,
        vertices: &[Vertex2D],
    ) {
        if self.in_aux_1x_pass()
            || matches!(self.active_render_phase, ActiveRenderPhase::Prepass { .. })
            || vertices.len() < 3
        {
            return;
        }
        let (target_w, target_h) = self.active_2d_target_size();
        let Some(clamped_box) = clamp_scissor_rect(desc.output_box, target_w, target_h) else {
            return;
        };
        let eff_scissor = if let Some(sc) = scissor {
            let Some(clamped_sc) = clamp_scissor_rect(sc, target_w, target_h) else {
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

        let needed_bytes = (vertices.len() * VERTEX_2D_WORDS + self.small_uniform_stride_words) * 4;
        self.maybe_flush_for_staging(needed_bytes);

        let (t0_target, has_tex0, tex_is_srgb) = match desc.source {
            Quad2DSource::Solid => (TexBindTarget::White, false, false),
            Quad2DSource::Texture(id) => {
                let (target, ok, _, _) = self.resolve_stage_texture(id);
                let is_srgb = self
                    .get_texture(id)
                    .is_some_and(|t| t.format.has_srgb_suffix());
                (target, ok, is_srgb)
            }
            Quad2DSource::GrabbedScene => {
                if let Some((_, _, _, _, vgen)) = &self.targets.grabbed_scene
                    && self.targets.grabbed_valid
                {
                    (TexBindTarget::GrabbedScene(*vgen), true, false)
                } else {
                    (TexBindTarget::White, false, false)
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
        let tex_bg_key = TexBindGroupKey::basic(t0_target, s0_key, TexBindTarget::White, s1_key);
        self.ensure_tex_bind_group(tex_bg_key);
        if let Quad2DSource::Texture(id) = desc.source {
            self.mark_texture_used_in_epoch(id);
        }

        let use_sharp = has_tex0
            && desc.sharp_2d
            && is_linear
            && !matches!(desc.source, Quad2DSource::GrabbedScene);
        let packed = pack_ui_2d_uniforms(
            desc.logical_width,
            desc.logical_height,
            has_tex0,
            use_sharp,
            desc.color_key,
            tex_is_srgb,
        );
        let uniform_offset = push_aligned_uniform(
            &mut self.staging.ui_2d_uniforms,
            self.small_uniform_stride_words,
            &packed,
        );

        let first_vertex = (self.staging.ui_2d_verts.len() / VERTEX_2D_WORDS) as u32;
        push_vertex_2d(vertices, &mut self.staging.ui_2d_verts);
        let vertex_count = (vertices.len() / 3 * 3) as u32;

        if self.hdr_dirty {
            match self.active_render_phase {
                ActiveRenderPhase::PostSsr1x { .. } => {
                    self.ensure_active_render_phase_staged();
                    self.pending_ops.push(PendingOp::DrawPostSsr1x2D {
                        color_key: desc.color_key,
                        tex_bg_key,
                        viewport: clamped_box,
                        scissor: eff_scissor,
                        uniform_offset,
                        first_vertex,
                        vertex_count,
                    });
                }
                ActiveRenderPhase::CabMsaa { .. } => {
                    self.ensure_active_render_phase_staged();
                    self.pending_ops.push(PendingOp::DrawCabMsaa2D {
                        color_key: desc.color_key,
                        tex_bg_key,
                        viewport: clamped_box,
                        scissor: eff_scissor,
                        uniform_offset,
                        first_vertex,
                        vertex_count,
                    });
                }
                _ => {
                    self.pending_ops.push(PendingOp::DrawHdr2D {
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
                &self.pipeline.blit_tex_bgl,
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

        let target_rect = dst_rect.unwrap_or_else(|| {
            letterbox_rect(
                self.targets.scene_width,
                self.targets.scene_height,
                width,
                height,
            )
        });
        let Some(clamped) = clamp_scissor_rect(
            target_rect,
            self.targets.scene_width,
            self.targets.scene_height,
        ) else {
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
            width: self.targets.scene_width,
            height: self.targets.scene_height,
        });
        let Some(clamped_scissor) = clamp_scissor_rect(
            raw_scissor,
            self.targets.scene_width,
            self.targets.scene_height,
        ) else {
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

    pub(super) fn flush_internal(&mut self, discard_transient_end: bool) {
        self.flush_internal_with_present(discard_transient_end, None);
    }

    fn flush_internal_with_present(
        &mut self,
        discard_transient_end: bool,
        present_target: Option<(&wgpu::SurfaceTexture, wgpu::TextureFormat)>,
    ) {
        if self.pending_ops.is_empty() {
            if let Some((frame, surf_format)) = present_target {
                let mut encoder =
                    self.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("openkor-present-enc"),
                        });
                self.encode_present_blit_pass(&mut encoder, frame, surf_format, false);
                self.queue.submit(core::iter::once(encoder.finish()));
            }
            return;
        }

        // Upload staged arenas once per flush.
        if !self.staging.scene_verts.is_empty() {
            let byte_len = self.staging.scene_verts.len() * core::mem::size_of::<u32>();
            self.total_staged_vertex_bytes = self
                .total_staged_vertex_bytes
                .saturating_add(byte_len as u64);
            self.frame_staged_vertex_bytes = self
                .frame_staged_vertex_bytes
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
        if !self.staging.ui_2d_verts.is_empty() {
            let byte_len = self.staging.ui_2d_verts.len() * core::mem::size_of::<u32>();
            self.ensure_ui_2d_vb(byte_len);
            if let Some((buf, _)) = &self.buffers.ui_2d_vb {
                self.queue
                    .write_buffer(buf, 0, bytemuck::cast_slice(&self.staging.ui_2d_verts));
            }
        }
        if !self.staging.ui_2d_uniforms.is_empty() {
            let byte_len = self.staging.ui_2d_uniforms.len() * core::mem::size_of::<u32>();
            self.ensure_ui_2d_ub(byte_len);
            if let Some((buf, _, _)) = &self.buffers.ui_2d_ub {
                self.queue
                    .write_buffer(buf, 0, bytemuck::cast_slice(&self.staging.ui_2d_uniforms));
            }
        }
        let has_cull = !self.staging.cull_uniforms.is_empty();
        let has_frame = !self.staging.frame_uniforms.is_empty();
        if has_cull || has_frame {
            // Keep >= 1 dummy zeroed GpuLight (96 B) so lights_sb binding is valid on unlit/empty flushes.
            if self.staging.lights.is_empty() {
                self.staging.lights.resize(GPU_LIGHT_WORDS, 0);
            }
            let lights_bytes = self.staging.lights.len() * core::mem::size_of::<u32>();
            if has_cull {
                let cull_bytes = self.staging.cull_uniforms.len() * core::mem::size_of::<u32>();
                self.ensure_compute_buffers_and_bg(cull_bytes, lights_bytes);
                if let Some((buf, _)) = &self.buffers.cull_ub {
                    self.queue.write_buffer(
                        buf,
                        0,
                        bytemuck::cast_slice(&self.staging.cull_uniforms),
                    );
                }
            }
            if has_frame {
                let frame_bytes = self.staging.frame_uniforms.len() * core::mem::size_of::<u32>();
                self.ensure_frame_buffers_and_bg(frame_bytes, lights_bytes);
                if let Some((buf, _)) = &self.buffers.frame_ub {
                    self.queue.write_buffer(
                        buf,
                        0,
                        bytemuck::cast_slice(&self.staging.frame_uniforms),
                    );
                }
            }
            if let Some((buf, _)) = &self.buffers.lights_sb {
                self.queue
                    .write_buffer(buf, 0, bytemuck::cast_slice(&self.staging.lights));
            }
        }
        if !self.staging.shadow_pass_uniforms.is_empty() {
            let byte_len = self.staging.shadow_pass_uniforms.len() * core::mem::size_of::<u32>();
            self.ensure_shadow_pass_ub(byte_len);
            if let Some((buf, _, _)) = &self.buffers.shadow_pass_ub {
                self.queue.write_buffer(
                    buf,
                    0,
                    bytemuck::cast_slice(&self.staging.shadow_pass_uniforms),
                );
            }
        }
        if !self.staging.objects.is_empty() || !self.staging.mat_uniforms.is_empty() {
            let obj_bytes = self.staging.objects.len() * core::mem::size_of::<u32>();
            let mat_bytes = self.staging.mat_uniforms.len() * core::mem::size_of::<u32>();
            if !self.staging.mat_uniforms.is_empty() {
                self.ensure_obj_mat_buffers_and_bg(obj_bytes, mat_bytes);
            }
            if !self.staging.shadow_pass_uniforms.is_empty() {
                self.ensure_shadow_obj_bg(obj_bytes);
            }
            if !self.staging.objects.is_empty()
                && let Some((buf, _)) = &self.buffers.objects_sb
            {
                self.queue
                    .write_buffer(buf, 0, bytemuck::cast_slice(&self.staging.objects));
            }
            if !self.staging.mat_uniforms.is_empty()
                && let Some((buf, _)) = &self.buffers.mat_ub
            {
                self.queue
                    .write_buffer(buf, 0, bytemuck::cast_slice(&self.staging.mat_uniforms));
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
            ShadowCascadePass {
                layer: u8,
                clear: bool,
                pass_ub_off: u32,
                start: usize,
                end: usize,
            },
            ShadowSpotPass {
                full_clear: bool,
                start: usize,
                end: usize,
            },
            EnvProbeFacePass {
                face: u8,
                clear: bool,
                closed: bool,
                clear_color: [f32; 4],
                start: usize,
                end: usize,
            },
            GenerateEnvProbeMips {
                face: u8,
            },
            SideMirrorPass {
                slot: SideMirrorSlot,
                clear: bool,
                closed: bool,
                clear_color: [f32; 4],
                start: usize,
                end: usize,
            },
            ResolveSideMirror {
                slot: SideMirrorSlot,
            },
            Prepass {
                clear: bool,
                closed: bool,
                start: usize,
                end: usize,
            },
            DepthResolve,
            ExecuteGtao,
            ExecuteSsr {
                ssr_index: u8,
                run_raymarch: bool,
                run_composite: bool,
            },
            PostSsr1xPass {
                closed: bool,
                start: usize,
                end: usize,
            },
            CabMsaaPass {
                clear: bool,
                closed: bool,
                start: usize,
                end: usize,
            },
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
        let cull_offsets: Vec<u32> = ops
            .iter()
            .filter_map(|op| match *op {
                PendingOp::CullClusteredView {
                    cull_uniform_offset,
                } => Some(cull_uniform_offset),
                _ => None,
            })
            .collect();
        let full_rect = ScissorRect {
            x: 0,
            y: 0,
            width: self.targets.hdr_width,
            height: self.targets.hdr_height,
        };
        let mut stats = PassStoreStats::default();
        let mut segments: Vec<PlannedSegment> = Vec::with_capacity(4);
        let mut idx = 0usize;
        while idx < ops.len() {
            match &ops[idx] {
                PendingOp::CullClusteredView { .. }
                | PendingOp::EndShadowCascade
                | PendingOp::EndSpotShadowTile
                | PendingOp::EndEnvProbeFace
                | PendingOp::EndSideMirror
                | PendingOp::EndPrepass
                | PendingOp::EndPostSsr1x
                | PendingOp::EndCabMsaa => {
                    idx += 1;
                }
                PendingOp::BeginPrepass { clear } => {
                    let clear = *clear;
                    idx += 1;
                    let start = idx;
                    while idx < ops.len()
                        && matches!(
                            ops[idx],
                            PendingOp::DrawPrepass { .. } | PendingOp::CullClusteredView { .. }
                        )
                    {
                        idx += 1;
                    }
                    let end = idx;
                    let closed = idx < ops.len() && matches!(ops[idx], PendingOp::EndPrepass);
                    if closed {
                        idx += 1;
                    }
                    segments.push(PlannedSegment::Prepass {
                        clear,
                        closed,
                        start,
                        end,
                    });
                }
                PendingOp::DrawPrepass { .. } => {
                    idx += 1;
                }
                PendingOp::DepthResolve => {
                    segments.push(PlannedSegment::DepthResolve);
                    idx += 1;
                }
                PendingOp::ExecuteGtao => {
                    segments.push(PlannedSegment::ExecuteGtao);
                    idx += 1;
                }
                PendingOp::ExecuteSsr {
                    ssr_index,
                    run_raymarch,
                    run_composite,
                } => {
                    segments.push(PlannedSegment::ExecuteSsr {
                        ssr_index: *ssr_index,
                        run_raymarch: *run_raymarch,
                        run_composite: *run_composite,
                    });
                    idx += 1;
                }
                PendingOp::BeginPostSsr1x => {
                    idx += 1;
                    let start = idx;
                    while idx < ops.len()
                        && matches!(
                            ops[idx],
                            PendingOp::ClearPostSsr1x { .. }
                                | PendingOp::DrawPostSsr1x { .. }
                                | PendingOp::DrawPostSsr1x2D { .. }
                                | PendingOp::CullClusteredView { .. }
                        )
                    {
                        if let PendingOp::ClearPostSsr1x { flags, .. } = &ops[idx]
                            && flags.color
                        {
                            stats.color_clears += 1;
                        }
                        idx += 1;
                    }
                    let end = idx;
                    let closed = idx < ops.len() && matches!(ops[idx], PendingOp::EndPostSsr1x);
                    if closed {
                        idx += 1;
                    }
                    if let Some(PlannedSegment::PostSsr1xPass {
                        closed: prev_closed,
                        end: prev_end,
                        ..
                    }) = segments.last_mut()
                    {
                        // Coalesce adjacent `1x` `PostSsr1xPass` segments with zero intervening
                        // segments (never crossing `CaptureGlassRefraction`, `CabMsaaPass`,
                        // `ExecuteSsr`, `LdrPass`, or `ScenePass`).
                        *prev_end = end;
                        *prev_closed = closed;
                    } else {
                        segments.push(PlannedSegment::PostSsr1xPass { closed, start, end });
                    }
                }
                PendingOp::ClearPostSsr1x { .. }
                | PendingOp::DrawPostSsr1x { .. }
                | PendingOp::DrawPostSsr1x2D { .. } => {
                    idx += 1;
                }
                PendingOp::BeginCabMsaa { clear } => {
                    let clear = *clear;
                    idx += 1;
                    let start = idx;
                    while idx < ops.len()
                        && matches!(
                            ops[idx],
                            PendingOp::ClearCabMsaa { .. }
                                | PendingOp::DrawCabMsaa { .. }
                                | PendingOp::DrawCabMsaa2D { .. }
                                | PendingOp::CullClusteredView { .. }
                        )
                    {
                        idx += 1;
                    }
                    let end = idx;
                    let closed = idx < ops.len() && matches!(ops[idx], PendingOp::EndCabMsaa);
                    if closed {
                        idx += 1;
                    }
                    segments.push(PlannedSegment::CabMsaaPass {
                        clear,
                        closed,
                        start,
                        end,
                    });
                }
                PendingOp::ClearCabMsaa { .. }
                | PendingOp::DrawCabMsaa { .. }
                | PendingOp::DrawCabMsaa2D { .. } => {
                    idx += 1;
                }
                PendingOp::BeginEnvProbeFace {
                    face,
                    clear,
                    clear_color,
                } => {
                    let face = *face;
                    let clear = *clear;
                    let clear_color = *clear_color;
                    idx += 1;
                    let start = idx;
                    while idx < ops.len()
                        && matches!(
                            ops[idx],
                            PendingOp::ClearEnvProbe { .. }
                                | PendingOp::DrawEnvProbe { .. }
                                | PendingOp::CullClusteredView { .. }
                        )
                    {
                        idx += 1;
                    }
                    let end = idx;
                    let closed = idx < ops.len() && matches!(ops[idx], PendingOp::EndEnvProbeFace);
                    if closed {
                        idx += 1;
                    }
                    segments.push(PlannedSegment::EnvProbeFacePass {
                        face,
                        clear,
                        closed,
                        clear_color,
                        start,
                        end,
                    });
                }
                PendingOp::ClearEnvProbe { .. } | PendingOp::DrawEnvProbe { .. } => {
                    idx += 1;
                }
                PendingOp::GenerateEnvProbeMips { face } => {
                    segments.push(PlannedSegment::GenerateEnvProbeMips { face: *face });
                    idx += 1;
                }
                PendingOp::BeginSideMirror {
                    slot,
                    clear,
                    clear_color,
                } => {
                    let slot = *slot;
                    let clear = *clear;
                    let clear_color = *clear_color;
                    idx += 1;
                    let start = idx;
                    while idx < ops.len()
                        && matches!(
                            ops[idx],
                            PendingOp::ClearEnvProbe { .. }
                                | PendingOp::DrawEnvProbe { .. }
                                | PendingOp::CullClusteredView { .. }
                        )
                    {
                        idx += 1;
                    }
                    let end = idx;
                    let closed = idx < ops.len() && matches!(ops[idx], PendingOp::EndSideMirror);
                    if closed {
                        idx += 1;
                    }
                    segments.push(PlannedSegment::SideMirrorPass {
                        slot,
                        clear,
                        closed,
                        clear_color,
                        start,
                        end,
                    });
                }
                PendingOp::ResolveSideMirror { slot } => {
                    segments.push(PlannedSegment::ResolveSideMirror { slot: *slot });
                    idx += 1;
                }
                PendingOp::BeginSpotShadowTile { .. } => {
                    let full_clear =
                        core::mem::take(&mut self.spot_shadow_targets.atlas_needs_full_clear);
                    let start = idx;
                    while idx < ops.len()
                        && matches!(
                            ops[idx],
                            PendingOp::BeginSpotShadowTile { .. }
                                | PendingOp::DrawShadow { .. }
                                | PendingOp::EndSpotShadowTile
                                | PendingOp::CullClusteredView { .. }
                        )
                    {
                        idx += 1;
                    }
                    segments.push(PlannedSegment::ShadowSpotPass {
                        full_clear,
                        start,
                        end: idx,
                    });
                }
                PendingOp::BeginShadowCascade {
                    layer,
                    clear,
                    pass_ub_off,
                } => {
                    let layer = *layer;
                    let clear = *clear;
                    let pass_ub_off = *pass_ub_off;
                    idx += 1;
                    let start = idx;
                    while idx < ops.len()
                        && matches!(
                            ops[idx],
                            PendingOp::DrawShadow { .. } | PendingOp::CullClusteredView { .. }
                        )
                    {
                        idx += 1;
                    }
                    let end = idx;
                    if idx < ops.len() && matches!(ops[idx], PendingOp::EndShadowCascade) {
                        idx += 1;
                    }
                    segments.push(PlannedSegment::ShadowCascadePass {
                        layer,
                        clear,
                        pass_ub_off,
                        start,
                        end,
                    });
                }
                PendingOp::DrawShadow { .. } => {
                    idx += 1;
                }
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
                            stats.color_clears += 1;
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
                            stats.color_clears += 1;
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
                            PendingOp::ClearSubRect { .. }
                                | PendingOp::DrawScene { .. }
                                | PendingOp::DrawHdr2D { .. }
                                | PendingOp::CullClusteredView { .. }
                        )
                    {
                        if let PendingOp::ClearSubRect { flags, .. } = &ops[idx]
                            && flags.color
                        {
                            stats.color_clears += 1;
                        }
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

        self.profiler.begin_flush(&self.device);

        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("openkor-flush-enc"),
            });

        // Hoist all queued clustered light-culling dispatches into ONE compute pass before any
        // `ScenePass` so main world + mirrors + cab stay inside a single TBDR render pass.
        if !cull_offsets.is_empty() && self.buffers.compute_bg.is_some() {
            self.pipeline.ensure_light_cull_pipeline(&self.device);
        }
        if !cull_offsets.is_empty()
            && let Some(compute_bg) = &self.buffers.compute_bg
        {
            let cull_ts = self.profiler.reserve_pass_timestamps("LightCull");
            let cull_start = std::time::Instant::now();
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("openkor-light-cull-pass"),
                    timestamp_writes: self.profiler.compute_timestamp_writes(cull_ts),
                });
                cpass.set_pipeline(
                    self.pipeline
                        .light_cull_pipeline
                        .as_ref()
                        .expect("light cull pipeline ensured above"),
                );
                for &off in &cull_offsets {
                    cpass.set_bind_group(0, compute_bg, &[off]);
                    cpass.dispatch_workgroups(
                        CLUSTER_DIM_X / 4,
                        CLUSTER_DIM_Y / 4,
                        CLUSTER_DIM_Z / 4,
                    );
                }
            }
            self.profiler
                .record_cpu_pass("LightCull", cull_start.elapsed());
        }

        #[derive(Clone, Copy)]
        enum FusedPostSsrPrelude {
            SsrComposite(usize),
            CabComposite,
        }
        let mut pending_post_ssr_prelude: Option<FusedPostSsrPrelude> = None;

        let has_msaa = self.targets.scene_hdr_msaa.is_some();
        for seg_idx in 0..segments.len() {
            match segments[seg_idx] {
                PlannedSegment::ShadowCascadePass {
                    layer,
                    clear,
                    pass_ub_off,
                    start,
                    end,
                } => {
                    self.pipeline.ensure_shadow_pipelines(&self.device);
                    let ts_token = self.profiler.reserve_pass_timestamps(SHADOW_CSM_PASS_LABEL);
                    let cpu_start = std::time::Instant::now();
                    self.encode_shadow_cascade_pass(
                        &mut encoder,
                        layer,
                        clear,
                        pass_ub_off,
                        &ops[start..end],
                        ts_token,
                        &mut stats,
                    );
                    self.profiler
                        .record_cpu_pass(SHADOW_CSM_PASS_LABEL, cpu_start.elapsed());
                }
                PlannedSegment::ShadowSpotPass {
                    full_clear,
                    start,
                    end,
                } => {
                    self.pipeline.ensure_shadow_pipelines(&self.device);
                    let ts_token = self
                        .profiler
                        .reserve_pass_timestamps(SHADOW_SPOT_PASS_LABEL);
                    let cpu_start = std::time::Instant::now();
                    self.encode_spot_shadow_pass(
                        &mut encoder,
                        full_clear,
                        &ops[start..end],
                        ts_token,
                        &mut stats,
                    );
                    self.profiler
                        .record_cpu_pass(SHADOW_SPOT_PASS_LABEL, cpu_start.elapsed());
                }
                PlannedSegment::EnvProbeFacePass {
                    face,
                    clear,
                    closed,
                    clear_color,
                    start,
                    end,
                } => {
                    let ts_token = self.profiler.reserve_pass_timestamps(ENV_PROBE_PASS_LABEL);
                    let cpu_start = std::time::Instant::now();
                    self.encode_env_probe_face_pass(
                        &mut encoder,
                        face,
                        clear,
                        closed,
                        clear_color,
                        &ops[start..end],
                        ts_token,
                        &mut stats,
                    );
                    self.profiler
                        .record_cpu_pass(ENV_PROBE_PASS_LABEL, cpu_start.elapsed());
                }
                PlannedSegment::GenerateEnvProbeMips { face } => {
                    let cpu_start = std::time::Instant::now();
                    self.encode_env_probe_mips(&mut encoder, face);
                    self.profiler
                        .record_cpu_pass(ENV_PROBE_PASS_LABEL, cpu_start.elapsed());
                }
                PlannedSegment::SideMirrorPass {
                    slot,
                    clear,
                    closed,
                    clear_color,
                    start,
                    end,
                } => {
                    let ts_token = self
                        .profiler
                        .reserve_pass_timestamps(SIDE_MIRROR_PASS_LABEL);
                    let cpu_start = std::time::Instant::now();
                    self.encode_side_mirror_pass(
                        &mut encoder,
                        slot,
                        clear,
                        closed,
                        clear_color,
                        &ops[start..end],
                        ts_token,
                        &mut stats,
                    );
                    self.profiler
                        .record_cpu_pass(SIDE_MIRROR_PASS_LABEL, cpu_start.elapsed());
                }
                PlannedSegment::ResolveSideMirror { slot } => {
                    let ts_token = self
                        .profiler
                        .reserve_pass_timestamps(SIDE_MIRROR_PASS_LABEL);
                    let cpu_start = std::time::Instant::now();
                    self.encode_resolve_side_mirror(&mut encoder, slot, ts_token);
                    self.profiler
                        .record_cpu_pass(SIDE_MIRROR_PASS_LABEL, cpu_start.elapsed());
                }
                PlannedSegment::Prepass {
                    clear,
                    closed,
                    start,
                    end,
                } => {
                    let ts_token = self.profiler.reserve_pass_timestamps(PREPASS_PASS_LABEL);
                    let cpu_start = std::time::Instant::now();
                    self.encode_prepass(
                        &mut encoder,
                        clear,
                        closed,
                        &ops[start..end],
                        ts_token,
                        &mut stats,
                    );
                    self.profiler
                        .record_cpu_pass(PREPASS_PASS_LABEL, cpu_start.elapsed());
                    self.depth_valid = true;
                    if !has_msaa {
                        self.depth_1x_valid = true;
                    }
                }
                PlannedSegment::DepthResolve => {
                    if has_msaa {
                        self.pipeline.ensure_depth_resolve_pipeline(&self.device);
                        let ts_token = self
                            .profiler
                            .reserve_pass_timestamps(DEPTH_RESOLVE_PASS_LABEL);
                        let cpu_start = std::time::Instant::now();
                        self.encode_depth_resolve(&mut encoder, ts_token);
                        self.profiler
                            .record_cpu_pass(DEPTH_RESOLVE_PASS_LABEL, cpu_start.elapsed());
                        self.depth_1x_valid = true;
                    }
                }
                PlannedSegment::ExecuteGtao => {
                    if self.targets.ao.is_some() {
                        self.pipeline.ensure_gtao_pipelines(&self.device);
                    }
                    self.encode_gtao_passes(&mut encoder);
                }
                PlannedSegment::ExecuteSsr {
                    ssr_index,
                    run_raymarch,
                    run_composite,
                } => {
                    if self.targets.ssr.is_some() && (run_raymarch || run_composite) {
                        self.pipeline.ensure_ssr_pipelines(&self.device);
                    }
                    let fuse_composite = run_composite
                        && self.targets.ssr.is_some()
                        && matches!(
                            segments.get(seg_idx + 1),
                            Some(PlannedSegment::PostSsr1xPass { .. })
                        );
                    self.encode_ssr_passes(
                        &mut encoder,
                        ssr_index as usize,
                        run_raymarch,
                        run_composite && !fuse_composite,
                    );
                    if fuse_composite {
                        pending_post_ssr_prelude =
                            Some(FusedPostSsrPrelude::SsrComposite(ssr_index as usize));
                        stats.fused_composite_passes += 1;
                    }
                }
                PlannedSegment::PostSsr1xPass { closed, start, end } => {
                    let fused_prelude = pending_post_ssr_prelude.take();
                    if fused_prelude.is_some() && self.targets.ssr.is_some() {
                        self.pipeline.ensure_ssr_pipelines(&self.device);
                    }
                    let mut depth_store = wgpu::StoreOp::Store;
                    if closed {
                        let mut keep_depth_1x = false;
                        let mut saw_discard_end = false;
                        for s in &segments[(seg_idx + 1)..] {
                            match s {
                                PlannedSegment::PostSsr1xPass { .. }
                                | PlannedSegment::ExecuteSsr { .. } => {
                                    keep_depth_1x = true;
                                    break;
                                }
                                PlannedSegment::LdrPass {
                                    has_discard_hdr_resolve: true,
                                    ..
                                }
                                | PlannedSegment::Prepass { .. } => {
                                    saw_discard_end = true;
                                    break;
                                }
                                PlannedSegment::ScenePass { depth_load, .. } => {
                                    if !has_msaa && matches!(depth_load, wgpu::LoadOp::Load) {
                                        keep_depth_1x = true;
                                    } else {
                                        saw_discard_end = true;
                                    }
                                    break;
                                }
                                _ => {}
                            }
                        }
                        if !keep_depth_1x && (saw_discard_end || discard_transient_end) {
                            depth_store = wgpu::StoreOp::Discard;
                        }
                    }
                    let depth_load = if self.depth_1x_valid {
                        wgpu::LoadOp::Load
                    } else {
                        wgpu::LoadOp::Clear(REVERSED_Z_FAR)
                    };
                    let ts_token = self
                        .profiler
                        .reserve_pass_timestamps(POST_SSR_1X_PASS_LABEL);
                    let cpu_start = std::time::Instant::now();
                    self.encode_post_ssr_1x_pass(
                        &mut encoder,
                        depth_load,
                        depth_store,
                        fused_prelude.map(|p| match p {
                            FusedPostSsrPrelude::SsrComposite(i) => (true, i),
                            FusedPostSsrPrelude::CabComposite => (false, 0),
                        }),
                        &ops[start..end],
                        ts_token,
                        &mut stats,
                    );
                    self.profiler
                        .record_cpu_pass(POST_SSR_1X_PASS_LABEL, cpu_start.elapsed());
                    self.depth_1x_valid = depth_store == wgpu::StoreOp::Store;
                    if !has_msaa {
                        self.depth_valid = self.depth_1x_valid;
                    }
                }
                PlannedSegment::CabMsaaPass {
                    clear,
                    closed,
                    start,
                    end,
                } => {
                    let ts_token = self.profiler.reserve_pass_timestamps(CAB_3D_PASS_LABEL);
                    let cpu_start = std::time::Instant::now();
                    self.encode_cab_msaa_pass(
                        &mut encoder,
                        clear,
                        closed,
                        &ops[start..end],
                        ts_token,
                        &mut stats,
                    );
                    self.profiler
                        .record_cpu_pass(CAB_3D_PASS_LABEL, cpu_start.elapsed());
                    if closed {
                        self.msaa_color_valid = false;
                        self.depth_valid = false;
                        let has_cab_1x = self
                            .targets
                            .ssr
                            .as_ref()
                            .and_then(|s| s.cab_1x.as_ref())
                            .is_some();
                        let fuse_cab = has_cab_1x
                            && matches!(
                                segments.get(seg_idx + 1),
                                Some(PlannedSegment::PostSsr1xPass { .. })
                            );
                        if fuse_cab {
                            pending_post_ssr_prelude = Some(FusedPostSsrPrelude::CabComposite);
                            stats.fused_composite_passes += 1;
                        } else {
                            if has_cab_1x {
                                self.pipeline.ensure_ssr_pipelines(&self.device);
                            }
                            let comp_ts = self.profiler.reserve_pass_timestamps(CAB_3D_PASS_LABEL);
                            let comp_start = std::time::Instant::now();
                            self.encode_cab_composite_pass(&mut encoder, comp_ts);
                            self.profiler
                                .record_cpu_pass(CAB_3D_PASS_LABEL, comp_start.elapsed());
                        }
                    } else {
                        self.msaa_color_valid = true;
                        self.depth_valid = true;
                    }
                }
                PlannedSegment::SnapshotScene => {
                    if let Some((grab_tex, _, gw, gh, _)) = &self.targets.grabbed_scene
                        && *gw == self.targets.scene_width
                        && *gh == self.targets.scene_height
                    {
                        encoder.copy_texture_to_texture(
                            wgpu::TexelCopyTextureInfo {
                                texture: &self.targets.scene_ldr,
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
                                width: self.targets.scene_width,
                                height: self.targets.scene_height,
                                depth_or_array_layers: 1,
                            },
                        );
                    }
                }
                PlannedSegment::CaptureGlassRefraction {
                    target,
                    uniform_offset,
                } => {
                    let can_refract = matches!(
                        (&self.targets.glass_env_target, self.get_texture(target), &self.buffers.blit_ub),
                        (Some((_, _, ew, eh, efmt)), Some(dst), Some(_))
                            if dst.width == *ew && dst.height == *eh && dst.format == *efmt
                    );
                    if can_refract {
                        let ts_token = self.profiler.reserve_pass_timestamps("GlassRefract");
                        let cpu_start = std::time::Instant::now();
                        if let Some((env_tex, env_view, ew, eh, efmt)) =
                            &self.targets.glass_env_target
                            && let Some(dst) = self.get_texture(target)
                            && let Some((_, _, ub_bg)) = &self.buffers.blit_ub
                        {
                            let refract_pl = if efmt.has_srgb_suffix() {
                                &self.pipeline.blit_glass_srgb_pipeline
                            } else {
                                &self.pipeline.blit_readback_pipeline
                            };
                            {
                                let mut pass =
                                    encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                                        label: Some("openkor-glass-refract-pass"),
                                        color_attachments: &[Some(
                                            wgpu::RenderPassColorAttachment {
                                                view: env_view,
                                                depth_slice: None,
                                                resolve_target: None,
                                                ops: wgpu::Operations {
                                                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                                    store: wgpu::StoreOp::Store,
                                                },
                                            },
                                        )],
                                        depth_stencil_attachment: None,
                                        timestamp_writes: self.profiler.timestamp_writes(ts_token),
                                        occlusion_query_set: None,
                                        multiview_mask: None,
                                    });
                                pass.set_viewport(0.0, 0.0, *ew as f32, *eh as f32, 0.0, 1.0);
                                pass.set_scissor_rect(0, 0, *ew, *eh);
                                pass.set_pipeline(refract_pl);
                                pass.set_bind_group(0, ub_bg, &[uniform_offset]);
                                pass.set_bind_group(1, &self.targets.scene_hdr_blit_bg, &[]);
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
                        self.profiler
                            .record_cpu_pass("GlassRefract", cpu_start.elapsed());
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
                        PostSsrStage,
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
                            }
                            | PlannedSegment::Prepass { .. } => {
                                outcome = NextHdrOutcome::DiscardBoth;
                                break;
                            }
                            PlannedSegment::ExecuteSsr { .. }
                            | PlannedSegment::PostSsr1xPass { .. }
                            | PlannedSegment::CabMsaaPass { .. } => {
                                outcome = NextHdrOutcome::PostSsrStage;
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
                            | NextHdrOutcome::PostSsrStage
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
                        NextHdrOutcome::PostSsrStage => {
                            // At `msaa > 1`, `scene_depth_1x` already holds resolved Prepass depth
                            // so MSAA `scene_depth` discards cleanly; at `1×`, `scene_depth` IS
                            // the depth texture bound by Pass 6 SSR & Pass 7 and MUST store.
                            if has_msaa {
                                wgpu::StoreOp::Discard
                            } else {
                                wgpu::StoreOp::Store
                            }
                        }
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
                        let seed_ts = self.profiler.reserve_pass_timestamps("MsaaSeed");
                        let seed_start = std::time::Instant::now();
                        self.encode_msaa_seed_pass(&mut encoder, seed_depth_ops, seed_ts);
                        self.profiler
                            .record_cpu_pass("MsaaSeed", seed_start.elapsed());
                        stats.msaa_seed_blits += 1;
                        self.msaa_color_valid = true;
                    }
                    if matches!(depth_load, wgpu::LoadOp::Load) && !self.depth_valid {
                        depth_load = wgpu::LoadOp::Clear(REVERSED_Z_FAR);
                    }

                    let scene_ts = self.profiler.reserve_pass_timestamps("SceneHDR");
                    let scene_start = std::time::Instant::now();
                    self.encode_scene_pass(
                        &mut encoder,
                        color_load,
                        color_store,
                        depth_load,
                        depth_store,
                        &ops[start..end],
                        scene_ts,
                        &mut stats,
                    );
                    self.profiler
                        .record_cpu_pass("SceneHDR", scene_start.elapsed());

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
                    if self
                        .render_debug_tiles
                        .contains(RenderDebugView::ShadowAtlas)
                        && self.spot_shadow_targets.active.is_some()
                    {
                        self.pipeline
                            .ensure_spot_atlas_preview_pipeline(&self.device);
                    }
                    let starts_with_resolve =
                        start < end && matches!(ops[start], PendingOp::ResolveHdrToLdr { .. });
                    if starts_with_resolve {
                        if self.bloom_enabled
                            && self.render_debug_tiles.is_empty()
                            && !self.magenta_clear_mode
                        {
                            self.sync_bloom_targets();
                        }
                        let run_bloom =
                            self.effective_bloom_active() && self.targets.bloom.is_some();
                        if run_bloom {
                            self.pipeline.ensure_bloom_pipelines(&self.device);
                            self.encode_bloom_passes(&mut encoder);
                        }
                        let overexposure_active = self
                            .render_debug_tiles
                            .contains(RenderDebugView::Overexposure);
                        if overexposure_active {
                            let words = pack_resolve_post_uniforms_with_debug(
                                0.0,
                                false,
                                self.render_debug_tiles.count,
                                self.render_debug_tiles.packed_views(),
                            );
                            self.queue.write_buffer(
                                &self.resolve_post_ub,
                                u64::from(self.resolve_post_ub_stride) * 4,
                                bytemuck::cast_slice(&words),
                            );
                        }
                        if self.effective_fxaa_active() {
                            self.ensure_fxaa_target();
                            self.pipeline.ensure_fxaa_pipeline(&self.device);
                            let res_ts = self.profiler.reserve_pass_timestamps("Resolve");
                            let res_start = std::time::Instant::now();
                            self.encode_resolve_for_fxaa_pass(&mut encoder, run_bloom, res_ts);
                            self.profiler
                                .record_cpu_pass("Resolve", res_start.elapsed());

                            let fxaa_ts = self.profiler.reserve_pass_timestamps(FXAA_PASS_LABEL);
                            let fxaa_start = std::time::Instant::now();
                            self.encode_fxaa_pass(&mut encoder, fxaa_ts);
                            self.profiler
                                .record_cpu_pass(FXAA_PASS_LABEL, fxaa_start.elapsed());

                            if start + 1 < end {
                                let ui_ts = self.profiler.reserve_pass_timestamps("LdrUI");
                                let ui_start = std::time::Instant::now();
                                self.encode_ldr_pass(
                                    &mut encoder,
                                    wgpu::LoadOp::Load,
                                    false,
                                    &ops[(start + 1)..end],
                                    ui_ts,
                                );
                                self.profiler.record_cpu_pass("LdrUI", ui_start.elapsed());
                            }
                        } else {
                            let ldr_ts = self.profiler.reserve_pass_timestamps("Resolve+UI");
                            let ldr_start = std::time::Instant::now();
                            self.encode_ldr_pass(
                                &mut encoder,
                                color_load,
                                run_bloom,
                                &ops[start..end],
                                ldr_ts,
                            );
                            self.profiler
                                .record_cpu_pass("Resolve+UI", ldr_start.elapsed());
                        }
                    } else {
                        let ldr_ts = self.profiler.reserve_pass_timestamps("LdrUI");
                        let ldr_start = std::time::Instant::now();
                        self.encode_ldr_pass(
                            &mut encoder,
                            color_load,
                            false,
                            &ops[start..end],
                            ldr_ts,
                        );
                        self.profiler.record_cpu_pass("LdrUI", ldr_start.elapsed());
                    }
                }
            }
        }

        self.profiler.resolve_before_submit(&mut encoder);
        if let Some((frame, surf_format)) = present_target {
            self.encode_present_blit_pass(&mut encoder, frame, surf_format, false);
        }
        self.queue.submit(core::iter::once(encoder.finish()));
        self.profiler.after_submit(&self.device);
        self.staging.clear();
        self.last_frame_uniform = None;
        self.last_mat_uniform = None;
        self.clustered_view_slots = 0;
        self.submit_epoch = self.submit_epoch.wrapping_add(1).max(1);
        self.last_flush_stats = stats;
        self.frame_accum_stats.accumulate(stats);
        self.frame_flush_count = self.frame_flush_count.saturating_add(1);

        // Mid-frame flush recovery: mark any open Clustered/ForwardHemi view or shadow cascade
        // unstaged so the next draw resumes cleanly (shadow cascades resume with LoadOp::Load).
        if discard_transient_end {
            self.active_lighting_view = None;
            self.active_shadow_pass = None;
            self.active_env_probe_face = None;
            self.active_side_mirror = None;
            self.active_render_phase = ActiveRenderPhase::Scene;
        } else {
            if let Some(active) = &mut self.active_lighting_view {
                match active {
                    ActiveLightingView::Clustered(c) => c.staged = false,
                    ActiveLightingView::ForwardHemi(f) => f.staged = false,
                }
            }
            match &mut self.active_shadow_pass {
                Some(ActiveShadowPass::Csm(cascade)) if cascade.staged => {
                    cascade.staged = false;
                    cascade.needs_clear = false;
                }
                Some(ActiveShadowPass::Spot(tile)) if tile.staged => {
                    tile.staged = false;
                    tile.needs_tile_clear = false;
                }
                _ => {}
            }
            if let Some(face) = &mut self.active_env_probe_face
                && face.staged
            {
                face.staged = false;
                face.needs_clear = false;
            }
            if let Some(mirror) = &mut self.active_side_mirror
                && mirror.staged
            {
                mirror.staged = false;
                mirror.needs_clear = false;
            }
            match &mut self.active_render_phase {
                ActiveRenderPhase::Scene => {}
                ActiveRenderPhase::Prepass {
                    staged,
                    needs_clear,
                } if *staged => {
                    *staged = false;
                    *needs_clear = false;
                }
                ActiveRenderPhase::PostSsr1x { staged } if *staged => {
                    *staged = false;
                }
                ActiveRenderPhase::CabMsaa {
                    staged,
                    needs_clear,
                } if *staged => {
                    *staged = false;
                    *needs_clear = false;
                }
                _ => {}
            }
        }
    }

    /// Flushes pending rendering (auto-resolving `scene_hdr` → `scene_ldr` if dirty and
    /// discarding transient MSAA color and depth tiles on the final scene pass) and presents
    /// `scene_ldr` to the attached swapchain surface.
    ///
    /// In offscreen mode (or while surface is suspended/paused), flushes pending GPU work and
    /// returns `Ok(())`.
    pub fn present(&mut self) -> Result<(), RenderError> {
        self.last_present_acquire_ms = 0.0;
        self.active_lighting_view = None;
        self.active_shadow_pass = None;
        self.active_env_probe_face = None;
        self.active_side_mirror = None;
        self.end_active_render_phase();
        self.prepass_ready_this_frame = false;
        self.ao_ready_this_frame = false;
        self.auto_resolve_hdr_if_dirty(true);

        let active_surf_format = self
            .surface
            .as_ref()
            .filter(|s| !s.paused)
            .map(|s| s.config.format);

        // Pre-cache present PSO before acquiring a swapchain drawable so PSO compilation never
        // holds a live drawable.
        if let Some(surf_format) = active_surf_format {
            let _ = self
                .pipeline
                .ensure_present_pipeline(&self.device, surf_format);
        }

        let acquired = if let Some(surf_format) = active_surf_format {
            let acq_start = std::time::Instant::now();
            let res = {
                let active = self.surface.as_ref().expect("active surface checked");
                acquire_surface_frame(&self.device, &active.surface, &active.config)
            };
            self.last_present_acquire_ms = acq_start.elapsed().as_secs_f64() as f32 * 1000.0;
            Some((surf_format, res))
        } else {
            None
        };

        let present_outcome = match acquired {
            Some((surf_format, Ok(Some((frame, suboptimal))))) => {
                self.flush_internal_with_present(true, Some((&frame, surf_format)));
                Ok(Some((frame, suboptimal)))
            }
            Some((_, Ok(None))) => {
                self.flush_internal_with_present(true, None);
                Ok(None)
            }
            Some((_, Err(err))) => {
                self.flush_internal_with_present(true, None);
                Err(err)
            }
            None => {
                self.flush_internal_with_present(true, None);
                Ok(None)
            }
        };

        self.profiler.mark_frame_complete();
        self.last_frame_stats = self.frame_accum_stats;
        self.last_frame_flush_count = self.frame_flush_count;
        self.last_frame_staged_vertex_bytes = self.frame_staged_vertex_bytes;
        self.frame_accum_stats = PassStoreStats::default();
        self.frame_flush_count = 0;
        self.frame_staged_vertex_bytes = 0;
        self.prev_view_proj = self.curr_view_proj;
        self.prev_cam_world_pos = self.curr_cam_world_pos;
        self.prev_cam_fwd = self.curr_cam_fwd;
        self.has_prev_camera_pose = self.primary_view_proj_latched;
        self.primary_view_proj_latched = false;
        self.frame_index = self.frame_index.wrapping_add(1);

        let Some((frame, suboptimal)) = present_outcome? else {
            return Ok(());
        };
        self.queue.present(frame);
        if suboptimal && let Some(active) = self.surface.as_ref() {
            active.surface.configure(&self.device, &active.config);
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Internal helpers
    // -----------------------------------------------------------------------

    fn encode_present_blit_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        frame: &wgpu::SurfaceTexture,
        surf_format: wgpu::TextureFormat,
        is_splash: bool,
    ) {
        let linearize_srgb = surf_format.has_srgb_suffix();
        let ub_offset = if linearize_srgb {
            self.identity_present_srgb_blit_offset
        } else {
            self.identity_present_blit_offset
        };
        let view = frame
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());
        let (_, pipeline) = self
            .pipeline
            .present_pipelines
            .iter()
            .find(|(f, _)| *f == surf_format)
            .expect("present pipeline cached");
        let src_bg = if is_splash {
            &self.splash.as_ref().expect("splash active").blit_bg
        } else {
            &self.targets.scene_ldr_blit_bg
        };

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
        pass.set_bind_group(0, &self.identity_blit_bg, &[ub_offset]);
        pass.set_bind_group(1, src_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    pub(super) fn present_splash_frame(
        &mut self,
        frame: wgpu::SurfaceTexture,
        surf_format: wgpu::TextureFormat,
    ) {
        let _ = self
            .pipeline
            .ensure_present_pipeline(&self.device, surf_format);
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("openkor-splash-enc"),
            });
        self.encode_present_blit_pass(&mut encoder, &frame, surf_format, true);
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
        ts_token: Option<(usize, u32, u32)>,
    ) {
        let (Some((_, msaa_view)), Some(pipeline)) = (
            &self.targets.scene_hdr_msaa,
            &self.pipeline.blit_hdr_msaa_pipeline,
        ) else {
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
                view: &self.targets.scene_depth_view,
                depth_ops: Some(depth_ops),
                stencil_ops: None,
            }),
            timestamp_writes: self.profiler.timestamp_writes(ts_token),
            ..Default::default()
        });
        pass.set_viewport(
            0.0,
            0.0,
            self.targets.hdr_width as f32,
            self.targets.hdr_height as f32,
            0.0,
            1.0,
        );
        pass.set_scissor_rect(0, 0, self.targets.hdr_width, self.targets.hdr_height);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.identity_blit_bg, &[self.identity_hdr_blit_offset]);
        pass.set_bind_group(1, &self.targets.scene_hdr_blit_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_scene_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_load: wgpu::LoadOp<wgpu::Color>,
        color_store: wgpu::StoreOp,
        depth_load: wgpu::LoadOp<f32>,
        depth_store: wgpu::StoreOp,
        ops: &[PendingOp],
        ts_token: Option<(usize, u32, u32)>,
        stats: &mut PassStoreStats,
    ) {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum BoundBuf {
            Staging3D,
            Staging2D,
            Static(StaticBufferId),
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum PassPipeline {
            None,
            Scene(ScenePipelineKey),
            Hdr2D(bool),
            Clear,
        }

        let (color_view, resolve_target) =
            if let Some((_, msaa_view)) = &self.targets.scene_hdr_msaa {
                (msaa_view, Some(&self.targets.scene_hdr_view))
            } else {
                (&self.targets.scene_hdr_view, None)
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
                view: &self.targets.scene_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: depth_load,
                    store: depth_store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: self.profiler.timestamp_writes(ts_token),
            ..Default::default()
        });

        let mut last_pipeline = PassPipeline::None;
        let mut last_frame_off: Option<u32> = None;
        let mut last_mat_off: Option<u32> = None;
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
                        (true, true) => &self.pipeline.clear_both_pipeline,
                        (true, false) => &self.pipeline.clear_color_pipeline,
                        (false, true) => &self.pipeline.clear_depth_pipeline,
                        (false, false) => continue,
                    };
                    pass.set_viewport(
                        0.0,
                        0.0,
                        self.targets.hdr_width as f32,
                        self.targets.hdr_height as f32,
                        0.0,
                        1.0,
                    );
                    pass.set_scissor_rect(scissor.x, scissor.y, scissor.width, scissor.height);
                    pass.set_pipeline(pl);
                    pass.set_bind_group(0, clear_bg, &[*uniform_offset]);
                    pass.draw(0..3, 0..1);
                    // Incompatible group(0) layout disturbs group(1)/(2) under Vulkan/WebGPU rules.
                    last_pipeline = PassPipeline::Clear;
                    last_frame_off = None;
                    last_mat_off = None;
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
                    frame_uniform_offset,
                    mat_uniform_offset,
                    object_index,
                    instance_count,
                    geometry,
                } => {
                    let (Some(pl), Some(tbg), Some(frame_bg), Some(obj_mat_bg)) = (
                        self.pipeline.scene_pipelines.get(pipeline_key),
                        self.tex_bind_groups.get(tex_bg_key),
                        &self.buffers.frame_bg,
                        &self.buffers.obj_mat_bg,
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
                                Some((ib, BoundBuf::Staging3D, first_idx, idx_count))
                            } else {
                                None
                            };
                            (vb, BoundBuf::Staging3D, ib, (first_vertex, vertex_count))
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
                    let switching_layout = !matches!(last_pipeline, PassPipeline::Scene(_));
                    if last_pipeline != PassPipeline::Scene(*pipeline_key) {
                        pass.set_pipeline(pl);
                        last_pipeline = PassPipeline::Scene(*pipeline_key);
                    }
                    if switching_layout || last_frame_off != Some(*frame_uniform_offset) {
                        pass.set_bind_group(0, frame_bg, &[*frame_uniform_offset]);
                        last_frame_off = Some(*frame_uniform_offset);
                    }
                    if switching_layout || last_tex_bg != Some(*tex_bg_key) {
                        pass.set_bind_group(1, tbg, &[]);
                        last_tex_bg = Some(*tex_bg_key);
                    }
                    if switching_layout || last_mat_off != Some(*mat_uniform_offset) {
                        pass.set_bind_group(2, obj_mat_bg, &[*mat_uniform_offset]);
                        last_mat_off = Some(*mat_uniform_offset);
                    }
                    if last_vb != Some(vb_tag) {
                        pass.set_vertex_buffer(0, vb_buf.slice(..));
                        last_vb = Some(vb_tag);
                    }
                    let inst = *object_index..(*object_index + *instance_count);
                    if let Some((ib_buf, ib_tag, first_idx, idx_count)) = ib_info {
                        if last_ib != Some(ib_tag) {
                            pass.set_index_buffer(ib_buf.slice(..), wgpu::IndexFormat::Uint32);
                            last_ib = Some(ib_tag);
                        }
                        // Pre-offset 32-bit indices keep `base_vertex == 0` across all backends.
                        pass.draw_indexed(first_idx..(first_idx + idx_count), 0, inst);
                    } else {
                        let (first_vertex, vertex_count) = draw_range;
                        pass.draw(first_vertex..(first_vertex + vertex_count), inst);
                    }
                    record_3d_draw_stats(stats, *instance_count);
                }
                PendingOp::DrawHdr2D {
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
                        &self.buffers.ui_2d_ub,
                        &self.buffers.ui_2d_vb,
                    ) else {
                        continue;
                    };
                    let vp_key = (*viewport, 0.0f32.to_bits(), 1.0f32.to_bits());
                    if last_viewport != Some(vp_key) {
                        pass.set_viewport(
                            viewport.x as f32,
                            viewport.y as f32,
                            viewport.width as f32,
                            viewport.height as f32,
                            0.0,
                            1.0,
                        );
                        last_viewport = Some(vp_key);
                    }
                    if last_scissor != Some(*scissor) {
                        pass.set_scissor_rect(scissor.x, scissor.y, scissor.width, scissor.height);
                        last_scissor = Some(*scissor);
                    }
                    let switching_layout = !matches!(last_pipeline, PassPipeline::Hdr2D(_));
                    if last_pipeline != PassPipeline::Hdr2D(*color_key) {
                        let pl = if *color_key {
                            &self.pipeline.ui_2d_hdr_blend
                        } else {
                            &self.pipeline.ui_2d_hdr_opaque
                        };
                        pass.set_pipeline(pl);
                        last_pipeline = PassPipeline::Hdr2D(*color_key);
                    }
                    pass.set_bind_group(0, ubg, &[*uniform_offset]);
                    last_frame_off = None;
                    last_mat_off = None;
                    if switching_layout || last_tex_bg != Some(*tex_bg_key) {
                        pass.set_bind_group(1, tbg, &[]);
                        last_tex_bg = Some(*tex_bg_key);
                    }
                    if last_vb != Some(BoundBuf::Staging2D) {
                        pass.set_vertex_buffer(0, vb.slice(..));
                        last_vb = Some(BoundBuf::Staging2D);
                    }
                    pass.draw(*first_vertex..(*first_vertex + *vertex_count), 0..1);
                }
                PendingOp::ClearFull { .. }
                | PendingOp::CullClusteredView { .. }
                | PendingOp::BeginShadowCascade { .. }
                | PendingOp::BeginSpotShadowTile { .. }
                | PendingOp::DrawShadow { .. }
                | PendingOp::EndShadowCascade
                | PendingOp::EndSpotShadowTile
                | PendingOp::BeginEnvProbeFace { .. }
                | PendingOp::ClearEnvProbe { .. }
                | PendingOp::DrawEnvProbe { .. }
                | PendingOp::EndEnvProbeFace
                | PendingOp::GenerateEnvProbeMips { .. }
                | PendingOp::BeginSideMirror { .. }
                | PendingOp::EndSideMirror
                | PendingOp::ResolveSideMirror { .. }
                | PendingOp::BeginPrepass { .. }
                | PendingOp::DrawPrepass { .. }
                | PendingOp::EndPrepass
                | PendingOp::DepthResolve
                | PendingOp::ExecuteGtao
                | PendingOp::ExecuteSsr { .. }
                | PendingOp::BeginPostSsr1x
                | PendingOp::ClearPostSsr1x { .. }
                | PendingOp::DrawPostSsr1x { .. }
                | PendingOp::DrawPostSsr1x2D { .. }
                | PendingOp::EndPostSsr1x
                | PendingOp::BeginCabMsaa { .. }
                | PendingOp::ClearCabMsaa { .. }
                | PendingOp::DrawCabMsaa { .. }
                | PendingOp::DrawCabMsaa2D { .. }
                | PendingOp::EndCabMsaa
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

    #[allow(clippy::too_many_arguments)]
    fn encode_prepass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        clear: bool,
        closed: bool,
        ops: &[PendingOp],
        ts_token: Option<(usize, u32, u32)>,
        stats: &mut PassStoreStats,
    ) {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum BoundBuf {
            Staging3D,
            Static(StaticBufferId),
        }

        let Some(prepass) = &self.targets.prepass else {
            return;
        };
        let (color_view, resolve_target, color_store) =
            if let Some((_, msaa_view)) = &prepass.normal_rough_msaa {
                if closed {
                    (
                        msaa_view,
                        Some(&prepass.normal_rough_1x_view),
                        wgpu::StoreOp::Discard,
                    )
                } else {
                    (msaa_view, None, wgpu::StoreOp::Store)
                }
            } else {
                (&prepass.normal_rough_1x_view, None, wgpu::StoreOp::Store)
            };
        let color_load = if clear {
            wgpu::LoadOp::Clear(wgpu::Color {
                r: 0.5,
                g: 0.5,
                b: 1.0,
                a: 0.0,
            })
        } else {
            wgpu::LoadOp::Load
        };
        let depth_load = if clear {
            wgpu::LoadOp::Clear(REVERSED_Z_FAR)
        } else {
            wgpu::LoadOp::Load
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-prepass"),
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
                view: &self.targets.scene_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: depth_load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: self.profiler.timestamp_writes(ts_token),
            ..Default::default()
        });

        let mut last_pipeline: Option<PrepassPipelineKey> = None;
        let mut last_frame_off: Option<u32> = None;
        let mut last_mat_off: Option<u32> = None;
        let mut last_tex_bg: Option<TexBindGroupKey> = None;
        let mut last_vb: Option<BoundBuf> = None;
        let mut last_ib: Option<BoundBuf> = None;
        let mut last_viewport: Option<(ScissorRect, u32, u32)> = None;
        let mut last_scissor: Option<ScissorRect> = None;

        for op in ops {
            let PendingOp::DrawPrepass {
                pipeline_key,
                tex_bg_key,
                viewport,
                scissor,
                min_depth,
                max_depth,
                frame_uniform_offset,
                mat_uniform_offset,
                object_index,
                instance_count,
                geometry,
            } = op
            else {
                continue;
            };
            let (Some(pl), Some(tbg), Some(frame_bg), Some(obj_mat_bg)) = (
                self.pipeline.prepass_pipelines.get(pipeline_key),
                self.tex_bind_groups.get(tex_bg_key),
                &self.buffers.prepass_frame_bg,
                &self.buffers.obj_mat_bg,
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
                        Some((ib, BoundBuf::Staging3D, first_idx, idx_count))
                    } else {
                        None
                    };
                    (vb, BoundBuf::Staging3D, ib, (first_vertex, vertex_count))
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
            if last_frame_off != Some(*frame_uniform_offset) {
                pass.set_bind_group(0, frame_bg, &[*frame_uniform_offset]);
                last_frame_off = Some(*frame_uniform_offset);
            }
            if last_tex_bg != Some(*tex_bg_key) {
                pass.set_bind_group(1, tbg, &[]);
                last_tex_bg = Some(*tex_bg_key);
            }
            if last_mat_off != Some(*mat_uniform_offset) {
                pass.set_bind_group(2, obj_mat_bg, &[*mat_uniform_offset]);
                last_mat_off = Some(*mat_uniform_offset);
            }
            if last_vb != Some(vb_tag) {
                pass.set_vertex_buffer(0, vb_buf.slice(..));
                last_vb = Some(vb_tag);
            }
            let inst = *object_index..(*object_index + *instance_count);
            if let Some((ib_buf, ib_tag, first_idx, idx_count)) = ib_info {
                if last_ib != Some(ib_tag) {
                    pass.set_index_buffer(ib_buf.slice(..), wgpu::IndexFormat::Uint32);
                    last_ib = Some(ib_tag);
                }
                pass.draw_indexed(first_idx..(first_idx + idx_count), 0, inst);
            } else {
                let (first_vertex, vertex_count) = draw_range;
                pass.draw(first_vertex..(first_vertex + vertex_count), inst);
            }
            record_3d_draw_stats(stats, *instance_count);
        }
    }

    fn encode_depth_resolve(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ts_token: Option<(usize, u32, u32)>,
    ) {
        let Some(prepass) = &self.targets.prepass else {
            return;
        };
        let (Some((_, depth_1x_view)), Some(bg)) =
            (&prepass.scene_depth_1x, &prepass.depth_resolve_bg)
        else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-depth-resolve-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_1x_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(REVERSED_Z_FAR),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: self.profiler.timestamp_writes(ts_token),
            ..Default::default()
        });
        pass.set_viewport(
            0.0,
            0.0,
            self.targets.hdr_width as f32,
            self.targets.hdr_height as f32,
            0.0,
            1.0,
        );
        pass.set_scissor_rect(0, 0, self.targets.hdr_width, self.targets.hdr_height);
        pass.set_pipeline(
            self.pipeline
                .depth_resolve_pipeline
                .as_ref()
                .expect("depth resolve pipeline ensured"),
        );
        pass.set_bind_group(0, bg, &[]);
        pass.draw(0..3, 0..1);
    }

    fn encode_gtao_passes(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some(ao) = &self.targets.ao else {
            return;
        };
        let ao_w = ao.ao_width;
        let ao_h = ao.ao_height;

        // Pass 4a: Half-res horizon-based GTAO -> ao_raw.
        let gtao_ts = self.profiler.reserve_pass_timestamps(GTAO_PASS_LABEL);
        let gtao_start = std::time::Instant::now();
        {
            let ao = self.targets.ao.as_ref().expect("ao targets checked");
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("openkor-gtao-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &ao.ao_raw_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.profiler.timestamp_writes(gtao_ts),
                ..Default::default()
            });
            pass.set_viewport(0.0, 0.0, ao_w as f32, ao_h as f32, 0.0, 1.0);
            pass.set_scissor_rect(0, 0, ao_w, ao_h);
            pass.set_pipeline(
                &self
                    .pipeline
                    .gtao_pipelines
                    .as_ref()
                    .expect("gtao pipelines ensured")
                    .gtao,
            );
            pass.set_bind_group(0, &ao.gtao_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        self.profiler
            .record_cpu_pass(GTAO_PASS_LABEL, gtao_start.elapsed());

        // Pass 4b: Horizontal depth-aware bilateral blur -> ao_blur_h.
        let blur_h_ts = self.profiler.reserve_pass_timestamps(GTAO_PASS_LABEL);
        let blur_h_start = std::time::Instant::now();
        {
            let ao = self.targets.ao.as_ref().expect("ao targets checked");
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("openkor-gtao-blur-h-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &ao.ao_blur_h_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.profiler.timestamp_writes(blur_h_ts),
                ..Default::default()
            });
            pass.set_viewport(0.0, 0.0, ao_w as f32, ao_h as f32, 0.0, 1.0);
            pass.set_scissor_rect(0, 0, ao_w, ao_h);
            pass.set_pipeline(
                &self
                    .pipeline
                    .gtao_pipelines
                    .as_ref()
                    .expect("gtao pipelines ensured")
                    .blur_h,
            );
            pass.set_bind_group(0, &ao.gtao_blur_h_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        self.profiler
            .record_cpu_pass(GTAO_PASS_LABEL, blur_h_start.elapsed());

        // Pass 4c: Vertical depth-aware bilateral blur -> ao_final.
        let blur_v_ts = self.profiler.reserve_pass_timestamps(GTAO_PASS_LABEL);
        let blur_v_start = std::time::Instant::now();
        {
            let ao = self.targets.ao.as_ref().expect("ao targets checked");
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("openkor-gtao-blur-v-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &ao.ao_final_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: self.profiler.timestamp_writes(blur_v_ts),
                ..Default::default()
            });
            pass.set_viewport(0.0, 0.0, ao_w as f32, ao_h as f32, 0.0, 1.0);
            pass.set_scissor_rect(0, 0, ao_w, ao_h);
            pass.set_pipeline(
                &self
                    .pipeline
                    .gtao_pipelines
                    .as_ref()
                    .expect("gtao pipelines ensured")
                    .blur_v,
            );
            pass.set_bind_group(0, &ao.gtao_blur_v_bg, &[]);
            pass.draw(0..3, 0..1);
        }
        self.profiler
            .record_cpu_pass(GTAO_PASS_LABEL, blur_v_start.elapsed());
    }

    fn encode_bloom_passes(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let Some(bloom) = &self.targets.bloom else {
            return;
        };
        let mips = bloom.mip_views.len();
        if mips == 0 {
            return;
        }
        for k in 0..mips {
            let ts = self.profiler.reserve_pass_timestamps(BLOOM_PASS_LABEL);
            let cpu_start = std::time::Instant::now();
            {
                let bloom = self.targets.bloom.as_ref().expect("bloom targets checked");
                let (mw, mh) = bloom.mip_dims[k];
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some(if k == 0 {
                        "openkor-bloom-down-0-pass"
                    } else {
                        "openkor-bloom-down-mip-pass"
                    }),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &bloom.mip_views[k],
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: self.profiler.timestamp_writes(ts),
                    ..Default::default()
                });
                pass.set_viewport(0.0, 0.0, mw as f32, mh as f32, 0.0, 1.0);
                pass.set_scissor_rect(0, 0, mw, mh);
                let bloom_pl = self
                    .pipeline
                    .bloom_pipelines
                    .as_ref()
                    .expect("bloom pipelines ensured");
                let pipeline = if k == 0 {
                    &bloom_pl.downsample_first
                } else {
                    &bloom_pl.downsample_mip
                };
                pass.set_pipeline(pipeline);
                pass.set_bind_group(0, &bloom.down_bgs[k], &[]);
                pass.draw(0..3, 0..1);
            }
            self.profiler
                .record_cpu_pass(BLOOM_PASS_LABEL, cpu_start.elapsed());
        }
        if mips >= 2 {
            for k in (0..=(mips - 2)).rev() {
                let ts = self.profiler.reserve_pass_timestamps(BLOOM_PASS_LABEL);
                let cpu_start = std::time::Instant::now();
                {
                    let bloom = self.targets.bloom.as_ref().expect("bloom targets checked");
                    let (mw, mh) = bloom.mip_dims[k];
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("openkor-bloom-up-mip-pass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: &bloom.mip_views[k],
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Load,
                                store: wgpu::StoreOp::Store,
                            },
                            depth_slice: None,
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: self.profiler.timestamp_writes(ts),
                        ..Default::default()
                    });
                    pass.set_viewport(0.0, 0.0, mw as f32, mh as f32, 0.0, 1.0);
                    pass.set_scissor_rect(0, 0, mw, mh);
                    pass.set_pipeline(
                        &self
                            .pipeline
                            .bloom_pipelines
                            .as_ref()
                            .expect("bloom pipelines ensured")
                            .upsample,
                    );
                    pass.set_bind_group(0, &bloom.up_bgs[k], &[]);
                    pass.draw(0..3, 0..1);
                }
                self.profiler
                    .record_cpu_pass(BLOOM_PASS_LABEL, cpu_start.elapsed());
            }
        }
    }

    fn encode_resolve_for_fxaa_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        run_bloom: bool,
        ts_token: Option<(usize, u32, u32)>,
    ) {
        let Some(fxaa) = &self.targets.fxaa else {
            return;
        };
        let ub_offset = if run_bloom {
            self.resolve_post_ub_stride * 3
        } else {
            self.resolve_post_ub_stride * 2
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-hdr-resolve-for-fxaa"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &fxaa.ldr_luma_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: self.profiler.timestamp_writes(ts_token),
            ..Default::default()
        });
        pass.set_viewport(
            0.0,
            0.0,
            self.targets.scene_width as f32,
            self.targets.scene_height as f32,
            0.0,
            1.0,
        );
        pass.set_scissor_rect(0, 0, self.targets.scene_width, self.targets.scene_height);
        pass.set_pipeline(&self.pipeline.resolve_post_pipeline);
        pass.set_bind_group(0, &self.resolve_post_ub_bg, &[ub_offset]);
        pass.set_bind_group(1, &self.resolve_post_tex_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    fn encode_fxaa_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ts_token: Option<(usize, u32, u32)>,
    ) {
        let Some(fxaa) = &self.targets.fxaa else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-fxaa-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.targets.scene_ldr_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: self.profiler.timestamp_writes(ts_token),
            ..Default::default()
        });
        pass.set_viewport(
            0.0,
            0.0,
            self.targets.scene_width as f32,
            self.targets.scene_height as f32,
            0.0,
            1.0,
        );
        pass.set_scissor_rect(0, 0, self.targets.scene_width, self.targets.scene_height);
        pass.set_pipeline(
            self.pipeline
                .fxaa_pipeline
                .as_ref()
                .expect("fxaa pipeline ensured"),
        );
        pass.set_bind_group(0, &fxaa.fxaa_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    fn encode_ssr_passes(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        ssr_index: usize,
        run_raymarch: bool,
        run_composite: bool,
    ) {
        let Some(ssr) = &self.targets.ssr else {
            return;
        };
        if !run_raymarch && !run_composite {
            // Dry frame (or Pass-5 debug view): skip all GPU Hi-Z, raymarch, and composite work
            // while keeping the `"SSR"` row visible in `PassProfiler` at 0.00 ms.
            self.profiler
                .record_cpu_pass(SSR_PASS_LABEL, std::time::Duration::ZERO);
            return;
        }
        let ssr_w = ssr.ssr_width;
        let ssr_h = ssr.ssr_height;
        let hdr_w = self.targets.hdr_width;
        let hdr_h = self.targets.hdr_height;
        let idx = ssr_index & 1;

        if run_raymarch {
            // Pass 6.0: Split single-mip conservative Reversed-Z Max-Z Hi-Z (`1/2`, `1/4` res)
            // for cache-friendly coarse-to-fine empty-space skipping in Pass 6a without
            // same-texture mip-to-mip barrier hazards.
            for level in 0..2usize {
                let hiz_ts = self.profiler.reserve_pass_timestamps(SSR_PASS_LABEL);
                let hiz_start = std::time::Instant::now();
                {
                    let ssr = self.targets.ssr.as_ref().expect("ssr targets checked");
                    let ssr_pl = self
                        .pipeline
                        .ssr_pipelines
                        .as_ref()
                        .expect("ssr pipelines ensured");
                    let ((mw, mh), view, src_bg, pipeline) = if level == 0 {
                        (
                            ssr.hiz_0_dims,
                            &ssr.depth_hiz_0_view,
                            &ssr.hiz_src_0_bg,
                            &ssr_pl.depth_hiz_from_depth,
                        )
                    } else {
                        (
                            ssr.hiz_1_dims,
                            &ssr.depth_hiz_1_view,
                            &ssr.hiz_src_1_bg,
                            &ssr_pl.depth_hiz_from_hiz,
                        )
                    };
                    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("openkor-depth-hiz-pass"),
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
                        timestamp_writes: self.profiler.timestamp_writes(hiz_ts),
                        ..Default::default()
                    });
                    pass.set_viewport(0.0, 0.0, mw as f32, mh as f32, 0.0, 1.0);
                    pass.set_scissor_rect(0, 0, mw, mh);
                    pass.set_pipeline(pipeline);
                    pass.set_bind_group(0, src_bg, &[]);
                    pass.draw(0..3, 0..1);
                }
                self.profiler
                    .record_cpu_pass(SSR_PASS_LABEL, hiz_start.elapsed());
            }

            // Pass 6a: SSR raymarch into current ping-pong target.
            let ssr_ts = self.profiler.reserve_pass_timestamps(SSR_PASS_LABEL);
            let ssr_start = std::time::Instant::now();
            {
                let ssr = self.targets.ssr.as_ref().expect("ssr targets checked");
                let dst_view = if idx == 0 {
                    &ssr.ssr_ping_view
                } else {
                    &ssr.ssr_pong_view
                };
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("openkor-ssr-raymarch-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: dst_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: self.profiler.timestamp_writes(ssr_ts),
                    ..Default::default()
                });
                pass.set_viewport(0.0, 0.0, ssr_w as f32, ssr_h as f32, 0.0, 1.0);
                pass.set_scissor_rect(0, 0, ssr_w, ssr_h);
                pass.set_pipeline(
                    &self
                        .pipeline
                        .ssr_pipelines
                        .as_ref()
                        .expect("ssr pipelines ensured")
                        .ssr,
                );
                pass.set_bind_group(0, &ssr.ssr_bgs[idx], &[]);
                pass.draw(0..3, 0..1);
            }
            self.profiler
                .record_cpu_pass(SSR_PASS_LABEL, ssr_start.elapsed());
        }

        if run_composite {
            // Pass 6b: Hazard-free bilateral composite & Normals/SSRConfidence debug into scene_hdr.
            let comp_ts = self.profiler.reserve_pass_timestamps(SSR_PASS_LABEL);
            let comp_start = std::time::Instant::now();
            {
                let ssr = self.targets.ssr.as_ref().expect("ssr targets checked");
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("openkor-ssr-composite-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.scene_hdr_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: self.profiler.timestamp_writes(comp_ts),
                    ..Default::default()
                });
                pass.set_viewport(0.0, 0.0, hdr_w as f32, hdr_h as f32, 0.0, 1.0);
                pass.set_scissor_rect(0, 0, hdr_w, hdr_h);
                pass.set_pipeline(
                    &self
                        .pipeline
                        .ssr_pipelines
                        .as_ref()
                        .expect("ssr pipelines ensured")
                        .ssr_composite,
                );
                pass.set_bind_group(0, &ssr.ssr_composite_bgs[idx], &[]);
                pass.draw(0..3, 0..1);
            }
            self.profiler
                .record_cpu_pass(SSR_PASS_LABEL, comp_start.elapsed());
        }
    }

    /// Encodes a `1×` `PostSsr1x` pass, optionally executing a fused prelude fullscreen composite
    /// (`Some((true, ssr_idx))` = Pass 6b SSR composite, `Some((false, _))` = Pass 8 Cab composite)
    /// directly inside the same TBDR render pass before `ops`.
    #[allow(clippy::too_many_arguments)]
    fn encode_post_ssr_1x_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        depth_load: wgpu::LoadOp<f32>,
        depth_store: wgpu::StoreOp,
        fused_prelude: Option<(bool, usize)>,
        ops: &[PendingOp],
        ts_token: Option<(usize, u32, u32)>,
        stats: &mut PassStoreStats,
    ) {
        let depth_view = self
            .targets
            .prepass
            .as_ref()
            .and_then(|p| p.scene_depth_1x.as_ref().map(|(_, v)| v))
            .unwrap_or(&self.targets.scene_depth_view);

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-post-ssr-1x-pass"),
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
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: depth_load,
                    store: depth_store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: self.profiler.timestamp_writes(ts_token),
            ..Default::default()
        });
        if let Some((is_ssr_composite, ssr_index)) = fused_prelude {
            pass.set_viewport(
                0.0,
                0.0,
                self.targets.hdr_width as f32,
                self.targets.hdr_height as f32,
                0.0,
                1.0,
            );
            pass.set_scissor_rect(0, 0, self.targets.hdr_width, self.targets.hdr_height);
            if is_ssr_composite {
                if let Some(ssr) = &self.targets.ssr {
                    pass.set_pipeline(
                        &self
                            .pipeline
                            .ssr_pipelines
                            .as_ref()
                            .expect("ssr pipelines ensured")
                            .ssr_composite_depth,
                    );
                    pass.set_bind_group(0, &ssr.ssr_composite_bgs[ssr_index & 1], &[]);
                    pass.draw(0..3, 0..1);
                }
            } else if let Some(ssr) = &self.targets.ssr
                && let Some((_, _, cab_bg)) = &ssr.cab_1x
            {
                pass.set_pipeline(
                    &self
                        .pipeline
                        .ssr_pipelines
                        .as_ref()
                        .expect("ssr pipelines ensured")
                        .cab_composite_depth,
                );
                pass.set_bind_group(0, &self.identity_blit_bg, &[self.identity_hdr_blit_offset]);
                pass.set_bind_group(1, cab_bg, &[]);
                pass.draw(0..3, 0..1);
            }
        }
        self.encode_hdr_subpass_ops(&mut pass, ops, false, stats);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_cab_msaa_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        clear: bool,
        closed: bool,
        ops: &[PendingOp],
        ts_token: Option<(usize, u32, u32)>,
        stats: &mut PassStoreStats,
    ) {
        let (Some((_, msaa_view)), Some(ssr)) = (&self.targets.scene_hdr_msaa, &self.targets.ssr)
        else {
            return;
        };
        let Some((_, cab_view, _)) = &ssr.cab_1x else {
            return;
        };
        let color_load = if clear {
            wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT)
        } else {
            wgpu::LoadOp::Load
        };
        let depth_load = if clear {
            wgpu::LoadOp::Clear(REVERSED_Z_FAR)
        } else {
            wgpu::LoadOp::Load
        };
        let (resolve_target, color_store, depth_store) = if closed {
            (
                Some(cab_view),
                wgpu::StoreOp::Discard,
                wgpu::StoreOp::Discard,
            )
        } else {
            (None, wgpu::StoreOp::Store, wgpu::StoreOp::Store)
        };

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-cab-msaa-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: msaa_view,
                resolve_target,
                ops: wgpu::Operations {
                    load: color_load,
                    store: color_store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.targets.scene_depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: depth_load,
                    store: depth_store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: self.profiler.timestamp_writes(ts_token),
            ..Default::default()
        });
        self.encode_hdr_subpass_ops(&mut pass, ops, true, stats);
    }

    /// Shared command recorder for `PostSsr1x` (`is_msaa = false`, `1×` PSOs + real `frame_bg`)
    /// and `CabMsaa` (`is_msaa = true`, MSAA scene/clear/2D PSOs).
    fn encode_hdr_subpass_ops(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        ops: &[PendingOp],
        is_msaa: bool,
        stats: &mut PassStoreStats,
    ) {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum BoundBuf {
            Staging3D,
            Staging2D,
            Static(StaticBufferId),
        }
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum SubpassPipeline {
            None,
            Scene(ScenePipelineKey),
            Hdr2D(bool),
            Clear,
        }

        let mut last_pipeline = SubpassPipeline::None;
        let mut last_frame_off: Option<u32> = None;
        let mut last_mat_off: Option<u32> = None;
        let mut last_tex_bg: Option<TexBindGroupKey> = None;
        let mut last_vb: Option<BoundBuf> = None;
        let mut last_ib: Option<BoundBuf> = None;
        let mut last_viewport: Option<(ScissorRect, u32, u32)> = None;
        let mut last_scissor: Option<ScissorRect> = None;

        for op in ops {
            match op {
                PendingOp::ClearPostSsr1x {
                    flags,
                    scissor,
                    uniform_offset,
                }
                | PendingOp::ClearCabMsaa {
                    flags,
                    scissor,
                    uniform_offset,
                } => {
                    let Some((_, _, clear_bg)) = &self.buffers.clear_ub else {
                        continue;
                    };
                    let pl = match (is_msaa, flags.color, flags.depth) {
                        (true, true, true) => &self.pipeline.clear_both_pipeline,
                        (true, true, false) => &self.pipeline.clear_color_pipeline,
                        (true, false, true) => &self.pipeline.clear_depth_pipeline,
                        (false, true, true) => &self.pipeline.env_probe_clear_both_pipeline,
                        (false, true, false) => &self.pipeline.env_probe_clear_color_pipeline,
                        (false, false, true) => &self.pipeline.env_probe_clear_depth_pipeline,
                        (_, false, false) => continue,
                    };
                    pass.set_viewport(
                        0.0,
                        0.0,
                        self.targets.hdr_width as f32,
                        self.targets.hdr_height as f32,
                        0.0,
                        1.0,
                    );
                    pass.set_scissor_rect(scissor.x, scissor.y, scissor.width, scissor.height);
                    pass.set_pipeline(pl);
                    pass.set_bind_group(0, clear_bg, &[*uniform_offset]);
                    pass.draw(0..3, 0..1);
                    last_pipeline = SubpassPipeline::Clear;
                    last_frame_off = None;
                    last_mat_off = None;
                    last_tex_bg = None;
                    last_viewport = None;
                    last_scissor = None;
                }
                PendingOp::DrawPostSsr1x {
                    pipeline_key,
                    tex_bg_key,
                    viewport,
                    scissor,
                    min_depth,
                    max_depth,
                    frame_uniform_offset,
                    mat_uniform_offset,
                    object_index,
                    instance_count,
                    geometry,
                }
                | PendingOp::DrawCabMsaa {
                    pipeline_key,
                    tex_bg_key,
                    viewport,
                    scissor,
                    min_depth,
                    max_depth,
                    frame_uniform_offset,
                    mat_uniform_offset,
                    object_index,
                    instance_count,
                    geometry,
                } => {
                    let pl_opt = if is_msaa {
                        self.pipeline.scene_pipelines.get(pipeline_key)
                    } else {
                        self.pipeline.env_probe_pipelines.get(pipeline_key)
                    };
                    let (Some(pl), Some(tbg), Some(frame_bg), Some(obj_mat_bg)) = (
                        pl_opt,
                        self.tex_bind_groups.get(tex_bg_key),
                        &self.buffers.frame_bg,
                        &self.buffers.obj_mat_bg,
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
                                Some((ib, BoundBuf::Staging3D, first_idx, idx_count))
                            } else {
                                None
                            };
                            (vb, BoundBuf::Staging3D, ib, (first_vertex, vertex_count))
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
                    let switching_layout = !matches!(last_pipeline, SubpassPipeline::Scene(_));
                    if last_pipeline != SubpassPipeline::Scene(*pipeline_key) {
                        pass.set_pipeline(pl);
                        last_pipeline = SubpassPipeline::Scene(*pipeline_key);
                    }
                    if switching_layout || last_frame_off != Some(*frame_uniform_offset) {
                        pass.set_bind_group(0, frame_bg, &[*frame_uniform_offset]);
                        last_frame_off = Some(*frame_uniform_offset);
                    }
                    if switching_layout || last_tex_bg != Some(*tex_bg_key) {
                        pass.set_bind_group(1, tbg, &[]);
                        last_tex_bg = Some(*tex_bg_key);
                    }
                    if switching_layout || last_mat_off != Some(*mat_uniform_offset) {
                        pass.set_bind_group(2, obj_mat_bg, &[*mat_uniform_offset]);
                        last_mat_off = Some(*mat_uniform_offset);
                    }
                    if last_vb != Some(vb_tag) {
                        pass.set_vertex_buffer(0, vb_buf.slice(..));
                        last_vb = Some(vb_tag);
                    }
                    let inst = *object_index..(*object_index + *instance_count);
                    if let Some((ib_buf, ib_tag, first_idx, idx_count)) = ib_info {
                        if last_ib != Some(ib_tag) {
                            pass.set_index_buffer(ib_buf.slice(..), wgpu::IndexFormat::Uint32);
                            last_ib = Some(ib_tag);
                        }
                        pass.draw_indexed(first_idx..(first_idx + idx_count), 0, inst);
                    } else {
                        let (first_vertex, vertex_count) = draw_range;
                        pass.draw(first_vertex..(first_vertex + vertex_count), inst);
                    }
                    record_3d_draw_stats(stats, *instance_count);
                }
                PendingOp::DrawPostSsr1x2D {
                    color_key,
                    tex_bg_key,
                    viewport,
                    scissor,
                    uniform_offset,
                    first_vertex,
                    vertex_count,
                }
                | PendingOp::DrawCabMsaa2D {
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
                        &self.buffers.ui_2d_ub,
                        &self.buffers.ui_2d_vb,
                    ) else {
                        continue;
                    };
                    let vp_key = (*viewport, 0.0f32.to_bits(), 1.0f32.to_bits());
                    if last_viewport != Some(vp_key) {
                        pass.set_viewport(
                            viewport.x as f32,
                            viewport.y as f32,
                            viewport.width as f32,
                            viewport.height as f32,
                            0.0,
                            1.0,
                        );
                        last_viewport = Some(vp_key);
                    }
                    if last_scissor != Some(*scissor) {
                        pass.set_scissor_rect(scissor.x, scissor.y, scissor.width, scissor.height);
                        last_scissor = Some(*scissor);
                    }
                    let switching_layout = !matches!(last_pipeline, SubpassPipeline::Hdr2D(_));
                    if last_pipeline != SubpassPipeline::Hdr2D(*color_key) {
                        let pl = match (is_msaa, *color_key) {
                            (true, true) => &self.pipeline.ui_2d_hdr_blend,
                            (true, false) => &self.pipeline.ui_2d_hdr_opaque,
                            (false, true) => &self.pipeline.ui_2d_hdr_1x_blend,
                            (false, false) => &self.pipeline.ui_2d_hdr_1x_opaque,
                        };
                        pass.set_pipeline(pl);
                        last_pipeline = SubpassPipeline::Hdr2D(*color_key);
                    }
                    pass.set_bind_group(0, ubg, &[*uniform_offset]);
                    last_frame_off = None;
                    last_mat_off = None;
                    if switching_layout || last_tex_bg != Some(*tex_bg_key) {
                        pass.set_bind_group(1, tbg, &[]);
                        last_tex_bg = Some(*tex_bg_key);
                    }
                    if last_vb != Some(BoundBuf::Staging2D) {
                        pass.set_vertex_buffer(0, vb.slice(..));
                        last_vb = Some(BoundBuf::Staging2D);
                    }
                    pass.draw(*first_vertex..(*first_vertex + *vertex_count), 0..1);
                }
                _ => {}
            }
        }
    }

    fn encode_cab_composite_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        ts_token: Option<(usize, u32, u32)>,
    ) {
        let Some(ssr) = &self.targets.ssr else {
            return;
        };
        let Some((_, _, cab_bg)) = &ssr.cab_1x else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-cab-composite-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.targets.scene_hdr_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: self.profiler.timestamp_writes(ts_token),
            ..Default::default()
        });
        pass.set_viewport(
            0.0,
            0.0,
            self.targets.hdr_width as f32,
            self.targets.hdr_height as f32,
            0.0,
            1.0,
        );
        pass.set_scissor_rect(0, 0, self.targets.hdr_width, self.targets.hdr_height);
        pass.set_pipeline(
            &self
                .pipeline
                .ssr_pipelines
                .as_ref()
                .expect("ssr pipelines ensured")
                .cab_composite,
        );
        pass.set_bind_group(0, &self.identity_blit_bg, &[self.identity_hdr_blit_offset]);
        pass.set_bind_group(1, cab_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_env_probe_face_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        face: u8,
        clear: bool,
        closed: bool,
        clear_color: [f32; 4],
        ops: &[PendingOp],
        ts_token: Option<(usize, u32, u32)>,
        stats: &mut PassStoreStats,
    ) {
        let Some(probe) = &self.env_probe_targets.active else {
            return;
        };
        let Some(face_view) = probe
            .mip_views
            .get(usize::from(face))
            .and_then(|mips| mips.first())
        else {
            return;
        };
        let res = probe.resolution;
        self.encode_aux_1x_pass(
            encoder,
            "openkor-env-probe-face-pass",
            face_view,
            &probe.depth_view,
            res,
            res,
            clear,
            closed,
            clear_color,
            ops,
            ts_token,
            stats,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_side_mirror_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        slot: SideMirrorSlot,
        clear: bool,
        closed: bool,
        clear_color: [f32; 4],
        ops: &[PendingOp],
        ts_token: Option<(usize, u32, u32)>,
        stats: &mut PassStoreStats,
    ) {
        let Some(target) = &self.side_mirror_targets[slot.index()] else {
            return;
        };
        self.encode_aux_1x_pass(
            encoder,
            "openkor-side-mirror-pass",
            &target.hdr_view,
            &target.depth_view,
            target.width,
            target.height,
            clear,
            closed,
            clear_color,
            ops,
            ts_token,
            stats,
        );
    }

    fn encode_resolve_side_mirror(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        slot: SideMirrorSlot,
        ts_token: Option<(usize, u32, u32)>,
    ) {
        let Some(target) = &self.side_mirror_targets[slot.index()] else {
            return;
        };
        let Some(dst) = self.get_texture(target.resolved_tex_id) else {
            return;
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-side-mirror-resolve-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &dst.view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: self.profiler.timestamp_writes(ts_token),
            ..Default::default()
        });
        pass.set_viewport(
            0.0,
            0.0,
            target.width as f32,
            target.height as f32,
            0.0,
            1.0,
        );
        pass.set_scissor_rect(0, 0, target.width, target.height);
        pass.set_pipeline(&self.pipeline.blit_glass_srgb_pipeline);
        pass.set_bind_group(
            0,
            &self.identity_blit_bg,
            &[self.identity_linear_resolve_blit_offset],
        );
        pass.set_bind_group(1, &target.hdr_blit_bg, &[]);
        pass.draw(0..3, 0..1);
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_aux_1x_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        label: &'static str,
        color_view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        target_w: u32,
        target_h: u32,
        clear: bool,
        closed: bool,
        clear_color: [f32; 4],
        ops: &[PendingOp],
        ts_token: Option<(usize, u32, u32)>,
        stats: &mut PassStoreStats,
    ) {
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum BoundBuf {
            Staging3D,
            Static(StaticBufferId),
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum ProbePipeline {
            None,
            Scene(ScenePipelineKey),
            Clear,
        }

        let color_load = if clear {
            wgpu::LoadOp::Clear(wgpu::Color {
                r: f64::from(clear_color[0]),
                g: f64::from(clear_color[1]),
                b: f64::from(clear_color[2]),
                a: f64::from(clear_color[3]),
            })
        } else {
            wgpu::LoadOp::Load
        };
        let depth_load = if clear {
            wgpu::LoadOp::Clear(REVERSED_Z_FAR)
        } else {
            wgpu::LoadOp::Load
        };
        let depth_store = if closed {
            wgpu::StoreOp::Discard
        } else {
            wgpu::StoreOp::Store
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some(label),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: color_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: color_load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: depth_load,
                    store: depth_store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: self.profiler.timestamp_writes(ts_token),
            ..Default::default()
        });

        let mut last_pipeline = ProbePipeline::None;
        let mut last_frame_off: Option<u32> = None;
        let mut last_mat_off: Option<u32> = None;
        let mut last_tex_bg: Option<TexBindGroupKey> = None;
        let mut last_vb: Option<BoundBuf> = None;
        let mut last_ib: Option<BoundBuf> = None;
        let mut last_viewport: Option<(ScissorRect, u32, u32)> = None;
        let mut last_scissor: Option<ScissorRect> = None;

        for op in ops {
            match op {
                PendingOp::ClearEnvProbe {
                    flags,
                    scissor,
                    uniform_offset,
                } => {
                    let Some((_, _, clear_bg)) = &self.buffers.clear_ub else {
                        continue;
                    };
                    let pl = match (flags.color, flags.depth) {
                        (true, true) => &self.pipeline.env_probe_clear_both_pipeline,
                        (true, false) => &self.pipeline.env_probe_clear_color_pipeline,
                        (false, true) => &self.pipeline.env_probe_clear_depth_pipeline,
                        (false, false) => continue,
                    };
                    pass.set_viewport(0.0, 0.0, target_w as f32, target_h as f32, 0.0, 1.0);
                    pass.set_scissor_rect(scissor.x, scissor.y, scissor.width, scissor.height);
                    pass.set_pipeline(pl);
                    pass.set_bind_group(0, clear_bg, &[*uniform_offset]);
                    pass.draw(0..3, 0..1);
                    last_pipeline = ProbePipeline::Clear;
                    last_frame_off = None;
                    last_mat_off = None;
                    last_tex_bg = None;
                    last_viewport = None;
                    last_scissor = None;
                }
                PendingOp::DrawEnvProbe {
                    pipeline_key,
                    tex_bg_key,
                    viewport,
                    scissor,
                    min_depth,
                    max_depth,
                    frame_uniform_offset,
                    mat_uniform_offset,
                    object_index,
                    instance_count,
                    geometry,
                } => {
                    let (Some(pl), Some(tbg), Some(frame_bg), Some(obj_mat_bg)) = (
                        self.pipeline.env_probe_pipelines.get(pipeline_key),
                        self.tex_bind_groups.get(tex_bg_key),
                        &self.buffers.env_probe_frame_bg,
                        &self.buffers.obj_mat_bg,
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
                                Some((ib, BoundBuf::Staging3D, first_idx, idx_count))
                            } else {
                                None
                            };
                            (vb, BoundBuf::Staging3D, ib, (first_vertex, vertex_count))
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
                    let switching_layout = !matches!(last_pipeline, ProbePipeline::Scene(_));
                    if last_pipeline != ProbePipeline::Scene(*pipeline_key) {
                        pass.set_pipeline(pl);
                        last_pipeline = ProbePipeline::Scene(*pipeline_key);
                    }
                    if switching_layout || last_frame_off != Some(*frame_uniform_offset) {
                        pass.set_bind_group(0, frame_bg, &[*frame_uniform_offset]);
                        last_frame_off = Some(*frame_uniform_offset);
                    }
                    if switching_layout || last_tex_bg != Some(*tex_bg_key) {
                        pass.set_bind_group(1, tbg, &[]);
                        last_tex_bg = Some(*tex_bg_key);
                    }
                    if switching_layout || last_mat_off != Some(*mat_uniform_offset) {
                        pass.set_bind_group(2, obj_mat_bg, &[*mat_uniform_offset]);
                        last_mat_off = Some(*mat_uniform_offset);
                    }
                    if last_vb != Some(vb_tag) {
                        pass.set_vertex_buffer(0, vb_buf.slice(..));
                        last_vb = Some(vb_tag);
                    }
                    let inst = *object_index..(*object_index + *instance_count);
                    if let Some((ib_buf, ib_tag, first_idx, idx_count)) = ib_info {
                        if last_ib != Some(ib_tag) {
                            pass.set_index_buffer(ib_buf.slice(..), wgpu::IndexFormat::Uint32);
                            last_ib = Some(ib_tag);
                        }
                        pass.draw_indexed(first_idx..(first_idx + idx_count), 0, inst);
                    } else {
                        let (first_vertex, vertex_count) = draw_range;
                        pass.draw(first_vertex..(first_vertex + vertex_count), inst);
                    }
                    record_3d_draw_stats(stats, *instance_count);
                }
                _ => {}
            }
        }
    }

    fn encode_env_probe_mips(&self, encoder: &mut wgpu::CommandEncoder, face: u8) {
        let Some(probe) = &self.env_probe_targets.active else {
            return;
        };
        let face_idx = usize::from(face);
        let (Some(face_views), Some(face_bgs)) = (
            probe.mip_views.get(face_idx),
            probe.mip_blit_bgs.get(face_idx),
        ) else {
            return;
        };
        for dst_mip in 1..probe.mip_count {
            let dst_idx = dst_mip as usize;
            let src_idx = dst_idx - 1;
            let (Some(dst_view), Some(src_bg)) = (face_views.get(dst_idx), face_bgs.get(src_idx))
            else {
                break;
            };
            let dst_dim = (probe.resolution >> dst_mip).max(1);
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("openkor-env-probe-mip-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: dst_view,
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
            pass.set_viewport(0.0, 0.0, dst_dim as f32, dst_dim as f32, 0.0, 1.0);
            pass.set_scissor_rect(0, 0, dst_dim, dst_dim);
            pass.set_pipeline(&self.pipeline.blit_env_mip_pipeline);
            pass.set_bind_group(
                0,
                &self.identity_blit_bg,
                &[self.identity_env_mip_blit_offset],
            );
            pass.set_bind_group(1, src_bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_shadow_cascade_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        layer: u8,
        clear: bool,
        pass_ub_off: u32,
        ops: &[PendingOp],
        ts_token: Option<(usize, u32, u32)>,
        stats: &mut PassStoreStats,
    ) {
        let Some((layer_view, res)) = self.shadow_targets.layer_view(layer) else {
            return;
        };
        let depth_load = if clear {
            wgpu::LoadOp::Clear(1.0)
        } else {
            wgpu::LoadOp::Load
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-csm-shadow-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: layer_view,
                depth_ops: Some(wgpu::Operations {
                    load: depth_load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: self.profiler.timestamp_writes(ts_token),
            occlusion_query_set: None,
            multiview_mask: None,
        });

        let (Some((_, _, pass_bg)), Some(obj_bg)) =
            (&self.buffers.shadow_pass_ub, &self.buffers.shadow_obj_bg)
        else {
            return;
        };
        pass.set_viewport(0.0, 0.0, res as f32, res as f32, 0.0, 1.0);
        pass.set_scissor_rect(0, 0, res, res);
        pass.set_bind_group(0, pass_bg, &[pass_ub_off]);
        pass.set_bind_group(1, obj_bg, &[]);

        let mut state = ShadowDrawEncodeState::default();
        for op in ops {
            if let PendingOp::DrawShadow {
                cutout,
                cull_cw,
                tex_bg_key,
                object_index,
                instance_count,
                geometry,
            } = op
            {
                self.encode_shadow_draw_op(
                    &mut pass,
                    false,
                    *cutout,
                    *cull_cw,
                    *tex_bg_key,
                    *object_index,
                    *instance_count,
                    *geometry,
                    &mut state,
                    stats,
                );
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_shadow_draw_op(
        &self,
        pass: &mut wgpu::RenderPass<'_>,
        perspective: bool,
        cutout: bool,
        cull_cw: bool,
        tex_bg_key: Option<TexBindGroupKey>,
        object_index: u32,
        instance_count: u32,
        geometry: DrawGeometrySource,
        state: &mut ShadowDrawEncodeState,
        stats: &mut PassStoreStats,
    ) {
        let (vb_buf, vb_tag, ib_info, draw_range) = match geometry {
            DrawGeometrySource::Staging {
                first_vertex,
                vertex_count,
                index_range,
            } => {
                let Some((vb, _)) = &self.buffers.scene_vb else {
                    return;
                };
                let ib = if let Some((first_idx, idx_count)) = index_range {
                    let Some((ib, _)) = &self.buffers.scene_ib else {
                        return;
                    };
                    Some((ib, ShadowBufTag::Staging, first_idx, idx_count))
                } else {
                    None
                };
                (vb, ShadowBufTag::Staging, ib, (first_vertex, vertex_count))
            }
            DrawGeometrySource::Static {
                buffer,
                first_index,
                index_count,
            } => {
                let Some(sb) = self.get_static_buffer(buffer) else {
                    return;
                };
                (
                    &sb.vertex_buffer,
                    ShadowBufTag::Static(buffer),
                    Some((
                        &sb.index_buffer,
                        ShadowBufTag::Static(buffer),
                        first_index,
                        index_count,
                    )),
                    (0, 0),
                )
            }
        };

        let eff_cutout = cutout
            && tex_bg_key
                .and_then(|k| self.tex_bind_groups.get(&k))
                .is_some();
        let pso_key = (eff_cutout, cull_cw);
        if state.last_pso != Some(pso_key) {
            let sp = self
                .pipeline
                .shadow_pipelines
                .as_ref()
                .expect("shadow pipelines ensured");
            let pl = match (perspective, pso_key) {
                (false, (false, false)) => &sp.opaque_none,
                (false, (false, true)) => &sp.opaque_cw,
                (false, (true, false)) => &sp.cutout_none,
                (false, (true, true)) => &sp.cutout_cw,
                (true, (false, false)) => &sp.spot_opaque_none,
                (true, (false, true)) => &sp.spot_opaque_cw,
                (true, (true, false)) => &sp.spot_cutout_none,
                (true, (true, true)) => &sp.spot_cutout_cw,
            };
            pass.set_pipeline(pl);
            state.last_pso = Some(pso_key);
        }
        if eff_cutout
            && let Some(k) = tex_bg_key
            && state.last_tex_bg != Some(k)
            && let Some(tbg) = self.tex_bind_groups.get(&k)
        {
            pass.set_bind_group(2, tbg, &[]);
            state.last_tex_bg = Some(k);
        }
        if state.last_vb != Some(vb_tag) {
            pass.set_vertex_buffer(0, vb_buf.slice(..));
            state.last_vb = Some(vb_tag);
        }
        let inst = object_index..(object_index + instance_count);
        if let Some((ib_buf, ib_tag, first_idx, idx_count)) = ib_info {
            if state.last_ib != Some(ib_tag) {
                pass.set_index_buffer(ib_buf.slice(..), wgpu::IndexFormat::Uint32);
                state.last_ib = Some(ib_tag);
            }
            pass.draw_indexed(first_idx..(first_idx + idx_count), 0, inst);
        } else {
            let (first_vertex, vertex_count) = draw_range;
            pass.draw(first_vertex..(first_vertex + vertex_count), inst);
        }
        record_3d_draw_stats(stats, instance_count);
    }

    fn encode_spot_shadow_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        full_clear: bool,
        ops: &[PendingOp],
        ts_token: Option<(usize, u32, u32)>,
        stats: &mut PassStoreStats,
    ) {
        let Some(atlas) = &self.spot_shadow_targets.active else {
            return;
        };
        let depth_load = if full_clear {
            wgpu::LoadOp::Clear(1.0)
        } else {
            wgpu::LoadOp::Load
        };
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-spot-shadow-pass"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &atlas.view,
                depth_ops: Some(wgpu::Operations {
                    load: depth_load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: self.profiler.timestamp_writes(ts_token),
            occlusion_query_set: None,
            multiview_mask: None,
        });

        let pass_bg_opt = self.buffers.shadow_pass_ub.as_ref().map(|(_, _, bg)| bg);
        let obj_bg_opt = self.buffers.shadow_obj_bg.as_ref();

        let mut tile_ready_for_draws = false;
        let mut state = ShadowDrawEncodeState::default();

        for op in ops {
            match op {
                PendingOp::BeginSpotShadowTile {
                    viewport,
                    clear_tile,
                    pass_ub_off,
                } => {
                    let [vx, vy, vw, vh] = *viewport;
                    if vw == 0 || vh == 0 {
                        tile_ready_for_draws = false;
                        continue;
                    }
                    pass.set_viewport(vx as f32, vy as f32, vw as f32, vh as f32, 0.0, 1.0);
                    pass.set_scissor_rect(vx, vy, vw, vh);
                    // Always clear dirty tiles when the atlas pass opened with LoadOp::Load,
                    // even if this tile has 0 casters or `shadow_obj_bg` is `None`.
                    if !full_clear && *clear_tile {
                        pass.set_pipeline(
                            &self
                                .pipeline
                                .shadow_pipelines
                                .as_ref()
                                .expect("shadow pipelines ensured")
                                .spot_tile_clear,
                        );
                        pass.draw(0..3, 0..1);
                    }
                    state.last_pso = None;
                    state.last_tex_bg = None;
                    if let (Some(pass_bg), Some(obj_bg)) = (pass_bg_opt, obj_bg_opt) {
                        pass.set_bind_group(0, pass_bg, &[*pass_ub_off]);
                        pass.set_bind_group(1, obj_bg, &[]);
                        tile_ready_for_draws = true;
                    } else {
                        tile_ready_for_draws = false;
                    }
                }
                PendingOp::EndSpotShadowTile => {
                    tile_ready_for_draws = false;
                }
                PendingOp::DrawShadow {
                    cutout,
                    cull_cw,
                    tex_bg_key,
                    object_index,
                    instance_count,
                    geometry,
                } => {
                    if !tile_ready_for_draws {
                        continue;
                    }
                    self.encode_shadow_draw_op(
                        &mut pass,
                        true,
                        *cutout,
                        *cull_cw,
                        *tex_bg_key,
                        *object_index,
                        *instance_count,
                        *geometry,
                        &mut state,
                        stats,
                    );
                }
                _ => {}
            }
        }
    }

    fn encode_ldr_pass(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        color_load: wgpu::LoadOp<wgpu::Color>,
        run_bloom: bool,
        ops: &[PendingOp],
        ts_token: Option<(usize, u32, u32)>,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("openkor-ldr-pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &self.targets.scene_ldr_view,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: color_load,
                    store: wgpu::StoreOp::Store,
                },
                depth_slice: None,
            })],
            depth_stencil_attachment: None,
            timestamp_writes: self.profiler.timestamp_writes(ts_token),
            ..Default::default()
        });

        let mut last_2d_blend: Option<bool> = None;
        let mut last_tex_bg: Option<TexBindGroupKey> = None;
        let mut last_vb_staging = false;
        let mut last_viewport: Option<ScissorRect> = None;
        let mut last_scissor: Option<ScissorRect> = None;

        for op in ops {
            match op {
                PendingOp::ResolveHdrToLdr { discard_hdr } => {
                    pass.set_viewport(
                        0.0,
                        0.0,
                        self.targets.scene_width as f32,
                        self.targets.scene_height as f32,
                        0.0,
                        1.0,
                    );
                    pass.set_scissor_rect(
                        0,
                        0,
                        self.targets.scene_width,
                        self.targets.scene_height,
                    );
                    let ub_offset = if self
                        .render_debug_tiles
                        .contains(RenderDebugView::Overexposure)
                    {
                        self.resolve_post_ub_stride * 4
                    } else if run_bloom {
                        self.resolve_post_ub_stride
                    } else {
                        0
                    };
                    pass.set_pipeline(&self.pipeline.resolve_post_pipeline);
                    pass.set_bind_group(0, &self.resolve_post_ub_bg, &[ub_offset]);
                    pass.set_bind_group(1, &self.resolve_post_tex_bg, &[]);
                    pass.draw(0..3, 0..1);
                    if *discard_hdr
                        && let Some(tile_idx) = self
                            .render_debug_tiles
                            .tile_index_of(RenderDebugView::ShadowAtlas)
                        && let Some(atlas) = &self.spot_shadow_targets.active
                    {
                        let sw = self.targets.scene_width;
                        let sh = self.targets.scene_height;
                        let (px, py, pw, ph) = if self.render_debug_tiles.count <= 1 {
                            let pad = 12u32.min(sw / 8).min(sh / 8);
                            let max_w = sw.saturating_sub(pad.saturating_mul(2)).max(1);
                            let max_h = sh.saturating_sub(pad.saturating_mul(2)).max(1);
                            let cols = atlas.layout.grid_cols.max(1);
                            let rows = atlas.layout.grid_rows.max(1);
                            let target_w = ((sw * 38) / 100).max(128).min(max_w);
                            let mut w = target_w;
                            let mut h = (w * rows / cols).max(1);
                            if h > max_h {
                                h = max_h;
                                w = (h * cols / rows).max(1).min(max_w);
                            }
                            let x = sw.saturating_sub(w.saturating_add(pad));
                            let y = sh.saturating_sub(h.saturating_add(pad));
                            (x, y, w, h)
                        } else {
                            self.render_debug_tiles.tile_pixel_rect(tile_idx, sw, sh)
                        };
                        pass.set_viewport(px as f32, py as f32, pw as f32, ph as f32, 0.0, 1.0);
                        pass.set_scissor_rect(px, py, pw, ph);
                        pass.set_pipeline(
                            self.pipeline
                                .spot_atlas_preview_pipeline
                                .as_ref()
                                .expect("spot atlas preview pipeline ensured"),
                        );
                        pass.set_bind_group(0, &self.spot_shadow_targets.preview_bg, &[]);
                        pass.draw(0..3, 0..1);
                    }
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
                    pass.set_pipeline(&self.pipeline.blit_readback_pipeline);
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
                        &self.buffers.ui_2d_ub,
                        &self.buffers.ui_2d_vb,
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
                            &self.pipeline.ui_2d_ldr_blend
                        } else {
                            &self.pipeline.ui_2d_ldr_opaque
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
                        self.targets.scene_width as f32,
                        self.targets.scene_height as f32,
                        0.0,
                        1.0,
                    );
                    pass.set_scissor_rect(scissor.x, scissor.y, scissor.width, scissor.height);
                    pass.set_pipeline(&self.pipeline.overlay_pipeline);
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
                | PendingOp::CullClusteredView { .. }
                | PendingOp::BeginShadowCascade { .. }
                | PendingOp::BeginSpotShadowTile { .. }
                | PendingOp::DrawShadow { .. }
                | PendingOp::EndShadowCascade
                | PendingOp::EndSpotShadowTile
                | PendingOp::BeginEnvProbeFace { .. }
                | PendingOp::ClearEnvProbe { .. }
                | PendingOp::DrawEnvProbe { .. }
                | PendingOp::EndEnvProbeFace
                | PendingOp::GenerateEnvProbeMips { .. }
                | PendingOp::BeginSideMirror { .. }
                | PendingOp::EndSideMirror
                | PendingOp::ResolveSideMirror { .. }
                | PendingOp::BeginPrepass { .. }
                | PendingOp::DrawPrepass { .. }
                | PendingOp::EndPrepass
                | PendingOp::DepthResolve
                | PendingOp::ExecuteGtao
                | PendingOp::ExecuteSsr { .. }
                | PendingOp::BeginPostSsr1x
                | PendingOp::ClearPostSsr1x { .. }
                | PendingOp::DrawPostSsr1x { .. }
                | PendingOp::DrawPostSsr1x2D { .. }
                | PendingOp::EndPostSsr1x
                | PendingOp::BeginCabMsaa { .. }
                | PendingOp::ClearCabMsaa { .. }
                | PendingOp::DrawCabMsaa { .. }
                | PendingOp::DrawCabMsaa2D { .. }
                | PendingOp::EndCabMsaa
                | PendingOp::DrawScene { .. }
                | PendingOp::DrawHdr2D { .. }
                | PendingOp::ClearLdr { .. }
                | PendingOp::SnapshotScene
                | PendingOp::CaptureGlassRefraction { .. } => {}
            }
        }
    }

    #[inline]
    fn max_objects_staging_bytes(&self) -> usize {
        let limit = usize::try_from(self.device.limits().max_storage_buffer_binding_size)
            .unwrap_or(usize::MAX);
        (MAX_STAGING_BYTES_PER_FLUSH / 2).min(limit / 2)
    }

    pub(super) fn maybe_flush_for_staging(&mut self, incoming_bytes: usize) {
        if !self.pending_ops.is_empty()
            && self.staging.approx_bytes().saturating_add(incoming_bytes)
                > MAX_STAGING_BYTES_PER_FLUSH
        {
            self.flush();
        }
    }

    pub(super) fn maybe_flush_for_staging_with_objects(
        &mut self,
        incoming_bytes: usize,
        incoming_objects_bytes: usize,
    ) {
        if self.pending_ops.is_empty() {
            return;
        }
        let max_obj = self.max_objects_staging_bytes();
        let curr_obj_bytes = self.staging.objects.len() * 4;
        if self.staging.approx_bytes().saturating_add(incoming_bytes) > MAX_STAGING_BYTES_PER_FLUSH
            || curr_obj_bytes.saturating_add(incoming_objects_bytes) > max_obj
        {
            self.flush();
        }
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
