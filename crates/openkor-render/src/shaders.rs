//! WGSL shader modules and `#![forbid(unsafe_code)]`-safe uniform/vertex byte packing.

use crate::math::camera_world_pos_from_view;
use crate::types::{
    BlendFactor, Draw3DState, GpuVertex, LightType, MAX_SHADER_LIGHTS, OverlayVertex,
};

/// Word count (`u32` / `f32`) of [`GpuVertex`] (`19 * 4 = 76` bytes).
pub const GPU_VERTEX_FLOATS: usize = 19;
pub const GPU_VERTEX_STRIDE: u64 = (GPU_VERTEX_FLOATS * 4) as u64;

/// Word count (`u32`) of [`OverlayVertex`] (`5 * 4 = 20` bytes).
pub const OVERLAY_VERTEX_WORDS: usize = 5;
pub const OVERLAY_VERTEX_STRIDE: u64 = (OVERLAY_VERTEX_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `DrawUniforms` (`356 * 4 = 1424` bytes, 16-byte aligned).
pub const DRAW_UNIFORMS_WORDS: usize = 356;
pub const DRAW_UNIFORMS_SIZE: u64 = (DRAW_UNIFORMS_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `ClearUniforms` (`8 * 4 = 32` bytes).
pub const CLEAR_UNIFORMS_WORDS: usize = 8;
pub const CLEAR_UNIFORMS_SIZE: u64 = (CLEAR_UNIFORMS_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `BlitUniforms` (`8 * 4 = 32` bytes).
pub const BLIT_UNIFORMS_WORDS: usize = 8;
pub const BLIT_UNIFORMS_SIZE: u64 = (BLIT_UNIFORMS_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `OverlayUniforms` (`4 * 4 = 16` bytes).
pub const OVERLAY_UNIFORMS_WORDS: usize = 4;
pub const OVERLAY_UNIFORMS_SIZE: u64 = (OVERLAY_UNIFORMS_WORDS * 4) as u64;

/// Appends packed `f32` words for a slice of [`GpuVertex`] into `out`.
pub fn push_gpu_vertices(verts: &[GpuVertex], out: &mut Vec<f32>) {
    out.reserve(verts.len() * GPU_VERTEX_FLOATS);
    for v in verts {
        out.extend_from_slice(&v.pos);
        out.extend_from_slice(&v.normal);
        out.extend_from_slice(&v.color);
        out.extend_from_slice(&v.spec);
        out.extend_from_slice(&v.uv0);
        out.extend_from_slice(&v.uv1);
    }
}

/// Appends packed `u32` words for a slice of [`OverlayVertex`] into `out`.
pub fn push_overlay_vertices(verts: &[OverlayVertex], out: &mut Vec<u32>) {
    out.reserve(verts.len() * OVERLAY_VERTEX_WORDS);
    for v in verts {
        out.push(v.x.to_bits());
        out.push(v.y.to_bits());
        out.push(v.u.to_bits());
        out.push(v.v.to_bits());
        out.push(v.rgba);
    }
}

/// Reverses the Z row of a column-major Direct3D 7 `[0, 1]` projection matrix in `f64`
/// (`z_row_rev = w_row - z_row`), mapping `near = 0 -> 1` and `far = 1 -> 0` analytically
/// without `f32` catastrophic cancellation near the far plane.
#[must_use]
pub fn reverse_z_proj_matrix(proj: &[f32; 16]) -> [f32; 16] {
    let mut out = *proj;
    for col in 0..4 {
        let z = f64::from(proj[col * 4 + 2]);
        let w = f64::from(proj[col * 4 + 3]);
        out[col * 4 + 2] = (w - z) as f32;
    }
    out
}

/// Packed uniform arguments for `SCENE_WGSL` matching exact WGSL struct layout (`1424` bytes).
pub struct PackedDrawUniforms {
    pub words: [u32; DRAW_UNIFORMS_WORDS],
}

impl PackedDrawUniforms {
    /// Packs a [`Draw3DState`] draw call into WGSL `DrawUniforms` layout.
    pub fn from_draw_3d(
        state: &Draw3DState,
        clip_remap: [f32; 4],
        has_tex0: bool,
        has_tex1: bool,
        tex0_has_color_key: bool,
    ) -> Self {
        struct WordPacker {
            words: [u32; DRAW_UNIFORMS_WORDS],
            cursor: usize,
        }
        impl WordPacker {
            fn push_f4(&mut self, vals: [f32; 4]) {
                for f in vals {
                    self.words[self.cursor] = f.to_bits();
                    self.cursor += 1;
                }
            }
            fn push_u4(&mut self, vals: [u32; 4]) {
                for u in vals {
                    self.words[self.cursor] = u;
                    self.cursor += 1;
                }
            }
            fn push_mat4(&mut self, m: &[f32; 16]) {
                for f in m {
                    self.words[self.cursor] = f.to_bits();
                    self.cursor += 1;
                }
            }
        }

        let mut p = WordPacker {
            words: [0u32; DRAW_UNIFORMS_WORDS],
            cursor: 0,
        };

        // 0..80: world, view, proj (Reversed-Z), tex_mat0, tex_mat1
        p.push_mat4(&state.world_matrix);
        p.push_mat4(&state.view_matrix);
        let proj_rev = reverse_z_proj_matrix(&state.proj_matrix);
        p.push_mat4(&proj_rev);
        p.push_mat4(&state.stages[0].tex_matrix);
        p.push_mat4(&state.stages[1].tex_matrix);

        // 80..84: viewport (logical)
        p.push_f4([
            state.logical_viewport.x,
            state.logical_viewport.y,
            state.logical_viewport.width,
            state.logical_viewport.height,
        ]);
        // 84..88: vp_remap
        p.push_f4(clip_remap);

        // 88..96: hud_xform_x, hud_xform_y (applied in shader for XYZRHW when !apply_to_viewport)
        if state.is_rhw && state.hud_xform.active && !state.hud_xform.apply_to_viewport {
            p.push_f4([
                state.hud_xform.src_anchor_x,
                state.hud_xform.scale_x,
                state.hud_xform.dst_anchor_x,
                0.0,
            ]);
            p.push_f4([
                state.hud_xform.src_anchor_y,
                state.hud_xform.scale_y,
                state.hud_xform.dst_anchor_y,
                0.0,
            ]);
        } else {
            p.push_f4([0.0, 1.0, 0.0, 0.0]);
            p.push_f4([0.0, 1.0, 0.0, 0.0]);
        }

        let lighting_on = state.lighting_enable && !state.is_rhw && state.has_normal;
        // 96..100: flags0 (is_rhw, has_diffuse, has_specular, lighting)
        p.push_u4([
            u32::from(state.is_rhw),
            u32::from(state.has_diffuse),
            u32::from(state.has_specular),
            u32::from(lighting_on),
        ]);
        // 100..104: flags1 (color_vertex, diff_mat_src, amb_mat_src, emis_mat_src)
        p.push_u4([
            u32::from(state.color_vertex),
            state.diff_mat_src,
            state.amb_mat_src,
            state.emis_mat_src,
        ]);
        // 104..108: flags2 (tex_trans_flags0, tex_trans_flags1, tex_coord_idx0, tex_coord_idx1)
        p.push_u4([
            state.stages[0].tex_transform_flags,
            state.stages[1].tex_transform_flags,
            state.stages[0].tex_coord_index,
            state.stages[1].tex_coord_index,
        ]);

        let light_count = if lighting_on {
            state.light_count.min(MAX_SHADER_LIGHTS) as u32
        } else {
            0
        };
        // 108..112: flags3 (light_count, fog_enable, fog_mode, specular_enable)
        p.push_u4([
            light_count,
            u32::from(state.fog_enable),
            state.fog_mode,
            u32::from(state.specular_enable),
        ]);

        let s0_active = state.stages[0].color_op > 1;
        let (alpha_test, alpha_func, alpha_ref) = if state.alpha_test_enable {
            (
                1u32,
                state.alpha_func as u32,
                f32::from(state.alpha_ref) / 255.0,
            )
        } else if state.color_key_enable && s0_active && has_tex0 && tex0_has_color_key {
            (1u32, 5u32 /* GREATER */, 0.5f32)
        } else if state.alpha_blend_enable
            && state.src_blend == BlendFactor::SrcAlpha
            && state.dst_blend == BlendFactor::InvSrcAlpha
            && state.z_enable
            && state.z_write_enable
        {
            // Discard strictly-transparent fragments so ARGB4444 alpha-blended quads (e.g. Ka50 rotor)
            // do not write near depth into the Z-buffer and punch sky-colored holes through forest.
            (1u32, 5u32 /* GREATER */, 0.0f32)
        } else {
            (0u32, 8u32, 0.0f32)
        };
        // 112..116: flags4 (has_tex0, has_tex1, alpha_test, alpha_func)
        p.push_u4([
            u32::from(has_tex0),
            u32::from(has_tex1),
            alpha_test,
            alpha_func,
        ]);
        // 116..120: flags5 (sharp_2d, 0, 0, 0)
        p.push_u4([0, 0, 0, 0]);

        // 120..136: global_ambient, mat_diffuse, mat_ambient, mat_emissive
        p.push_f4(state.global_ambient);
        p.push_f4(state.material.diffuse);
        p.push_f4(state.material.ambient);
        p.push_f4(state.material.emissive);

        // 136..144: fog_params (start, end, density, alpha_ref), fog_color
        p.push_f4([state.fog_start, state.fog_end, state.fog_density, alpha_ref]);
        p.push_f4(state.fog_color);

        // 144..152: stage0_op, stage1_op
        let s0 = &state.stages[0];
        let s1 = &state.stages[1];
        p.push_u4([
            s0.color_op,
            (s0.color_arg1 & 0xFF) | ((s0.color_arg2 & 0xFF) << 8),
            s0.alpha_op,
            (s0.alpha_arg1 & 0xFF) | ((s0.alpha_arg2 & 0xFF) << 8),
        ]);
        p.push_u4([
            s1.color_op,
            (s1.color_arg1 & 0xFF) | ((s1.color_arg2 & 0xFF) << 8),
            s1.alpha_op,
            (s1.alpha_arg1 & 0xFF) | ((s1.alpha_arg2 & 0xFF) << 8),
        ]);

        // 152..156: tex_factor
        p.push_f4(state.tex_factor);

        // 156..160: cam_world_pos
        let cam = camera_world_pos_from_view(&state.view_matrix);
        p.push_f4([cam[0], cam[1], cam[2], 0.0]);

        // 160..164: stage1_planar_refl
        if !state.is_rhw && has_tex1 && s1.planar_refl_active {
            p.push_f4([s1.planar_refl_scale[0], s1.planar_refl_scale[1], 1.0, 0.0]);
        } else {
            p.push_f4([0.0, 0.0, 0.0, 0.0]);
        }

        // 164..356: lights[8] (24 words each = 192 words)
        for (i, l) in state.lights.iter().enumerate().take(MAX_SHADER_LIGHTS) {
            if (i as u32) < light_count {
                let lt = l.kind as u32 as f32;
                match l.kind {
                    LightType::Directional => {
                        p.push_f4([l.direction[0], l.direction[1], l.direction[2], 0.0]);
                    }
                    LightType::Point | LightType::Spot => {
                        p.push_f4([l.position[0], l.position[1], l.position[2], 1.0]);
                    }
                }
                p.push_f4(l.diffuse);
                p.push_f4(l.ambient);
                p.push_f4([
                    l.attenuation[0],
                    l.attenuation[1],
                    l.attenuation[2],
                    l.range,
                ]);

                if matches!(l.kind, LightType::Spot) {
                    let (dx, dy, dz) = (l.direction[0], l.direction[1], l.direction[2]);
                    let len =
                        openkor_math::safe_sqrt(f64::from(dx * dx + dy * dy + dz * dz)) as f32;
                    let (nx, ny, nz) = if len > 1e-6 {
                        (dx / len, dy / len, dz / len)
                    } else {
                        (0.0, 0.0, 1.0)
                    };
                    let phi = if l.phi.is_finite() {
                        l.phi.clamp(0.0, core::f32::consts::PI)
                    } else {
                        0.0
                    };
                    let theta = if l.theta.is_finite() {
                        l.theta.clamp(0.0, phi)
                    } else {
                        0.0
                    };
                    let falloff = if l.falloff.is_finite() {
                        l.falloff
                    } else {
                        0.0
                    };
                    p.push_f4([nx, ny, nz, lt]);
                    p.push_f4([(theta * 0.5).cos(), (phi * 0.5).cos(), falloff, 0.0]);
                } else {
                    p.push_f4([0.0, 0.0, 1.0, lt]);
                    p.push_f4([1.0, 1.0, 0.0, 0.0]);
                }
            } else {
                for _ in 0..6 {
                    p.push_f4([0.0; 4]);
                }
            }
        }

        debug_assert_eq!(p.cursor, DRAW_UNIFORMS_WORDS);
        Self { words: p.words }
    }

    /// Packs uniform state for batched 2D HUD/sprite quads (`Flush2DQuadBatch`).
    pub fn for_2d_quads(
        logical_w: u32,
        logical_h: u32,
        has_tex0: bool,
        sharp_2d: bool,
        color_key: bool,
    ) -> Self {
        let mut st = Draw3DState {
            is_rhw: true,
            has_diffuse: true,
            has_specular: false,
            specular_enable: false,
            fog_enable: false,
            logical_viewport: crate::types::LogicalViewport::new(
                0.0,
                0.0,
                logical_w.max(1) as f32,
                logical_h.max(1) as f32,
            ),
            alpha_test_enable: color_key,
            alpha_func: crate::types::CompareFunc::Greater,
            ..Default::default()
        };
        if has_tex0 {
            st.stages[0].color_op = 4; // MODULATE (TEXTURE * DIFFUSE)
            st.stages[0].color_arg1 = 2; // TEXTURE
            st.stages[0].color_arg2 = 0; // DIFFUSE
            st.stages[0].alpha_op = 4; // MODULATE (TEXTURE.a * DIFFUSE.a)
            st.stages[0].alpha_arg1 = 2; // TEXTURE
            st.stages[0].alpha_arg2 = 0; // DIFFUSE
        } else {
            st.stages[0].color_op = 2; // SELECTARG1 (DIFFUSE)
            st.stages[0].color_arg1 = 0;
            st.stages[0].alpha_op = 2;
            st.stages[0].alpha_arg1 = 0;
        }
        st.stages[1].color_op = 1; // DISABLE
        st.stages[1].alpha_op = 1;
        // Exact 0.004f threshold matching Flush2DQuadBatch in d3d7_hal.cpp:1587
        let mut packed = Self::from_draw_3d(&st, [1.0, 1.0, 0.0, 0.0], has_tex0, false, false);
        if color_key {
            packed.words[139] = 0.004f32.to_bits();
        }
        packed.words[116] = u32::from(has_tex0 && sharp_2d);
        packed
    }
}

/// Packs `ClearUniforms` (`color: vec4<f32>`, `depth_pad: vec4<f32>`).
pub fn pack_clear_uniforms(color: [f32; 4], depth: f32) -> [u32; CLEAR_UNIFORMS_WORDS] {
    [
        color[0].to_bits(),
        color[1].to_bits(),
        color[2].to_bits(),
        color[3].to_bits(),
        depth.to_bits(),
        0,
        0,
        0,
    ]
}

/// Packs `BlitUniforms` (`uv_rect: vec4<f32>`, `flags: vec4<u32>`).
pub fn pack_blit_uniforms(
    uv_rect: [f32; 4],
    force_opaque_alpha: bool,
    linearize_srgb: bool,
) -> [u32; BLIT_UNIFORMS_WORDS] {
    pack_blit_uniforms_ext(uv_rect, force_opaque_alpha, linearize_srgb, false)
}

/// Packs `BlitUniforms` with optional retail `Dial_Update` windscreen refraction (`flags.z`).
pub fn pack_blit_uniforms_ext(
    uv_rect: [f32; 4],
    force_opaque_alpha: bool,
    linearize_srgb: bool,
    glass_refract: bool,
) -> [u32; BLIT_UNIFORMS_WORDS] {
    [
        uv_rect[0].to_bits(),
        uv_rect[1].to_bits(),
        uv_rect[2].to_bits(),
        uv_rect[3].to_bits(),
        u32::from(force_opaque_alpha),
        u32::from(linearize_srgb),
        u32::from(glass_refract),
        0,
    ]
}

/// Packs `BlitUniforms` for unclamped HDR-to-HDR pass-through (`flags.w = 1`, MSAA seed).
pub fn pack_blit_uniforms_hdr_passthrough() -> [u32; BLIT_UNIFORMS_WORDS] {
    [
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        1.0f32.to_bits(),
        1.0f32.to_bits(),
        0,
        0,
        0,
        1,
    ]
}

/// Packs `OverlayUniforms` (`screen_size: vec4<f32>`).
pub fn pack_overlay_uniforms(screen_w: u32, screen_h: u32) -> [u32; OVERLAY_UNIFORMS_WORDS] {
    [
        (screen_w.max(1) as f32).to_bits(),
        (screen_h.max(1) as f32).to_bits(),
        0,
        0,
    ]
}

/// Main Direct3D 7 3D + 2D immediate-mode WGSL shader (`[0, 1]` native depth).
pub const SCENE_WGSL: &str = r#"
struct GpuLight {
    pos_dir: vec4<f32>,
    diffuse: vec4<f32>,
    ambient: vec4<f32>,
    atten_range: vec4<f32>,
    spot_dir_type: vec4<f32>,
    spot_params: vec4<f32>,
};

struct DrawUniforms {
    world: mat4x4<f32>,
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    tex_mat0: mat4x4<f32>,
    tex_mat1: mat4x4<f32>,
    viewport: vec4<f32>,
    vp_remap: vec4<f32>,
    hud_xform_x: vec4<f32>,
    hud_xform_y: vec4<f32>,
    flags0: vec4<u32>,       // is_rhw, has_diffuse, has_specular, lighting
    flags1: vec4<u32>,       // color_vertex, diff_mat_src, amb_mat_src, emis_mat_src
    flags2: vec4<u32>,       // tex_trans_flags0, tex_trans_flags1, tex_coord_idx0, tex_coord_idx1
    flags3: vec4<u32>,       // light_count, fog_enable, fog_mode, specular_enable
    flags4: vec4<u32>,       // has_tex0, has_tex1, alpha_test, alpha_func
    flags5: vec4<u32>,       // sharp_2d, pad, pad, pad
    global_ambient: vec4<f32>,
    mat_diffuse: vec4<f32>,
    mat_ambient: vec4<f32>,
    mat_emissive: vec4<f32>,
    fog_params: vec4<f32>,   // start, end, density, alpha_ref
    fog_color: vec4<f32>,
    stage0_op: vec4<u32>,    // color_op, color_args, alpha_op, alpha_args
    stage1_op: vec4<u32>,
    tex_factor: vec4<f32>,
    cam_world_pos: vec4<f32>,
    stage1_planar_refl: vec4<f32>,
    lights: array<GpuLight, 8>,
};

@group(0) @binding(0) var<uniform> u: DrawUniforms;
@group(1) @binding(0) var t_tex0: texture_2d<f32>;
@group(1) @binding(1) var s_tex0: sampler;
@group(1) @binding(2) var t_tex1: texture_2d<f32>;
@group(1) @binding(3) var s_tex1: sampler;

struct VsIn {
    @location(0) pos: vec4<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) spec: vec4<f32>,
    @location(4) uv0: vec2<f32>,
    @location(5) uv1: vec2<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) diffuse: vec4<f32>,
    @location(1) spec: vec4<f32>,
    @location(2) uv0: vec2<f32>,
    @location(3) uv1: vec2<f32>,
    @location(4) fog_factor: f32,
    @location(5) world_pos: vec3<f32>,
};

fn eval_stage_uv(
    stage_uv: vec2<f32>,
    coord_idx: u32,
    trans_flags: u32,
    tex_mat: mat4x4<f32>,
    view_pos: vec3<f32>,
    view_norm: vec3<f32>,
) -> vec2<f32> {
    let tci_mode = coord_idx & 0xFFFF0000u;
    var tc: vec4<f32>;
    if (tci_mode == 0x00010000u) {
        tc = vec4<f32>(view_norm, 1.0);
    } else if (tci_mode == 0x00020000u) {
        tc = vec4<f32>(view_pos, 1.0);
    } else if (tci_mode == 0x00030000u) {
        let vp_len = length(view_pos);
        let i_vec = select(vec3<f32>(0.0, 0.0, 1.0), view_pos / vp_len, vp_len > 1e-6);
        let vn_len = length(view_norm);
        let n_vec = select(vec3<f32>(0.0, 0.0, 1.0), view_norm / vn_len, vn_len > 1e-6);
        tc = vec4<f32>(reflect(i_vec, n_vec), 1.0);
    } else {
        tc = vec4<f32>(stage_uv.x, stage_uv.y, 1.0, 1.0);
    }
    let cnt = trans_flags & 0xFFu;
    if (cnt > 0u) {
        var tr = tex_mat * tc;
        if ((trans_flags & 256u) != 0u) {
            var denom = 1.0;
            if (cnt == 3u) {
                denom = tr.z;
            } else if (cnt >= 4u) {
                denom = tr.w;
            }
            if (abs(denom) > 1e-6) {
                return tr.xy / denom;
            }
        }
        return tr.xy;
    }
    return tc.xy;
}

fn pick_mat_source(src_mode: u32, mat_col: vec4<f32>, v_color: vec4<f32>, v_spec: vec4<f32>) -> vec4<f32> {
    if (u.flags1.x == 0u || src_mode == 0u) {
        return mat_col;
    }
    if (src_mode == 1u) {
        return select(mat_col, v_color, u.flags0.y != 0u);
    }
    if (src_mode == 2u) {
        return select(mat_col, v_spec, u.flags0.z != 0u);
    }
    return mat_col;
}

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    out.fog_factor = 1.0;
    var clip: vec4<f32>;

    if (u.flags0.x != 0u) {
        // XYZRHW transformed vertex (native [0, 1] depth)
        let rhw = select(1.0, in.pos.w, abs(in.pos.w) > 1e-7 && in.pos.w > 0.0);
        let w = 1.0 / rhw;
        let vw = max(u.viewport.z, 1.0);
        let vh = max(u.viewport.w, 1.0);
        let rx = u.hud_xform_x.z + (in.pos.x - u.hud_xform_x.x) * u.hud_xform_x.y;
        let ry = u.hud_xform_y.z + (in.pos.y - u.hud_xform_y.x) * u.hud_xform_y.y;
        let ndc_x = ((rx - u.viewport.x) / vw) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((ry - u.viewport.y) / vh) * 2.0;
        let ndc_z = 1.0 - clamp(in.pos.z, 0.0, 1.0);
        clip = vec4<f32>(ndc_x * w, ndc_y * w, ndc_z * w, w);

        out.diffuse = in.color;
        // Preserve all 4 components of spec when !has_specular (carries UV clamp for uSharp2D).
        out.spec = select(in.spec, vec4<f32>(in.spec.rgb, 0.0), u.flags0.z != 0u);
        out.uv0 = in.uv0;
        out.uv1 = in.uv1;
        out.world_pos = vec3<f32>(0.0);
        if (u.flags3.y != 0u && u.flags0.z != 0u) {
            out.fog_factor = clamp(in.spec.a, 0.0, 1.0);
        }
    } else {
        // XYZ untransformed 3D vertex (D3D7 clip-space depth is natively [0, 1])
        let world_pos = u.world * vec4<f32>(in.pos.xyz, 1.0);
        out.world_pos = world_pos.xyz;
        let view_pos = u.view * world_pos;
        clip = u.proj * view_pos;

        let world_mat3 = mat3x3<f32>(u.world[0].xyz, u.world[1].xyz, u.world[2].xyz);
        var world_norm = world_mat3 * in.normal;
        let n_len = length(world_norm);
        if (n_len > 1e-6) {
            world_norm = world_norm / n_len;
        }
        let view_mat3 = mat3x3<f32>(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
        let view_norm = view_mat3 * world_norm;

        out.uv0 = eval_stage_uv(in.uv0, u.flags2.z, u.flags2.x, u.tex_mat0, view_pos.xyz, view_norm);
        out.uv1 = eval_stage_uv(in.uv1, u.flags2.w, u.flags2.y, u.tex_mat1, view_pos.xyz, view_norm);

        if (u.flags0.w != 0u) {
            let mat_diff = pick_mat_source(u.flags1.y, u.mat_diffuse, in.color, in.spec);
            let mat_amb = pick_mat_source(u.flags1.z, u.mat_ambient, in.color, in.spec);
            let mat_emis = pick_mat_source(u.flags1.w, u.mat_emissive, in.color, in.spec);
            var accum = mat_emis.rgb + u.global_ambient.rgb * mat_amb.rgb;
            let count = min(u.flags3.x, 8u);
            for (var i = 0u; i < count; i = i + 1u) {
                let lt = u32(u.lights[i].spot_dir_type.w + 0.5);
                if (lt == 3u) {
                    let dir = u.lights[i].pos_dir.xyz;
                    let l_len = length(dir);
                    let l_vec = select(vec3<f32>(0.0, 0.0, 1.0), -dir / l_len, l_len > 1e-6);
                    let ndotl = max(dot(world_norm, l_vec), 0.0);
                    accum = accum + u.lights[i].ambient.rgb * mat_amb.rgb
                        + ndotl * u.lights[i].diffuse.rgb * mat_diff.rgb;
                } else {
                    let to_light = u.lights[i].pos_dir.xyz - world_pos.xyz;
                    let dist = length(to_light);
                    let range = u.lights[i].atten_range.w;
                    if (range <= 0.0 || dist <= range) {
                        let l_vec = select(vec3<f32>(0.0, 0.0, 1.0), to_light / dist, dist > 1e-5);
                        let denom = u.lights[i].atten_range.x
                            + u.lights[i].atten_range.y * dist
                            + u.lights[i].atten_range.z * dist * dist;
                        var att = select(1.0, 1.0 / denom, denom > 1e-6);
                        if (lt == 2u) {
                            let rho = dot(-l_vec, u.lights[i].spot_dir_type.xyz);
                            let cos_half_theta = u.lights[i].spot_params.x;
                            let cos_half_phi = u.lights[i].spot_params.y;
                            let falloff = u.lights[i].spot_params.z;
                            var spot = 0.0;
                            if (rho > cos_half_theta) {
                                spot = 1.0;
                            } else if (rho > cos_half_phi) {
                                let t = clamp(
                                    (rho - cos_half_phi) / max(cos_half_theta - cos_half_phi, 1e-6),
                                    0.0,
                                    1.0,
                                );
                                if (falloff <= 0.0) {
                                    spot = 1.0;
                                } else {
                                    spot = pow(t, falloff);
                                }
                            }
                            att = att * spot;
                        }
                        let ndotl = max(dot(world_norm, l_vec), 0.0);
                        accum = accum + att * (
                            u.lights[i].ambient.rgb * mat_amb.rgb
                            + ndotl * u.lights[i].diffuse.rgb * mat_diff.rgb
                        );
                    }
                }
            }
            out.diffuse = vec4<f32>(clamp(accum, vec3<f32>(0.0), vec3<f32>(1.0)), clamp(mat_diff.a, 0.0, 1.0));
            out.spec = vec4<f32>(0.0);
        } else {
            out.diffuse = in.color;
            out.spec = vec4<f32>(in.spec.rgb, 0.0);
        }

        if (u.flags3.y != 0u && u.flags3.z != 0u) {
            let eye_dist = abs(view_pos.z);
            if (u.flags3.z == 1u) {
                out.fog_factor = clamp(exp(-u.fog_params.z * eye_dist), 0.0, 1.0);
            } else if (u.flags3.z == 2u) {
                let fd = u.fog_params.z * eye_dist;
                out.fog_factor = clamp(exp(-(fd * fd)), 0.0, 1.0);
            } else {
                let span = max(u.fog_params.y - u.fog_params.x, 0.001);
                out.fog_factor = clamp((u.fog_params.y - eye_dist) / span, 0.0, 1.0);
            }
        }
    }

    // Apply clamped-viewport clip-space XY remap (identity [1, 1, 0, 0] for in-bounds viewports).
    clip.x = clip.x * u.vp_remap.x + clip.w * u.vp_remap.z;
    clip.y = clip.y * u.vp_remap.y + clip.w * u.vp_remap.w;
    out.clip_pos = clip;
    return out;
}

fn fetch_arg(
    arg: u32,
    current: vec4<f32>,
    texel: vec4<f32>,
    has_tex: u32,
    v_diffuse: vec4<f32>,
    v_spec: vec4<f32>,
) -> vec4<f32> {
    let src = arg & 0x0Fu;
    var val = current;
    if (src == 0u) {
        val = v_diffuse;
    } else if (src == 1u) {
        val = current;
    } else if (src == 2u) {
        val = select(current, texel, has_tex != 0u);
    } else if (src == 3u) {
        val = u.tex_factor;
    } else if (src == 4u) {
        val = v_spec;
    }
    if ((arg & 0x10u) != 0u) {
        val = vec4<f32>(1.0) - val;
    }
    if ((arg & 0x20u) != 0u) {
        val = vec4<f32>(val.a);
    }
    return val;
}

fn eval_color_op(
    op: u32,
    a1: vec3<f32>,
    a2: vec3<f32>,
    diff_a: f32,
    tex_a: f32,
    fac_a: f32,
    cur_a: f32,
) -> vec3<f32> {
    let z = vec3<f32>(0.0);
    let o = vec3<f32>(1.0);
    if (op == 2u) { return a1; }
    if (op == 3u) { return a2; }
    if (op == 4u) { return a1 * a2; }
    if (op == 5u) { return clamp(a1 * a2 * 2.0, z, o); }
    if (op == 6u) { return clamp(a1 * a2 * 4.0, z, o); }
    if (op == 7u) { return clamp(a1 + a2, z, o); }
    if (op == 8u) { return clamp(a1 + a2 - vec3<f32>(0.5), z, o); }
    if (op == 9u) { return clamp((a1 + a2 - vec3<f32>(0.5)) * 2.0, z, o); }
    if (op == 10u) { return clamp(a1 - a2, z, o); }
    if (op == 11u) { return clamp(a1 + a2 - a1 * a2, z, o); }
    if (op == 12u) { return mix(a2, a1, diff_a); }
    if (op == 13u) { return mix(a2, a1, tex_a); }
    if (op == 14u) { return mix(a2, a1, fac_a); }
    if (op == 15u) { return clamp(a1 + a2 * (1.0 - tex_a), z, o); }
    if (op == 16u) { return mix(a2, a1, cur_a); }
    return a1;
}

fn eval_alpha_op(
    op: u32,
    a1: f32,
    a2: f32,
    diff_a: f32,
    tex_a: f32,
    fac_a: f32,
    cur_a: f32,
) -> f32 {
    if (op == 2u) { return a1; }
    if (op == 3u) { return a2; }
    if (op == 4u) { return a1 * a2; }
    if (op == 5u) { return clamp(a1 * a2 * 2.0, 0.0, 1.0); }
    if (op == 6u) { return clamp(a1 * a2 * 4.0, 0.0, 1.0); }
    if (op == 7u) { return clamp(a1 + a2, 0.0, 1.0); }
    if (op == 8u) { return clamp(a1 + a2 - 0.5, 0.0, 1.0); }
    if (op == 10u) { return clamp(a1 - a2, 0.0, 1.0); }
    if (op == 12u) { return mix(a2, a1, diff_a); }
    if (op == 13u) { return mix(a2, a1, tex_a); }
    if (op == 14u) { return mix(a2, a1, fac_a); }
    if (op == 15u) { return clamp(a1 + a2 * (1.0 - tex_a), 0.0, 1.0); }
    if (op == 16u) { return mix(a2, a1, cur_a); }
    return a1;
}

fn run_stage(
    st_op: vec4<u32>,
    current: vec4<f32>,
    texel: vec4<f32>,
    has_tex: u32,
    v_diffuse: vec4<f32>,
    v_spec: vec4<f32>,
) -> vec4<f32> {
    let c_op = st_op.x;
    if (c_op <= 1u) {
        return current;
    }
    let c_arg1 = st_op.y & 0xFFu;
    let c_arg2 = (st_op.y >> 8u) & 0xFFu;
    let a_op = st_op.z;
    let a_arg1 = st_op.w & 0xFFu;
    let a_arg2 = (st_op.w >> 8u) & 0xFFu;
    let ca1 = fetch_arg(c_arg1, current, texel, has_tex, v_diffuse, v_spec);
    let ca2 = fetch_arg(c_arg2, current, texel, has_tex, v_diffuse, v_spec);
    let tex_a = select(current.a, texel.a, has_tex != 0u);
    let out_rgb = eval_color_op(c_op, ca1.rgb, ca2.rgb, v_diffuse.a, tex_a, u.tex_factor.a, current.a);
    var out_a = current.a;
    if (a_op > 1u) {
        let aa1 = fetch_arg(a_arg1, current, texel, has_tex, v_diffuse, v_spec);
        let aa2 = fetch_arg(a_arg2, current, texel, has_tex, v_diffuse, v_spec);
        out_a = eval_alpha_op(a_op, aa1.a, aa2.a, v_diffuse.a, tex_a, u.tex_factor.a, current.a);
    }
    return vec4<f32>(out_rgb, out_a);
}

fn pass_alpha_func(fn_id: u32, a: f32, ref_a: f32) -> bool {
    if (fn_id == 1u) { return false; }
    if (fn_id == 2u) { return a < ref_a; }
    if (fn_id == 3u) { return abs(a - ref_a) < (0.5 / 255.0); }
    if (fn_id == 4u) { return a <= ref_a + (0.5 / 255.0); }
    if (fn_id == 5u) { return a > ref_a + (0.25 / 255.0); }
    if (fn_id == 6u) { return abs(a - ref_a) >= (0.5 / 255.0); }
    if (fn_id == 7u) { return a >= ref_a - (0.25 / 255.0); }
    return true;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Compute derivatives & sample both textures in strictly uniform control flow before any discard.
    let tex_size = vec2<f32>(textureDimensions(t_tex0, 0));
    let p = in.uv0 * tex_size;
    let fw = clamp(fwidth(p), vec2<f32>(1e-5), vec2<f32>(1.0));

    var uv0 = in.uv0;
    if (u.flags5.x != 0u && u.flags4.x != 0u) {
        let tx = p - vec2<f32>(0.5);
        let fl = floor(tx);
        let fr = fract(tx);
        let aa = clamp((fr - vec2<f32>(0.5)) / fw + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
        uv0 = clamp((fl + aa + vec2<f32>(0.5)) / tex_size, in.spec.xy, in.spec.zw);
    }

    var uv1 = in.uv1;
    if (u.stage1_planar_refl.z > 0.5) {
        let d = u.cam_world_pos.xyz - in.world_pos;
        let h_floor = 2.2;
        let diff = d.z - h_floor;
        let dz_eff = h_floor + 0.5 * (diff + sqrt(diff * diff + 1.0));
        uv1 = vec2<f32>(
            0.5 - 0.5 * u.stage1_planar_refl.x * d.x / dz_eff,
            0.5 - 0.5 * u.stage1_planar_refl.y * d.y / dz_eff,
        );
    }

    let t0_raw = textureSample(t_tex0, s_tex0, uv0);
    let t1_raw = textureSample(t_tex1, s_tex1, uv1);

    let t0 = select(vec4<f32>(1.0), t0_raw, u.flags4.x != 0u);
    var cur = run_stage(u.stage0_op, in.diffuse, t0, u.flags4.x, in.diffuse, in.spec);
    if (u.stage0_op.x > 1u && u.stage1_op.x > 1u) {
        let t1 = select(vec4<f32>(1.0), t1_raw, u.flags4.y != 0u);
        cur = run_stage(u.stage1_op, cur, t1, u.flags4.y, in.diffuse, in.spec);
    }
    if (u.flags3.w != 0u) {
        cur = vec4<f32>(clamp(cur.rgb + in.spec.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), cur.a);
    }

    if (u.flags4.z != 0u) {
        if (!pass_alpha_func(u.flags4.w, cur.a, u.fog_params.w)) {
            discard;
        }
    }

    if (u.flags3.y != 0u) {
        cur = vec4<f32>(mix(u.fog_color.rgb, cur.rgb, in.fog_factor), cur.a);
    }
    return cur;
}
"#;

/// Fullscreen-triangle scissored clear shader (supports color-only, depth-only, and color+depth).
pub const CLEAR_WGSL: &str = r#"
struct ClearUniforms {
    color: vec4<f32>,
    depth_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ClearUniforms;

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = pos[idx];
    return vec4<f32>(p.x, p.y, u.depth_pad.x, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return u.color;
}
"#;

/// Fullscreen-triangle blit shader for 2D presentation, readback downsampling, swapchain present,
/// and retail `Dial_Update` windscreen refraction (`flags.z != 0`).
pub const BLIT_WGSL: &str = r#"
struct BlitUniforms {
    uv_rect: vec4<f32>,
    flags: vec4<u32>, // x = force_opaque_alpha, y = linearize_srgb, z = glass_refract, w = preserve_hdr
};

@group(0) @binding(0) var<uniform> u: BlitUniforms;
@group(1) @binding(0) var t_src: texture_2d<f32>;
@group(1) @binding(1) var s_src: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var base_uv = array<vec2<f32>, 3>(
        vec2<f32>(0.0,  1.0),
        vec2<f32>(2.0,  1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(pos[idx], 0.0, 1.0);
    out.uv = mix(u.uv_rect.xy, u.uv_rect.zw, base_uv[idx]);
    return out;
}

fn srgb_to_linear_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.04045) {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (u.flags.z != 0u) {
        let g = floor(in.uv * 128.0);
        let w1 = sin(g.x * 1.73 + 0.4) * 0.55 + cos(g.x * 3.11 + 1.1) * 0.45;
        let w2 = sin(g.y * 1.91 + 0.9) * 0.55 + cos(g.y * 2.87 + 2.3) * 0.45;
        let du = (w1 + w2) * 0.045;
        let dv = (w1 - w2) * 0.032;
        let lo = vec2<f32>(0.005, 0.005);
        let hi = vec2<f32>(0.995, 0.995);
        let c_uv = clamp(in.uv + vec2<f32>(du, dv), lo, hi);
        let refr = textureSample(t_src, s_src, c_uv).rgb;
        let lens = 1.0 + (w1 * w2) * 0.22;
        let wet_rgb = clamp(
            mix(refr * lens, vec3<f32>(0.80, 0.86, 0.92), 0.16),
            vec3<f32>(0.0),
            vec3<f32>(1.0),
        );
        return vec4<f32>(wet_rgb, 1.0);
    }
    let texel = textureSample(t_src, s_src, in.uv);
    var rgb = select(clamp(texel.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), texel.rgb, u.flags.w != 0u);
    if (u.flags.y != 0u) {
        rgb = vec3<f32>(
            srgb_to_linear_ch(rgb.r),
            srgb_to_linear_ch(rgb.g),
            srgb_to_linear_ch(rgb.b),
        );
    }
    let raw_a = select(clamp(texel.a, 0.0, 1.0), texel.a, u.flags.w != 0u);
    let a = select(raw_a, 1.0, u.flags.x != 0u);
    return vec4<f32>(rgb, a);
}
"#;

/// `dev_menu` 2D R8 glyph-atlas triangle overlay shader.
pub const OVERLAY_WGSL: &str = r#"
struct OverlayUniforms {
    screen_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: OverlayUniforms;
@group(1) @binding(0) var t_atlas: texture_2d<f32>;
@group(1) @binding(1) var s_atlas: sampler;

struct VsIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let sw = max(u.screen_size.x, 1.0);
    let sh = max(u.screen_size.y, 1.0);
    let ndc_x = (in.pos.x / sw) * 2.0 - 1.0;
    let ndc_y = 1.0 - (in.pos.y / sh) * 2.0;
    out.pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let cov = textureSample(t_atlas, s_atlas, in.uv).r;
    return vec4<f32>(in.color.rgb, in.color.a * cov);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_and_vertex_byte_sizes_match_wgsl_alignment() {
        assert_eq!(GPU_VERTEX_STRIDE, 76);
        assert_eq!(OVERLAY_VERTEX_STRIDE, 20);
        assert_eq!(DRAW_UNIFORMS_SIZE, 1424);
        assert_eq!(DRAW_UNIFORMS_SIZE % 16, 0);
        assert_eq!(CLEAR_UNIFORMS_SIZE, 32);
        assert_eq!(BLIT_UNIFORMS_SIZE, 32);
        assert_eq!(OVERLAY_UNIFORMS_SIZE, 16);
    }

    #[test]
    fn packed_draw_uniforms_field_offsets_match_wgsl() {
        let st = Draw3DState {
            is_rhw: true,
            fog_enable: true,
            fog_start: 10.0,
            fog_end: 100.0,
            fog_density: 0.25,
            alpha_test_enable: true,
            alpha_func: crate::types::CompareFunc::Greater,
            alpha_ref: 128,
            ..Default::default()
        };

        let packed =
            PackedDrawUniforms::from_draw_3d(&st, [1.5, 2.0, -0.5, 0.25], true, false, false);
        assert_eq!(f32::from_bits(packed.words[84]), 1.5);
        assert_eq!(f32::from_bits(packed.words[87]), 0.25);
        assert_eq!(packed.words[96], 1); // is_rhw
        assert_eq!(packed.words[109], 1); // fog_enable
        assert_eq!(packed.words[112], 1); // has_tex0
        assert_eq!(packed.words[114], 1); // alpha_test
        assert_eq!(packed.words[115], 5); // GREATER
        assert_eq!(f32::from_bits(packed.words[136]), 10.0);
        assert_eq!(f32::from_bits(packed.words[137]), 100.0);
        assert_eq!(f32::from_bits(packed.words[138]), 0.25);
        assert!((f32::from_bits(packed.words[139]) - (128.0 / 255.0)).abs() < 1e-6);

        // Verify 2D sharp quad helper sets sharp_2d and 0.004 threshold
        let q = PackedDrawUniforms::for_2d_quads(800, 600, true, true, true);
        assert_eq!(q.words[116], 1);
        assert_eq!(f32::from_bits(q.words[139]), 0.004);

        // Alpha-blended SRCALPHA/INVSRCALPHA draws with Z-write discard strictly zero-alpha fragments
        // so transparent ARGB4444 quad corners (e.g. Ka50 rotor) do not pollute the depth buffer.
        let blend_z = Draw3DState {
            alpha_blend_enable: true,
            src_blend: BlendFactor::SrcAlpha,
            dst_blend: BlendFactor::InvSrcAlpha,
            z_enable: true,
            z_write_enable: true,
            ..Default::default()
        };
        let bz = PackedDrawUniforms::from_draw_3d(&blend_z, [0.0; 4], true, false, false);
        assert_eq!(bz.words[114], 1); // alpha_test enabled
        assert_eq!(bz.words[115], 5); // GREATER
        assert_eq!(f32::from_bits(bz.words[139]), 0.0);

        // Without Z-write, alpha-blended draws leave alpha_test disabled.
        let mut blend_noz = blend_z;
        blend_noz.z_write_enable = false;
        let bnz = PackedDrawUniforms::from_draw_3d(&blend_noz, [0.0; 4], true, false, false);
        assert_eq!(bnz.words[114], 0);
    }

    #[test]
    fn spotlight_nan_angles_and_falloff_do_not_panic_and_emit_finite_uniforms() {
        let mut st = Draw3DState {
            is_rhw: false,
            has_normal: true,
            lighting_enable: true,
            light_count: 1,
            ..Default::default()
        };
        st.lights[0] = crate::types::LightDesc {
            kind: LightType::Spot,
            position: [0.0, 0.0, 0.0],
            direction: [0.0, 0.0, 1.0],
            diffuse: [1.0; 4],
            ambient: [0.0; 4],
            attenuation: [1.0, 0.0, 0.0],
            range: 10.0,
            falloff: f32::NAN,
            theta: f32::NAN,
            phi: f32::NAN,
        };
        let packed =
            PackedDrawUniforms::from_draw_3d(&st, [1.0, 1.0, 0.0, 0.0], false, false, false);
        // Light 0 spot_params are at words 164 + 20..24
        for (offset, &bits) in packed.words[184..188].iter().enumerate() {
            assert!(
                f32::from_bits(bits).is_finite(),
                "spot_params word {} must be finite",
                184 + offset
            );
        }
    }

    #[test]
    fn reverse_z_proj_matrix_maps_near_to_one_far_to_zero_with_distant_separation() {
        // Perspective D3D7 projection: near = 1.0, far = 2200.0
        let near = 1.0_f32;
        let far = 2200.0_f32;
        let q = far / (far - near);
        let mut proj = [0.0_f32; 16];
        proj[0] = 1.0;
        proj[5] = 1.0;
        proj[10] = q;
        proj[11] = 1.0;
        proj[14] = -q * near;

        let rev = reverse_z_proj_matrix(&proj);
        let ndc_z = |z: f32| -> f32 { (rev[10] * z + rev[14]) / (rev[11] * z + rev[15]) };
        assert!((ndc_z(near) - 1.0).abs() < 1e-6);
        assert!(ndc_z(far).abs() < 1e-6);
        // Distant depths 990m vs 992m stay strictly ordered and well-separated in Reversed-Z.
        let z990 = ndc_z(990.0);
        let z992 = ndc_z(992.0);
        assert!(z990 > z992);
        assert!((z990 - z992) > 1e-6);

        // Identity matrix maps z -> 1 - z (near 0 -> 1, mid 0.5 -> 0.5, far 1 -> 0).
        let id = [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ];
        let id_rev = reverse_z_proj_matrix(&id);
        assert_eq!(id_rev[10] * 0.0 + id_rev[14], 1.0);
        assert_eq!(id_rev[10] * 0.5 + id_rev[14], 0.5);
        assert_eq!(id_rev[10] * 1.0 + id_rev[14], 0.0);
    }
}
