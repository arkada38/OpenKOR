//! Pure CPU geometry, viewport/letterbox math, `TriangleFan` triangulation, and pipeline keys.

use crate::types::{
    BlendFactor, CompareFunc, CullMode, Draw3DState, FillMode, HudTransform, PixelViewport,
    PrimitiveType, ScissorRect,
};

/// Result of clamping an unclamped native [`PixelViewport`] against render target bounds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClampedViewport {
    /// Clamped `wgpu` viewport & scissor rectangle strictly inside `[0, rt_w] x [0, rt_h]`.
    pub rect: ScissorRect,
    /// Sanitized depth range (`0.0 <= min_depth <= max_depth <= 1.0`).
    pub min_depth: f32,
    pub max_depth: f32,
    /// Clip-space XY remap `[scale_x, scale_y, offset_x, offset_y]`:
    /// `clip.x = clip.x * sx + clip.w * ox; clip.y = clip.y * sy + clip.w * oy;`
    pub clip_remap: [f32; 4],
}

/// Computes the centered 4:3 (or `fb_w:fb_h`) letterbox rect inside `(draw_w, draw_h)`,
/// matching `Platform_VideoGetLetterboxRect` in `platform_sdl.cpp`.
pub fn letterbox_rect(draw_w: u32, draw_h: u32, fb_w: u32, fb_h: u32) -> ScissorRect {
    let fw = if fb_w > 0 { fb_w } else { 800 };
    let fh = if fb_h > 0 { fb_h } else { 600 };
    let dw = if draw_w > 0 { draw_w } else { fw };
    let dh = if draw_h > 0 { draw_h } else { fh };

    let scale_x = dw as f32 / fw as f32;
    let scale_y = dh as f32 / fh as f32;
    let scale = scale_x.min(scale_y);

    let bw = ((fw as f32 * scale + 0.5) as u32).clamp(1, dw);
    let bh = ((fh as f32 * scale + 0.5) as u32).clamp(1, dh);
    let bx = (dw - bw) / 2;
    let by = (dh - bh) / 2;
    ScissorRect {
        x: bx,
        y: by,
        width: bw,
        height: bh,
    }
}

/// Applies [`HudTransform`] to a logical point `(x, y)` if active.
#[inline]
pub fn apply_hud_transform(xform: &HudTransform, x: f32, y: f32) -> (f32, f32) {
    if !xform.active {
        return (x, y);
    }
    (
        xform.dst_anchor_x + (x - xform.src_anchor_x) * xform.scale_x,
        xform.dst_anchor_y + (y - xform.src_anchor_y) * xform.scale_y,
    )
}

/// Sanitizes `[min_depth, max_depth]` into `[0.0, 1.0]` with `min_depth <= max_depth`.
#[inline]
pub fn sanitize_depth_range(min_depth: f32, max_depth: f32) -> (f32, f32) {
    let min_z = if min_depth.is_finite() {
        min_depth.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let max_z = if max_depth.is_finite() {
        max_depth.clamp(min_z, 1.0)
    } else {
        1.0
    };
    (min_z, max_z)
}

/// Sanitizes a single clear depth value into `[0.0, 1.0]`.
#[inline]
pub fn sanitize_clear_depth(z: f32) -> f32 {
    if z.is_finite() {
        z.clamp(0.0, 1.0)
    } else {
        1.0
    }
}

/// Clamps an unclamped top-down [`PixelViewport`] to `[0, rt_w] x [0, rt_h]` and derives the exact
/// clip-space remap so partially off-screen viewports (such as widescreen mirrors) render identically
/// to unclamped `glViewport` + clamped `glScissor` while remaining strictly within `wgpu` limits.
///
/// Returns `None` if the viewport is degenerate or completely outside the render target.
pub fn clamp_pixel_viewport(vp: PixelViewport, rt_w: u32, rt_h: u32) -> Option<ClampedViewport> {
    if vp.width <= 0 || vp.height <= 0 || rt_w == 0 || rt_h == 0 {
        return None;
    }

    let vx0 = i64::from(vp.x);
    let vy0 = i64::from(vp.y);
    let vw = i64::from(vp.width);
    let vh = i64::from(vp.height);
    let vx1 = vx0 + vw;
    let vy1 = vy0 + vh;

    let rt_w_i = i64::from(rt_w);
    let rt_h_i = i64::from(rt_h);

    let cx0 = vx0.clamp(0, rt_w_i);
    let cy0 = vy0.clamp(0, rt_h_i);
    let cx1 = vx1.clamp(0, rt_w_i);
    let cy1 = vy1.clamp(0, rt_h_i);
    let cw = cx1 - cx0;
    let ch = cy1 - cy0;
    if cw <= 0 || ch <= 0 {
        return None;
    }

    let (min_depth, max_depth) = sanitize_depth_range(vp.min_depth, vp.max_depth);

    let clip_remap = if cx0 == vx0 && cy0 == vy0 && cw == vw && ch == vh {
        [1.0, 1.0, 0.0, 0.0]
    } else {
        let vw_f = vw as f64;
        let vh_f = vh as f64;
        let cw_f = cw as f64;
        let ch_f = ch as f64;
        // X: screen +X == NDC +X
        let sx = (vw_f / cw_f) as f32;
        let ox = ((2 * (vx0 - cx0) + (vw - cw)) as f64 / cw_f) as f32;
        // Y: screen +Y is down while NDC +Y is up (opposite sign on offset)
        let sy = (vh_f / ch_f) as f32;
        let oy = ((2 * (cy0 - vy0) + (ch - vh)) as f64 / ch_f) as f32;
        [sx, sy, ox, oy]
    };

    Some(ClampedViewport {
        rect: ScissorRect {
            x: cx0 as u32,
            y: cy0 as u32,
            width: cw as u32,
            height: ch as u32,
        },
        min_depth,
        max_depth,
        clip_remap,
    })
}

/// Clamps an optional scissor rectangle to `[0, rt_w] x [0, rt_h]`, returning `None` if empty.
pub fn clamp_scissor_rect(rect: ScissorRect, rt_w: u32, rt_h: u32) -> Option<ScissorRect> {
    if rect.width == 0 || rect.height == 0 || rect.x >= rt_w || rect.y >= rt_h {
        return None;
    }
    let max_w = rt_w - rect.x;
    let max_h = rt_h - rect.y;
    let w = rect.width.min(max_w);
    let h = rect.height.min(max_h);
    if w == 0 || h == 0 {
        None
    } else {
        Some(ScissorRect {
            x: rect.x,
            y: rect.y,
            width: w,
            height: h,
        })
    }
}

/// Triangulates a non-indexed `TriangleFan` of `vertex_count` vertices into `TriangleList` `u32`
/// indices relative to `base_vertex`, appending into `out`. Returns the number of emitted indices.
pub fn triangulate_fan_non_indexed(
    vertex_count: usize,
    base_vertex: u32,
    out: &mut Vec<u32>,
) -> usize {
    if vertex_count < 3 {
        return 0;
    }
    let tris = vertex_count - 2;
    out.reserve(tris * 3);
    for i in 1..(vertex_count - 1) {
        out.push(base_vertex);
        out.push(base_vertex + i as u32);
        out.push(base_vertex + i as u32 + 1);
    }
    tris * 3
}

/// Triangulates an indexed `TriangleFan` into `TriangleList` `u32` indices offset by `base_vertex`,
/// clamping/skipping if any index is out of `0..vertex_count`. Returns emitted index count.
pub fn triangulate_fan_indexed(
    indices: &[u32],
    vertex_count: usize,
    base_vertex: u32,
    out: &mut Vec<u32>,
) -> Option<usize> {
    if indices.len() < 3 || vertex_count == 0 {
        return Some(0);
    }
    for &idx in indices {
        if (idx as usize) >= vertex_count || base_vertex.checked_add(idx).is_none() {
            return None;
        }
    }
    let v0 = base_vertex + indices[0];
    let tris = indices.len() - 2;
    out.reserve(tris * 3);
    for i in 1..(indices.len() - 1) {
        out.push(v0);
        out.push(base_vertex + indices[i]);
        out.push(base_vertex + indices[i + 1]);
    }
    Some(tris * 3)
}

/// Computes camera world position from a D3D7 orthonormal view matrix (`d3d7_hal.cpp:2990-2994`).
#[inline]
pub fn camera_world_pos_from_view(v: &[f32; 16]) -> [f32; 3] {
    [
        -(v[0] * v[12] + v[1] * v[13] + v[2] * v[14]),
        -(v[4] * v[12] + v[5] * v[13] + v[6] * v[14]),
        -(v[8] * v[12] + v[9] * v[13] + v[10] * v[14]),
    ]
}

/// Normalized GPU blend factor pair resolving D3D7 `BOTH*` shortcuts and `SrcAlphaSat` dst clamp.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum NormBlendFactor {
    Zero,
    One,
    Src,
    OneMinusSrc,
    SrcAlpha,
    OneMinusSrcAlpha,
    DstAlpha,
    OneMinusDstAlpha,
    Dst,
    OneMinusDst,
    SrcAlphaSaturated,
}

impl NormBlendFactor {
    fn from_single(bf: BlendFactor) -> Self {
        match bf {
            BlendFactor::Zero => Self::Zero,
            BlendFactor::One | BlendFactor::BothSrcAlpha | BlendFactor::BothInvSrcAlpha => {
                Self::One
            }
            BlendFactor::SrcColor => Self::Src,
            BlendFactor::InvSrcColor => Self::OneMinusSrc,
            BlendFactor::SrcAlpha => Self::SrcAlpha,
            BlendFactor::InvSrcAlpha => Self::OneMinusSrcAlpha,
            BlendFactor::DstAlpha => Self::DstAlpha,
            BlendFactor::InvDstAlpha => Self::OneMinusDstAlpha,
            BlendFactor::DstColor => Self::Dst,
            BlendFactor::InvDstColor => Self::OneMinusDst,
            BlendFactor::SrcAlphaSat => Self::SrcAlphaSaturated,
        }
    }

    pub fn to_wgpu(self) -> wgpu::BlendFactor {
        match self {
            Self::Zero => wgpu::BlendFactor::Zero,
            Self::One => wgpu::BlendFactor::One,
            Self::Src => wgpu::BlendFactor::Src,
            Self::OneMinusSrc => wgpu::BlendFactor::OneMinusSrc,
            Self::SrcAlpha => wgpu::BlendFactor::SrcAlpha,
            Self::OneMinusSrcAlpha => wgpu::BlendFactor::OneMinusSrcAlpha,
            Self::DstAlpha => wgpu::BlendFactor::DstAlpha,
            Self::OneMinusDstAlpha => wgpu::BlendFactor::OneMinusDstAlpha,
            Self::Dst => wgpu::BlendFactor::Dst,
            Self::OneMinusDst => wgpu::BlendFactor::OneMinusDst,
            Self::SrcAlphaSaturated => wgpu::BlendFactor::SrcAlphaSaturated,
        }
    }
}

/// Resolves D3D7 `(src_blend, dst_blend)` into WebGPU-valid `(src, dst)` blend factors.
pub fn normalize_blend_factors(
    src: BlendFactor,
    dst: BlendFactor,
) -> (NormBlendFactor, NormBlendFactor) {
    match src {
        BlendFactor::BothSrcAlpha => (NormBlendFactor::SrcAlpha, NormBlendFactor::OneMinusSrcAlpha),
        BlendFactor::BothInvSrcAlpha => {
            (NormBlendFactor::OneMinusSrcAlpha, NormBlendFactor::SrcAlpha)
        }
        _ => {
            let s = NormBlendFactor::from_single(src);
            // WebGPU/Metal forbid SrcAlphaSaturated as a destination blend factor.
            let d = match NormBlendFactor::from_single(dst) {
                NormBlendFactor::SrcAlphaSaturated => NormBlendFactor::One,
                other => other,
            };
            (s, d)
        }
    }
}

/// Normalized primitive topology after `TriangleFan` -> `TriangleList` lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GpuTopology {
    PointList,
    LineList,
    LineStrip,
    TriangleList,
    TriangleStrip,
}

impl GpuTopology {
    #[inline]
    pub const fn from_d3d(prim: PrimitiveType) -> Self {
        match prim {
            PrimitiveType::PointList => Self::PointList,
            PrimitiveType::LineList => Self::LineList,
            PrimitiveType::LineStrip => Self::LineStrip,
            PrimitiveType::TriangleList | PrimitiveType::TriangleFan => Self::TriangleList,
            PrimitiveType::TriangleStrip => Self::TriangleStrip,
        }
    }

    #[inline]
    pub const fn is_triangle(self) -> bool {
        matches!(self, Self::TriangleList | Self::TriangleStrip)
    }

    #[inline]
    pub const fn is_strip(self) -> bool {
        matches!(self, Self::LineStrip | Self::TriangleStrip)
    }

    pub const fn to_wgpu(self) -> wgpu::PrimitiveTopology {
        match self {
            Self::PointList => wgpu::PrimitiveTopology::PointList,
            Self::LineList => wgpu::PrimitiveTopology::LineList,
            Self::LineStrip => wgpu::PrimitiveTopology::LineStrip,
            Self::TriangleList => wgpu::PrimitiveTopology::TriangleList,
            Self::TriangleStrip => wgpu::PrimitiveTopology::TriangleStrip,
        }
    }
}

/// Normalized `RenderPipeline` cache key for the 3D linear-HDR scene shader (`scene_3d.wgsl`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScenePipelineKey {
    pub topology: GpuTopology,
    /// `true` only for indexed strip topologies (requires `strip_index_format = Some(Uint32)`).
    pub strip_indexed: bool,
    pub cull_mode: u8, // 0=None, 1=Back (D3DCULL_CW), 2=Front (D3DCULL_CCW)
    pub wireframe: bool,
    pub z_write_enable: bool,
    pub z_func: u8,
    /// Scoped strictly to `SurfaceFlags::IS_DECAL` with `z_enable && !z_write_enable`.
    pub decal_depth_bias: bool,
    /// Active strictly when `state.alpha_to_coverage && msaa_samples > 1` (forces `blend_enable = false`).
    pub alpha_to_coverage: bool,
    pub blend_enable: bool,
    pub src_blend: NormBlendFactor,
    pub dst_blend: NormBlendFactor,
    /// `true` only when the fragment shader may execute `discard` (alpha-test / early discard).
    /// Keeping this `false` for opaque draws re-enables TBDR hardware HSR and Early-Z.
    pub may_discard: bool,
    /// Compile-time fragment shading specialization: `0 = Unlit`, `1 = Classic`,
    /// `2 = ClusteredForward`, `3 = ForwardHemi`.
    pub shading_mode: u8,
    /// Compile-time shadow specialization (`true` when dynamic CSM / Spot shadows are enabled
    /// for this preset & view; per-material reception and active cascade counts remain uniform).
    pub shadows_on: bool,
    /// `true` only while an F11 render debug overlay is active (`RenderDebugView != Off`).
    pub debug_view_on: bool,
    /// `true` only when Phase 5 dynamic cubemap / wet-road / GGX reflections are enabled for this draw.
    pub reflections_on: bool,
    /// `true` only when mod sidecar PBR maps (`*_normal`/`*_roughness`/`*_metallic`/`*_emissive`) are active.
    pub has_pbr_maps: bool,
}

impl ScenePipelineKey {
    /// Builds a normalized, `wgpu`-valid pipeline cache key from a [`Draw3DState`].
    pub fn from_draw_state(
        state: &Draw3DState,
        is_indexed: bool,
        supports_wireframe: bool,
        msaa_samples: u32,
    ) -> Self {
        let topology = GpuTopology::from_d3d(state.primitive);
        let is_tri = topology.is_triangle();
        let strip_indexed = topology.is_strip() && is_indexed;

        let cull_mode = if is_tri {
            match state.cull_mode {
                CullMode::Cw => 1,
                CullMode::Ccw => 2,
                CullMode::None => 0,
            }
        } else {
            0
        };

        // FillMode::Point and Wireframe on adapters lacking POLYGON_MODE_LINE fall back to Fill.
        let wireframe =
            is_tri && supports_wireframe && matches!(state.fill_mode, FillMode::Wireframe);

        let decal_depth_bias = is_tri
            && !state.is_rhw
            && state.z_enable
            && !state.z_write_enable
            && state.semantic_material.is_decal();

        let alpha_to_coverage =
            is_tri && !state.is_rhw && state.alpha_to_coverage && msaa_samples > 1;
        let blend_enable = state.alpha_blend_enable && !alpha_to_coverage;

        let z_func = if state.z_enable {
            state.z_func as u8
        } else {
            CompareFunc::Always as u8
        };

        let (src_blend, dst_blend) = if blend_enable {
            normalize_blend_factors(state.src_blend, state.dst_blend)
        } else {
            (NormBlendFactor::One, NormBlendFactor::Zero)
        };

        Self {
            topology,
            strip_indexed,
            cull_mode,
            wireframe,
            // D3D7/GL parity: disabling ZENABLE also disables depth writes regardless of ZWRITEENABLE.
            z_write_enable: state.z_enable && state.z_write_enable,
            z_func,
            decal_depth_bias,
            alpha_to_coverage,
            blend_enable,
            src_blend,
            dst_blend,
            may_discard: false,
            shading_mode: 1,
            shadows_on: false,
            debug_view_on: false,
            reflections_on: false,
            has_pbr_maps: false,
        }
    }

    /// Attaches compile-time WGSL fragment specialization flags for pipeline dead-code elimination.
    ///
    /// For alpha-blended draws (`blend_enable == true`), hardware Early-Z/HSR does not apply and
    /// uniform `mat.flags2.z` already gates `early_alpha_mode` / `alpha_test`, so `may_discard` is
    /// normalized to `true` to halve blended PSO variants and avoid runtime compilation hitches.
    #[inline]
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub const fn with_shader_spec(
        mut self,
        may_discard: bool,
        shading_mode: u8,
        shadows_on: bool,
        debug_view_on: bool,
        reflections_on: bool,
        has_pbr_maps: bool,
    ) -> Self {
        self.may_discard = if self.blend_enable {
            true
        } else {
            may_discard && !self.alpha_to_coverage
        };
        self.shading_mode = shading_mode;
        self.shadows_on = shadows_on;
        self.debug_view_on = debug_view_on;
        self.reflections_on = reflections_on;
        self.has_pbr_maps = has_pbr_maps;
        self
    }
}

/// Normalized `RenderPipeline` cache key for the optional Desktop Depth + Normal/Roughness Prepass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrepassPipelineKey {
    pub topology: GpuTopology,
    pub strip_indexed: bool,
    pub cull_mode: u8,
    pub wireframe: bool,
    pub z_func: u8,
    pub alpha_to_coverage: bool,
    pub may_discard: bool,
    pub has_pbr_maps: bool,
}

impl PrepassPipelineKey {
    /// Derives a Prepass pipeline key from a [`ScenePipelineKey`].
    #[inline]
    #[must_use]
    pub const fn from_scene_key(key: ScenePipelineKey) -> Self {
        Self {
            topology: key.topology,
            strip_indexed: key.strip_indexed,
            cull_mode: key.cull_mode,
            wireframe: key.wireframe,
            z_func: key.z_func,
            alpha_to_coverage: key.alpha_to_coverage,
            may_discard: key.may_discard && !key.alpha_to_coverage,
            has_pbr_maps: key.has_pbr_maps,
        }
    }
}

/// Computes camera world-space forward unit vector (`+Z` view axis) from a column-major view matrix.
#[inline]
#[must_use]
pub fn camera_fwd_from_view(v: &[f32; 16]) -> [f32; 3] {
    let fx = v[2];
    let fy = v[6];
    let fz = v[10];
    let len = openkor_math::safe_sqrt(f64::from(fx * fx + fy * fy + fz * fz)) as f32;
    if len > 1e-6 {
        [fx / len, fy / len, fz / len]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Normalized `wgpu::Sampler` cache key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SamplerKey {
    pub mag_linear: bool,
    pub min_linear: bool,
    pub mip_linear: bool,
    pub addr_u: u8,
    pub addr_v: u8,
    pub anisotropy: u16,
}

impl SamplerKey {
    /// Builds a `wgpu`-valid sampler key enforcing WebGPU's anisotropy rule
    /// (`anisotropy > 1` only when `mag`, `min`, and `mip` are all `Linear`).
    pub const fn new(
        mag_linear: bool,
        min_linear: bool,
        mip_enabled: bool,
        has_mipmaps: bool,
        addr_u: crate::types::TexAddress,
        addr_v: crate::types::TexAddress,
        allow_anisotropy: bool,
    ) -> Self {
        let mip_linear = has_mipmaps && mip_enabled;
        let anisotropy = if allow_anisotropy && mag_linear && min_linear && mip_linear {
            16
        } else {
            1
        };
        Self {
            mag_linear,
            min_linear,
            mip_linear,
            addr_u: addr_u as u8,
            addr_v: addr_v as u8,
            anisotropy,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn letterbox_4_3_on_16_9_and_21_9() {
        let r16_9 = letterbox_rect(1920, 1080, 800, 600);
        assert_eq!(
            r16_9,
            ScissorRect {
                x: 240,
                y: 0,
                width: 1440,
                height: 1080
            }
        );

        let r21_9 = letterbox_rect(3440, 1440, 800, 600);
        assert_eq!(
            r21_9,
            ScissorRect {
                x: 760,
                y: 0,
                width: 1920,
                height: 1440
            }
        );
    }

    #[test]
    fn hud_transform_preserves_anchor_and_scales() {
        let xf = HudTransform {
            active: true,
            apply_to_viewport: false,
            src_anchor_x: 40.0,
            src_anchor_y: 0.0,
            dst_anchor_x: 40.0,
            dst_anchor_y: 0.0,
            scale_x: 0.5,
            scale_y: 1.0,
        };
        assert_eq!(apply_hud_transform(&xf, 40.0, 100.0), (40.0, 100.0));
        assert_eq!(apply_hud_transform(&xf, 240.0, 100.0), (140.0, 100.0));
    }

    fn verify_viewport_point_mapping(
        vp: PixelViewport,
        rt_w: u32,
        rt_h: u32,
        ndc_x: f32,
        ndc_y: f32,
    ) {
        let cl = clamp_pixel_viewport(vp, rt_w, rt_h).expect("visible viewport");
        // Expected unclamped screen pixel
        let exp_x = vp.x as f32 + (ndc_x * 0.5 + 0.5) * vp.width as f32;
        let exp_y = vp.y as f32 + (0.5 - ndc_y * 0.5) * vp.height as f32;
        // Remapped NDC -> clamped viewport pixel
        let [sx, sy, ox, oy] = cl.clip_remap;
        let nx2 = ndc_x * sx + ox;
        let ny2 = ndc_y * sy + oy;
        let got_x = cl.rect.x as f32 + (nx2 * 0.5 + 0.5) * cl.rect.width as f32;
        let got_y = cl.rect.y as f32 + (0.5 - ny2 * 0.5) * cl.rect.height as f32;
        assert!((got_x - exp_x).abs() < 1e-4, "got_x={got_x} exp_x={exp_x}");
        assert!((got_y - exp_y).abs() < 1e-4, "got_y={got_y} exp_y={exp_y}");
    }

    #[test]
    fn unclamped_viewport_remap_handles_all_four_overhangs_identity_and_offscreen() {
        // Identity (inside bounds)
        let id = clamp_pixel_viewport(PixelViewport::full(800, 600), 800, 600).unwrap();
        assert_eq!(id.clip_remap, [1.0, 1.0, 0.0, 0.0]);

        // Left overhang: [-10..+30] on 800x600
        let left = PixelViewport {
            x: -10,
            y: 250,
            width: 40,
            height: 100,
            min_depth: 0.0,
            max_depth: 1.0,
        };
        let cl = clamp_pixel_viewport(left, 800, 600).unwrap();
        assert_eq!(
            cl.rect,
            ScissorRect {
                x: 0,
                y: 250,
                width: 30,
                height: 100
            }
        );
        verify_viewport_point_mapping(left, 800, 600, -1.0, 1.0);
        verify_viewport_point_mapping(left, 800, 600, 0.0, 0.0);
        verify_viewport_point_mapping(left, 800, 600, 1.0, -1.0);

        // Top + right + bottom overhangs
        for vp in [
            PixelViewport {
                x: 100,
                y: -20,
                width: 80,
                height: 60,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            PixelViewport {
                x: 770,
                y: 100,
                width: 60,
                height: 80,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            PixelViewport {
                x: 100,
                y: 560,
                width: 80,
                height: 80,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            PixelViewport {
                x: -20,
                y: -15,
                width: 90,
                height: 70,
                min_depth: 0.2,
                max_depth: 0.8,
            },
        ] {
            verify_viewport_point_mapping(vp, 800, 600, -0.5, 0.25);
            verify_viewport_point_mapping(vp, 800, 600, 0.75, -0.5);
        }

        // Completely off-screen -> None
        assert!(
            clamp_pixel_viewport(
                PixelViewport {
                    x: -100,
                    y: 0,
                    width: 50,
                    height: 50,
                    min_depth: 0.0,
                    max_depth: 1.0
                },
                800,
                600
            )
            .is_none()
        );
        assert!(
            clamp_pixel_viewport(
                PixelViewport {
                    x: 800,
                    y: 0,
                    width: 50,
                    height: 50,
                    min_depth: 0.0,
                    max_depth: 1.0
                },
                800,
                600
            )
            .is_none()
        );
    }

    #[test]
    fn triangle_fan_triangulation_non_indexed_and_indexed() {
        let mut out = Vec::new();
        assert_eq!(triangulate_fan_non_indexed(2, 0, &mut out), 0);
        assert!(out.is_empty());

        assert_eq!(triangulate_fan_non_indexed(5, 10, &mut out), 9);
        assert_eq!(out, vec![10, 11, 12, 10, 12, 13, 10, 13, 14]);

        out.clear();
        assert_eq!(
            triangulate_fan_indexed(&[3, 1, 4, 2], 5, 100, &mut out),
            Some(6)
        );
        assert_eq!(out, vec![103, 101, 104, 103, 104, 102]);

        // Out-of-bounds index rejected without mutating `out`.
        let before_len = out.len();
        assert_eq!(triangulate_fan_indexed(&[0, 1, 9], 5, 0, &mut out), None);
        assert_eq!(out.len(), before_len);

        // u32 base_vertex + index overflow rejected atomically without partial writes to `out`.
        assert_eq!(
            triangulate_fan_indexed(&[0, 1, 2, 10], 12, u32::MAX - 5, &mut out),
            None
        );
        assert_eq!(out.len(), before_len);
    }

    #[test]
    fn pipeline_key_normalizes_blend_wireframe_decal_bias_and_non_triangles() {
        let mut st = Draw3DState {
            primitive: PrimitiveType::LineList,
            cull_mode: CullMode::Cw,
            fill_mode: FillMode::Wireframe,
            z_enable: true,
            z_write_enable: false,
            alpha_blend_enable: true,
            src_blend: BlendFactor::SrcAlpha,
            dst_blend: BlendFactor::SrcAlphaSat,
            ..Default::default()
        };

        let line_key = ScenePipelineKey::from_draw_state(&st, false, true, 1);
        assert_eq!(line_key.cull_mode, 0);
        assert!(!line_key.wireframe);
        assert!(!line_key.decal_depth_bias);
        assert_eq!(line_key.dst_blend, NormBlendFactor::One);

        // BothSrcAlpha / BothInvSrcAlpha: without IS_DECAL, transparent triangles do NOT get decal_depth_bias
        st.primitive = PrimitiveType::TriangleFan;
        st.src_blend = BlendFactor::BothInvSrcAlpha;
        st.dst_blend = BlendFactor::Zero;
        let tri_key = ScenePipelineKey::from_draw_state(&st, false, false, 1);
        assert_eq!(tri_key.topology, GpuTopology::TriangleList);
        assert!(!tri_key.wireframe); // adapter lacks wireframe -> fallback to Fill
        assert!(!tri_key.decal_depth_bias);
        assert_eq!(tri_key.src_blend, NormBlendFactor::OneMinusSrcAlpha);
        assert_eq!(tri_key.dst_blend, NormBlendFactor::SrcAlpha);

        // Setting IS_DECAL activates decal_depth_bias strictly on z_enable && !z_write_enable triangles
        st.semantic_material.flags |= crate::semantic_material::SurfaceFlags::IS_DECAL;
        let decal_key = ScenePipelineKey::from_draw_state(&st, false, false, 1);
        assert!(decal_key.decal_depth_bias);

        // alpha_to_coverage is strictly gated on msaa_samples > 1 and disables alpha blending when active
        st.alpha_to_coverage = true;
        let a2c_1x = ScenePipelineKey::from_draw_state(&st, false, false, 1);
        assert!(!a2c_1x.alpha_to_coverage);
        assert!(a2c_1x.blend_enable);
        let a2c_4x = ScenePipelineKey::from_draw_state(&st, false, false, 4);
        assert!(a2c_4x.alpha_to_coverage);
        assert!(!a2c_4x.blend_enable);
        st.alpha_to_coverage = false;

        // Disabling ZENABLE must also suppress depth writes even when ZWRITEENABLE is true
        st.z_enable = false;
        st.z_write_enable = true;
        st.z_func = CompareFunc::Less;
        let no_z_key = ScenePipelineKey::from_draw_state(&st, false, false, 1);
        assert!(!no_z_key.z_write_enable);
        assert_eq!(no_z_key.z_func, CompareFunc::Always as u8);
        assert!(!no_z_key.decal_depth_bias);

        // Point fill mode falls back cleanly to non-wireframe Fill
        st.fill_mode = FillMode::Point;
        let pt_key = ScenePipelineKey::from_draw_state(&st, false, true, 1);
        assert!(!pt_key.wireframe);

        // Depth range sanitization
        assert_eq!(sanitize_depth_range(f32::NAN, 2.0), (0.0, 1.0));
        assert_eq!(sanitize_depth_range(0.8, 0.2), (0.8, 0.8));
    }
}
