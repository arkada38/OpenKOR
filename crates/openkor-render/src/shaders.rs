//! Modular WGSL shader composition (`crates/openkor-render/shaders/*.wgsl`) and
//! `#![forbid(unsafe_code)]`-safe vertex/uniform/storage buffer packing.

use crate::math::camera_world_pos_from_view;
use crate::pixels::srgb_rgba_to_linear;
use crate::shadows::CsmShadowUniforms;
use crate::spot_shadows::SpotShadowUniforms;
use crate::types::{
    BlendFactor, ClusterLightStats, Draw3DState, LightDesc, LightType, OverlayVertex,
    RenderDebugView, Vertex2D, Vertex3D,
};

/// Word count (`u32`) of [`Vertex3D`] (`9 * 4 = 36` bytes).
pub const VERTEX_3D_WORDS: usize = 9;
pub const VERTEX_3D_STRIDE: u64 = (VERTEX_3D_WORDS * 4) as u64;

/// Word count (`u32`) of [`Vertex2D`] (`7 * 4 = 28` bytes).
pub const VERTEX_2D_WORDS: usize = 7;
pub const VERTEX_2D_STRIDE: u64 = (VERTEX_2D_WORDS * 4) as u64;

/// Word count (`u32`) of [`OverlayVertex`] (`5 * 4 = 20` bytes).
pub const OVERLAY_VERTEX_WORDS: usize = 5;
pub const OVERLAY_VERTEX_STRIDE: u64 = (OVERLAY_VERTEX_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `FrameUniforms` (`160 * 4 = 640` bytes, 16-byte aligned).
pub const FRAME_UNIFORMS_WORDS: usize = 160;
pub const FRAME_UNIFORMS_SIZE: u64 = (FRAME_UNIFORMS_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `ClusterCullUniforms` (`28 * 4 = 112` bytes, 16-byte aligned).
pub const CULL_UNIFORMS_WORDS: usize = 28;
pub const CULL_UNIFORMS_SIZE: u64 = (CULL_UNIFORMS_WORDS * 4) as u64;

/// Clustered Forward+ 3D frustum grid dimensions (`16 × 8 × 24 = 3,072` clusters per view).
pub const CLUSTER_DIM_X: u32 = 16;
pub const CLUSTER_DIM_Y: u32 = 8;
pub const CLUSTER_DIM_Z: u32 = 24;
pub const CLUSTER_COUNT: u32 = CLUSTER_DIM_X * CLUSTER_DIM_Y * CLUSTER_DIM_Z;
/// Fixed stride in `u32` words per cluster (`[count, idx0..idx62]` = `64` words = `256` bytes).
pub const CLUSTER_STRIDE_WORDS: u32 = 64;
/// Total `u32` words in `cluster_data` per clustered camera view (`3,072 * 64 = 196,608` = `768 KiB`).
pub const CLUSTER_VIEW_WORDS: u32 = CLUSTER_COUNT * CLUSTER_STRIDE_WORDS;
/// Maximum independent clustered camera views (main + mirrors) per single GPU flush.
pub const MAX_CLUSTERED_VIEWS_PER_FLUSH: usize = 8;
/// Exact `cluster_data` SSBO byte size (`8 × 768 KiB = 6,291,456` bytes = `6 MiB`).
pub const CLUSTER_DATA_BUFFER_BYTES: u64 =
    (MAX_CLUSTERED_VIEWS_PER_FLUSH as u64) * (CLUSTER_VIEW_WORDS as u64) * 4;

/// Word count (`u32`) of WGSL `GpuLight` (`24 * 4 = 96` bytes, 16-byte aligned).
pub const GPU_LIGHT_WORDS: usize = 24;
pub const GPU_LIGHT_SIZE: u64 = (GPU_LIGHT_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `ObjectInstance` (`24 * 4 = 96` bytes, 16-byte aligned).
pub const OBJECT_INSTANCE_WORDS: usize = 24;
pub const OBJECT_INSTANCE_SIZE: u64 = (OBJECT_INSTANCE_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `MaterialUniforms` (`44 * 4 = 176` bytes <= `256` B).
pub const MATERIAL_UNIFORMS_WORDS: usize = 44;
pub const MATERIAL_UNIFORMS_SIZE: u64 = (MATERIAL_UNIFORMS_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `Ui2DUniforms` (`8 * 4 = 32` bytes).
pub const UI_2D_UNIFORMS_WORDS: usize = 8;
pub const UI_2D_UNIFORMS_SIZE: u64 = (UI_2D_UNIFORMS_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `ClearUniforms` (`8 * 4 = 32` bytes).
pub const CLEAR_UNIFORMS_WORDS: usize = 8;
pub const CLEAR_UNIFORMS_SIZE: u64 = (CLEAR_UNIFORMS_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `BlitUniforms` (`8 * 4 = 32` bytes).
pub const BLIT_UNIFORMS_WORDS: usize = 8;
pub const BLIT_UNIFORMS_SIZE: u64 = (BLIT_UNIFORMS_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `OverlayUniforms` (`4 * 4 = 16` bytes).
pub const OVERLAY_UNIFORMS_WORDS: usize = 4;
pub const OVERLAY_UNIFORMS_SIZE: u64 = (OVERLAY_UNIFORMS_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `ShadowUniforms` (`84 * 4 = 336` bytes, 16-byte aligned).
pub const SHADOW_UNIFORMS_WORDS: usize = 84;
pub const SHADOW_UNIFORMS_SIZE: u64 = (SHADOW_UNIFORMS_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `SpotShadowUniforms` (`388 * 4 = 1552` bytes, 16-byte aligned).
pub const SPOT_SHADOW_UNIFORMS_WORDS: usize = 388;
pub const SPOT_SHADOW_UNIFORMS_SIZE: u64 = (SPOT_SHADOW_UNIFORMS_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `ShadowPassUniforms` (`20 * 4 = 80` bytes, 16-byte aligned).
pub const SHADOW_PASS_UNIFORMS_WORDS: usize = 20;
pub const SHADOW_PASS_UNIFORMS_SIZE: u64 = (SHADOW_PASS_UNIFORMS_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `SsrUniforms` (`104 * 4 = 416` bytes <= `512` B, 16-byte aligned).
pub const SSR_UNIFORMS_WORDS: usize = 104;
pub const SSR_UNIFORMS_SIZE: u64 = (SSR_UNIFORMS_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `GtaoUniforms` (`56 * 4 = 224` bytes <= `256` B, 16-byte aligned).
pub const GTAO_UNIFORMS_WORDS: usize = 56;
pub const GTAO_UNIFORMS_SIZE: u64 = (GTAO_UNIFORMS_WORDS * 4) as u64;

/// Word count (`u32`) of WGSL `ResolvePostUniforms` (`8 * 4 = 32` bytes, 16-byte aligned).
pub const RESOLVE_POST_UNIFORMS_WORDS: usize = 8;
pub const RESOLVE_POST_UNIFORMS_SIZE: u64 = (RESOLVE_POST_UNIFORMS_WORDS * 4) as u64;

/// `FrameUniforms::frame_flags.w` reflection flag bit 4 (`16u`): Pass 5 main-world SSR active.
pub const REFLECTION_FLAG_SSR_ACTIVE: u32 = 1 << 4;

/// `FrameUniforms::frame_flags.w` post-process flag bit 0 (shifted `<< 24`): Pass 5 exterior GTAO active.
pub const POST_FLAG_AO_ACTIVE: u32 = 1;
/// `FrameUniforms::frame_flags.w` post-process flag bit 1 (shifted `<< 24`): HDR Bloom active (applies `emissive_gain` to `EMISSIVE` surfaces).
pub const POST_FLAG_BLOOM_ACTIVE: u32 = 2;
/// `FrameUniforms::frame_flags.w` post-process flag bit 2 (shifted `<< 24`): Per-pixel atmospheric height/horizon fog & optical windshield bead modulation active.
pub const POST_FLAG_ATMOS_FOG: u32 = 4;

/// Default HDR Bloom additive intensity applied before `resolve_linear_shoulder`.
pub const DEFAULT_BLOOM_INTENSITY: f32 = 0.14;

const COMMON_COLOR_WGSL: &str = include_str!("../shaders/common_color.wgsl");
const COMMON_COTANGENT_WGSL: &str = include_str!("../shaders/common_cotangent.wgsl");
const COMMON_LIGHTS_WGSL: &str = include_str!("../shaders/common_lights.wgsl");
const COMMON_FRAME_WGSL: &str = include_str!("../shaders/common_frame.wgsl");
const COMMON_DEBUG_TILES_WGSL: &str = include_str!("../shaders/common_debug_tiles.wgsl");
const COMMON_WET_WGSL: &str = include_str!("../shaders/common_wet.wgsl");
const LIGHT_CULL_SRC_WGSL: &str = include_str!("../shaders/light_cull.wgsl");
const SCENE_3D_SRC_WGSL: &str = include_str!("../shaders/scene_3d.wgsl");
const PREPASS_SRC_WGSL: &str = include_str!("../shaders/prepass.wgsl");
const DEPTH_RESOLVE_SRC_WGSL: &str = include_str!("../shaders/depth_resolve.wgsl");
const DEPTH_HIZ_SRC_WGSL: &str = include_str!("../shaders/depth_hiz.wgsl");
const DEPTH_HIZ_MIP_SRC_WGSL: &str = include_str!("../shaders/depth_hiz_mip.wgsl");
const SSR_SRC_WGSL: &str = include_str!("../shaders/ssr.wgsl");
const SSR_COMPOSITE_SRC_WGSL: &str = include_str!("../shaders/ssr_composite.wgsl");
const GTAO_SRC_WGSL: &str = include_str!("../shaders/gtao.wgsl");
const GTAO_BLUR_SRC_WGSL: &str = include_str!("../shaders/gtao_blur.wgsl");
const BLOOM_DOWNSAMPLE_SRC_WGSL: &str = include_str!("../shaders/bloom_downsample.wgsl");
const BLOOM_UPSAMPLE_SRC_WGSL: &str = include_str!("../shaders/bloom_upsample.wgsl");
const RESOLVE_POST_SRC_WGSL: &str = include_str!("../shaders/resolve_post.wgsl");
const FXAA_SRC_WGSL: &str = include_str!("../shaders/fxaa.wgsl");
const SHADOW_DEPTH_SRC_WGSL: &str = include_str!("../shaders/shadow_depth.wgsl");
const SPOT_ATLAS_PREVIEW_SRC_WGSL: &str = include_str!("../shaders/spot_atlas_preview.wgsl");
const UI_2D_SRC_WGSL: &str = include_str!("../shaders/ui_2d.wgsl");
const CLEAR_SRC_WGSL: &str = include_str!("../shaders/clear.wgsl");
const RESOLVE_BLIT_SRC_WGSL: &str = include_str!("../shaders/resolve_blit.wgsl");
const OVERLAY_SRC_WGSL: &str = include_str!("../shaders/overlay.wgsl");

/// Pure-Rust WGSL module composer joining ordered `.wgsl` fragments cleanly.
#[must_use]
pub fn compose_wgsl(parts: &[&str]) -> String {
    let total: usize = parts.iter().map(|p| p.len() + 1).sum();
    let mut out = String::with_capacity(total);
    for (i, part) in parts.iter().enumerate() {
        if i > 0 {
            out.push('\n');
        }
        out.push_str(part);
    }
    out
}

/// Composed 3D linear-HDR scene shader (`common_color` + `common_cotangent` + `common_lights` + `common_frame` + `common_wet` + `scene_3d`).
#[must_use]
pub fn scene_3d_wgsl() -> String {
    compose_wgsl(&[
        COMMON_COLOR_WGSL,
        COMMON_COTANGENT_WGSL,
        COMMON_LIGHTS_WGSL,
        COMMON_FRAME_WGSL,
        COMMON_DEBUG_TILES_WGSL,
        COMMON_WET_WGSL,
        SCENE_3D_SRC_WGSL,
    ])
}

/// Composed optional Desktop Depth + Compact Normal/Roughness Prepass shader (`0` FRAGMENT SSBOs).
#[must_use]
pub fn prepass_wgsl() -> String {
    compose_wgsl(&[
        COMMON_COTANGENT_WGSL,
        COMMON_LIGHTS_WGSL,
        COMMON_FRAME_WGSL,
        COMMON_WET_WGSL,
        PREPASS_SRC_WGSL,
    ])
}

/// Single-pass MSAA `Depth32Float` -> `1× Depth32Float` Reversed-Z max resolve shader.
#[must_use]
pub const fn depth_resolve_wgsl() -> &'static str {
    DEPTH_RESOLVE_SRC_WGSL
}

/// Conservative Reversed-Z Max-Z Hi-Z mip-0 downsampler (`Depth32Float` -> `R32Float`).
#[must_use]
pub const fn depth_hiz_wgsl() -> &'static str {
    DEPTH_HIZ_SRC_WGSL
}

/// Conservative Reversed-Z Max-Z Hi-Z mip-to-mip downsampler (`R32Float` -> `R32Float`).
#[must_use]
pub const fn depth_hiz_mip_wgsl() -> &'static str {
    DEPTH_HIZ_MIP_SRC_WGSL
}

/// Composed Desktop Screen-Space Reflections raymarch shader (`common_debug_tiles` + `common_wet` + `ssr`).
#[must_use]
pub fn ssr_wgsl() -> String {
    compose_wgsl(&[COMMON_DEBUG_TILES_WGSL, COMMON_WET_WGSL, SSR_SRC_WGSL])
}

/// Composed Pass 6b SSR bilateral composite & `Normals`/`SSRConfidence` debug shader (`common_debug_tiles` + `common_wet` + `ssr_composite`).
#[must_use]
pub fn ssr_composite_wgsl() -> String {
    compose_wgsl(&[
        COMMON_DEBUG_TILES_WGSL,
        COMMON_WET_WGSL,
        SSR_COMPOSITE_SRC_WGSL,
    ])
}

/// Composed Desktop half-res GTAO shader (`common_wet` + `gtao`).
#[must_use]
pub fn gtao_wgsl() -> String {
    compose_wgsl(&[COMMON_WET_WGSL, GTAO_SRC_WGSL])
}

/// Depth-aware separable bilateral GTAO blur shader (`gtao_blur.wgsl`: `fs_blur_h` / `fs_blur_v`).
#[must_use]
pub const fn gtao_blur_wgsl() -> &'static str {
    GTAO_BLUR_SRC_WGSL
}

/// Energy-conserving 13-tap HDR Bloom downsample shader (`bloom_downsample.wgsl`).
#[must_use]
pub const fn bloom_downsample_wgsl() -> &'static str {
    BLOOM_DOWNSAMPLE_SRC_WGSL
}

/// Energy-conserving 9-tap tent HDR Bloom upsample shader (`bloom_upsample.wgsl`).
#[must_use]
pub const fn bloom_upsample_wgsl() -> &'static str {
    BLOOM_UPSAMPLE_SRC_WGSL
}

/// Composed Pass 9 HDR+Bloom tonemap resolve shader (`common_color` + `common_debug_tiles` + `resolve_post`).
#[must_use]
pub fn resolve_post_wgsl() -> String {
    compose_wgsl(&[
        COMMON_COLOR_WGSL,
        COMMON_DEBUG_TILES_WGSL,
        RESOLVE_POST_SRC_WGSL,
    ])
}

/// 3D-only FXAA 3.11 fallback shader (`fxaa.wgsl`).
#[must_use]
pub const fn fxaa_wgsl() -> &'static str {
    FXAA_SRC_WGSL
}

/// Composed GPU frustum-cluster light culling compute shader (`common_lights` + `light_cull`).
#[must_use]
pub fn light_cull_wgsl() -> String {
    compose_wgsl(&[COMMON_LIGHTS_WGSL, LIGHT_CULL_SRC_WGSL])
}

/// Composed dedicated 2D UI / HUD / sprite quad shader (`common_color` + `ui_2d`).
#[must_use]
pub fn ui_2d_wgsl() -> String {
    compose_wgsl(&[COMMON_COLOR_WGSL, UI_2D_SRC_WGSL])
}

/// Fullscreen scissored clear shader (`clear.wgsl`).
#[must_use]
pub const fn clear_wgsl() -> &'static str {
    CLEAR_SRC_WGSL
}

/// Composed HDR-to-LDR resolve / blit / windscreen refraction shader (`common_color` + `resolve_blit`).
#[must_use]
pub fn resolve_blit_wgsl() -> String {
    compose_wgsl(&[COMMON_COLOR_WGSL, RESOLVE_BLIT_SRC_WGSL])
}

/// `dev_menu` R8 glyph-atlas overlay shader (`overlay.wgsl`).
#[must_use]
pub const fn overlay_wgsl() -> &'static str {
    OVERLAY_SRC_WGSL
}

/// Depth-only Cascaded & Spotlight Shadow Map pass shader (`shadow_depth.wgsl`).
#[must_use]
pub const fn shadow_depth_wgsl() -> &'static str {
    SHADOW_DEPTH_SRC_WGSL
}

/// Spotlight shadow atlas corner depth preview shader (`spot_atlas_preview.wgsl`).
#[must_use]
pub const fn spot_atlas_preview_wgsl() -> &'static str {
    SPOT_ATLAS_PREVIEW_SRC_WGSL
}

/// Packs [`CsmShadowUniforms`] into `84` `u32` words (`336` bytes) matching `common_frame.wgsl`.
#[must_use]
pub fn pack_shadow_uniforms(u: &CsmShadowUniforms) -> [u32; SHADOW_UNIFORMS_WORDS] {
    let mut out = [0u32; SHADOW_UNIFORMS_WORDS];
    let mut w = 0usize;
    for mat in &u.light_view_proj {
        for &f in mat {
            out[w] = f.to_bits();
            w += 1;
        }
    }
    for &f in &u.cascade_texel_size {
        out[w] = f.to_bits();
        w += 1;
    }
    for &f in &u.shadow_cam_pos {
        out[w] = f.to_bits();
        w += 1;
    }
    for &f in &u.shadow_params {
        out[w] = f.to_bits();
        w += 1;
    }
    for &v in &u.shadow_meta {
        out[w] = v;
        w += 1;
    }
    for &f in &u.sun_dir {
        out[w] = f.to_bits();
        w += 1;
    }
    debug_assert_eq!(w, SHADOW_UNIFORMS_WORDS);
    out
}

/// Packs [`SpotShadowUniforms`] into `388` `u32` words (`1552` bytes) matching `common_frame.wgsl`.
#[must_use]
pub fn pack_spot_shadow_uniforms(u: &SpotShadowUniforms) -> [u32; SPOT_SHADOW_UNIFORMS_WORDS] {
    let mut out = [0u32; SPOT_SHADOW_UNIFORMS_WORDS];
    let mut w = 0usize;
    for slot in &u.slots {
        for &f in &slot.light_view_proj {
            out[w] = f.to_bits();
            w += 1;
        }
        for &f in &slot.uv_rect {
            out[w] = f.to_bits();
            w += 1;
        }
        for &f in &slot.bias_params {
            out[w] = f.to_bits();
            w += 1;
        }
    }
    for &v in &u.meta {
        out[w] = v;
        w += 1;
    }
    debug_assert_eq!(w, SPOT_SHADOW_UNIFORMS_WORDS);
    out
}

/// Packs `ShadowPassUniforms` into `20` `u32` words (`80` bytes) matching `shadow_depth.wgsl`.
#[must_use]
pub fn pack_shadow_pass_uniforms(
    light_view_proj: &[f32; 16],
    alpha_ref: f32,
    clamp_near_in_vs: bool,
) -> [u32; SHADOW_PASS_UNIFORMS_WORDS] {
    let mut out = [0u32; SHADOW_PASS_UNIFORMS_WORDS];
    for (i, &f) in light_view_proj.iter().enumerate() {
        out[i] = f.to_bits();
    }
    out[16] = alpha_ref.to_bits();
    out[17] = (if clamp_near_in_vs { 1.0_f32 } else { 0.0_f32 }).to_bits();
    out[18] = 0;
    out[19] = 0;
    out
}

/// Quantizes a 3D normal vector into `Snorm8x4` (`[-127, 127]` so `0.0` is exact) packed as LE `u32`.
#[inline]
#[must_use]
pub fn pack_snorm8x4(n: [f32; 3]) -> u32 {
    let q = |v: f32| -> u8 {
        let clamped = if v.is_finite() {
            v.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        (clamped * 127.0).round() as i8 as u8
    };
    u32::from_le_bytes([q(n[0]), q(n[1]), q(n[2]), 0])
}

/// Packs `[r, g, b, a]` `u8` color into LE `Unorm8x4` `u32`.
#[inline]
#[must_use]
pub const fn pack_unorm8x4(rgba: [u8; 4]) -> u32 {
    u32::from_le_bytes(rgba)
}

/// Quantizes two normalized `[0.0, 1.0]` floats into LE `Unorm16x2` `u32`.
#[inline]
#[must_use]
pub fn pack_unorm16x2(a: f32, b: f32) -> u32 {
    let q = |v: f32| -> u16 {
        let clamped = if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        };
        (clamped * 65535.0 + 0.5) as u16
    };
    u32::from(q(a)) | (u32::from(q(b)) << 16)
}

/// Appends packed 36-byte (`9 × u32`) [`Vertex3D`] words into `out`.
pub fn push_vertex_3d(verts: &[Vertex3D], out: &mut Vec<u32>) {
    out.reserve(verts.len() * VERTEX_3D_WORDS);
    for v in verts {
        out.push(v.pos[0].to_bits());
        out.push(v.pos[1].to_bits());
        out.push(v.pos[2].to_bits());
        out.push(pack_snorm8x4(v.normal));
        out.push(pack_unorm8x4(v.color));
        out.push(v.uv0[0].to_bits());
        out.push(v.uv0[1].to_bits());
        out.push(v.uv1[0].to_bits());
        out.push(v.uv1[1].to_bits());
    }
}

/// Appends packed 28-byte (`7 × u32`) [`Vertex2D`] words into `out`.
pub fn push_vertex_2d(verts: &[Vertex2D], out: &mut Vec<u32>) {
    out.reserve(verts.len() * VERTEX_2D_WORDS);
    for v in verts {
        out.push(v.pos[0].to_bits());
        out.push(v.pos[1].to_bits());
        out.push(v.uv[0].to_bits());
        out.push(v.uv[1].to_bits());
        out.push(pack_unorm8x4(v.color));
        out.push(pack_unorm16x2(v.uv_clamp[0], v.uv_clamp[1]));
        out.push(pack_unorm16x2(v.uv_clamp[2], v.uv_clamp[3]));
    }
}

/// Appends packed 20-byte (`5 × u32`) [`OverlayVertex`] words into `out`.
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

/// Multiplies two column-major 4×4 matrices (`a * b`) in `f64` for precision.
#[must_use]
pub fn mul_mat4_col_major(a: &[f32; 16], b: &[f32; 16]) -> [f32; 16] {
    let mut out = [0.0f32; 16];
    for col in 0..4 {
        for row in 0..4 {
            let mut sum = 0.0f64;
            for k in 0..4 {
                sum += f64::from(a[k * 4 + row]) * f64::from(b[col * 4 + k]);
            }
            out[col * 4 + row] = sum as f32;
        }
    }
    out
}

/// Inverts a column-major 4×4 matrix in `f64` via exact cofactors for millimeter precision
/// across `±5000 m` world coordinates, returning `None` for singular or non-finite inputs.
#[must_use]
pub fn invert_mat4_f64(m: &[f32; 16]) -> Option<[f32; 16]> {
    let mut a = [0.0_f64; 16];
    for (dst, &src) in a.iter_mut().zip(m.iter()) {
        if !src.is_finite() {
            return None;
        }
        *dst = f64::from(src);
    }
    let s0 = a[0] * a[5] - a[4] * a[1];
    let s1 = a[0] * a[6] - a[4] * a[2];
    let s2 = a[0] * a[7] - a[4] * a[3];
    let s3 = a[1] * a[6] - a[5] * a[2];
    let s4 = a[1] * a[7] - a[5] * a[3];
    let s5 = a[2] * a[7] - a[6] * a[3];

    let c5 = a[10] * a[15] - a[14] * a[11];
    let c4 = a[9] * a[15] - a[13] * a[11];
    let c3 = a[9] * a[14] - a[13] * a[10];
    let c2 = a[8] * a[15] - a[12] * a[11];
    let c1 = a[8] * a[14] - a[12] * a[10];
    let c0 = a[8] * a[13] - a[12] * a[9];

    let det = s0 * c5 - s1 * c4 + s2 * c3 + s3 * c2 - s4 * c1 + s5 * c0;
    if !det.is_finite() || det.abs() < 1e-18 {
        return None;
    }
    let inv_det = 1.0 / det;
    let inv = [
        (a[5] * c5 - a[6] * c4 + a[7] * c3) * inv_det,
        (-a[1] * c5 + a[2] * c4 - a[3] * c3) * inv_det,
        (a[13] * s5 - a[14] * s4 + a[15] * s3) * inv_det,
        (-a[9] * s5 + a[10] * s4 - a[11] * s3) * inv_det,
        (-a[4] * c5 + a[6] * c2 - a[7] * c1) * inv_det,
        (a[0] * c5 - a[2] * c2 + a[3] * c1) * inv_det,
        (-a[12] * s5 + a[14] * s2 - a[15] * s1) * inv_det,
        (a[8] * s5 - a[10] * s2 + a[11] * s1) * inv_det,
        (a[4] * c4 - a[5] * c2 + a[7] * c0) * inv_det,
        (-a[0] * c4 + a[1] * c2 - a[3] * c0) * inv_det,
        (a[12] * s4 - a[13] * s2 + a[15] * s0) * inv_det,
        (-a[8] * s4 + a[9] * s2 - a[11] * s0) * inv_det,
        (-a[4] * c3 + a[5] * c1 - a[6] * c0) * inv_det,
        (a[0] * c3 - a[1] * c1 + a[2] * c0) * inv_det,
        (-a[12] * s3 + a[13] * s1 - a[14] * s0) * inv_det,
        (a[8] * s3 - a[9] * s1 + a[10] * s0) * inv_det,
    ];
    let mut out = [0.0_f32; 16];
    for (dst, &src) in out.iter_mut().zip(inv.iter()) {
        if !src.is_finite() {
            return None;
        }
        *dst = src as f32;
    }
    Some(out)
}

/// Parameters packed into `SsrUniforms` (`400` bytes) for `ssr.wgsl` and `ssr_composite.wgsl`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SsrUniformParams {
    pub view: [f32; 16],
    /// Already Reversed-Z projection matrix (`reverse_z_proj_matrix(&d3d_proj)`).
    pub proj_rev: [f32; 16],
    pub prev_view_proj: [f32; 16],
    pub cam_world_pos: [f32; 3],
    pub env_mip_max: f32,
    pub time_secs: f32,
    pub wetness: f32,
    pub rain_intensity: f32,
    pub history_valid: bool,
    pub full_width: u32,
    pub full_height: u32,
    pub ssr_width: u32,
    pub ssr_height: u32,
    pub scale_divisor: u32,
    pub max_steps: u32,
    pub debug_view: RenderDebugView,
    pub frame_index: u32,
    /// Latched main-pass distance fog `[fog_start, fog_end, fog_density, fog_mode]`
    /// (`fog_mode`: `0 = off`, `1 = exp`, `2 = exp2`, `3 = linear`).
    pub fog_params: [f32; 4],
    /// When `true`, mirrors per-pixel atmospheric height/horizon fog in `ssr.wgsl` (packed into
    /// bit 16 of `ssr_flags.y` while low 16 bits carry `max_steps`).
    pub atmospheric_fog: bool,
    /// Multi-view debug tile descriptor `[tile_count, packed_views, flags (bit 0 = ssr_only), 0]`.
    pub debug_tiles: [u32; 4],
}

/// Packs [`SsrUniformParams`] into `104` `u32` words (`416` bytes), inverting `proj_rev` and
/// `proj_rev * view` in `f64` for exact world-position reconstruction at `±5000 m`.
#[must_use]
pub fn pack_ssr_uniforms(p: &SsrUniformParams) -> [u32; SSR_UNIFORMS_WORDS] {
    let id = crate::types::StageState::identity_matrix();
    let view_proj = mul_mat4_col_major(&p.proj_rev, &p.view);
    let inv_proj = invert_mat4_f64(&p.proj_rev).unwrap_or(id);
    let inv_view_proj = invert_mat4_f64(&view_proj).unwrap_or(id);

    let mut words = [0u32; SSR_UNIFORMS_WORDS];
    let mut cur = 0usize;
    let push_mat4 = |w: &mut [u32; SSR_UNIFORMS_WORDS], c: &mut usize, m: &[f32; 16]| {
        for &f in m {
            w[*c] = f.to_bits();
            *c += 1;
        }
    };
    let push_f4 = |w: &mut [u32; SSR_UNIFORMS_WORDS], c: &mut usize, vals: [f32; 4]| {
        for f in vals {
            w[*c] = f.to_bits();
            *c += 1;
        }
    };
    let push_u4 = |w: &mut [u32; SSR_UNIFORMS_WORDS], c: &mut usize, vals: [u32; 4]| {
        for u in vals {
            w[*c] = u;
            *c += 1;
        }
    };

    push_mat4(&mut words, &mut cur, &p.view);
    push_mat4(&mut words, &mut cur, &p.proj_rev);
    push_mat4(&mut words, &mut cur, &inv_proj);
    push_mat4(&mut words, &mut cur, &inv_view_proj);
    push_mat4(&mut words, &mut cur, &p.prev_view_proj);
    push_f4(
        &mut words,
        &mut cur,
        [
            p.cam_world_pos[0],
            p.cam_world_pos[1],
            p.cam_world_pos[2],
            p.env_mip_max,
        ],
    );
    push_f4(
        &mut words,
        &mut cur,
        [
            p.time_secs,
            p.wetness,
            p.rain_intensity,
            if p.history_valid { 1.0 } else { 0.0 },
        ],
    );
    push_f4(
        &mut words,
        &mut cur,
        [
            p.full_width.max(1) as f32,
            p.full_height.max(1) as f32,
            p.ssr_width.max(1) as f32,
            p.ssr_height.max(1) as f32,
        ],
    );
    push_u4(
        &mut words,
        &mut cur,
        [
            p.scale_divisor.max(1),
            (p.max_steps & 0xFFFF) | (u32::from(p.atmospheric_fog) << 16),
            p.debug_view as u32,
            p.frame_index,
        ],
    );
    push_f4(&mut words, &mut cur, p.fog_params);
    push_u4(&mut words, &mut cur, p.debug_tiles);
    debug_assert_eq!(cur, SSR_UNIFORMS_WORDS);
    words
}

/// Computes sanitized logarithmic cluster depth-slice parameters `(z_near, z_far, z_scale, z_bias, log_ratio)`
/// shared identically between [`pack_cluster_cull_uniforms`] and [`PackedFrameUniforms`].
#[must_use]
pub fn compute_cluster_z_params(near_z: f32, far_z: f32) -> (f32, f32, f32, f32, f32) {
    let z_near = if near_z.is_finite() {
        near_z.max(0.05)
    } else {
        0.05
    };
    let z_far = if far_z.is_finite() {
        far_z.max(z_near + 1.0)
    } else {
        (z_near + 2200.0).max(2200.0)
    };
    let log_ratio = (z_far / z_near).ln().max(1e-4);
    let z_scale = (CLUSTER_DIM_Z as f32) / log_ratio;
    let z_bias = -z_near.ln() * z_scale;
    (z_near, z_far, z_scale, z_bias, log_ratio)
}

/// Per-view lighting mode, hemisphere ambient, and cluster metadata packed into [`PackedFrameUniforms`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameLightingPack {
    /// `0 = Classic`, `1 = ClusteredForward`, `2 = ForwardHemi`.
    pub lighting_mode: u32,
    pub debug_view: RenderDebugView,
    /// Optional sRGB zenith/sky ambient override (when `None`, uses `Draw3DState::global_ambient`).
    pub sky_ambient: Option<[f32; 4]>,
    /// sRGB nadir/ground hemisphere ambient color.
    pub ground_ambient: [f32; 4],
    /// Unit up direction in active shading space (`[0, 0, 1]` for world Z-up).
    pub hemi_up: [f32; 3],
    /// Clamped viewport rectangle `[x, y, width, height]` in HDR pixels for cluster XY mapping.
    pub cluster_view_rect: [f32; 4],
    pub near_z: f32,
    pub far_z: f32,
    /// `[cluster_base_word_or_forward_local_count, dir_light_offset, dir_light_count, local_light_offset]`.
    pub cluster_meta: [u32; 4],
    /// Wrapped frame time in seconds (`[0, 3600)`) for animated puddle ripples (`frame_meta.x`).
    pub time_secs: f32,
    /// Continuous presentation surface wetness in `[0.0, 1.0]` (`frame_meta.y`).
    pub wetness: f32,
    /// Active rain intensity in `[0.0, 1.0]` driving raindrop ripples (`frame_meta.w`).
    pub rain_intensity: f32,
    /// Maximum cubemap mip index (`(mip_count - 1) as f32`, `0.0` when `Off`) (`fog_params.w`).
    pub env_mip_max: f32,
    /// Reflection feature bitmask packed into `frame_flags.w` bits `16..24`.
    pub reflection_flags: u32,
    /// Post-processing feature bitmask packed into `frame_flags.w` bits `24..32` (`POST_FLAG_*`).
    pub post_flags: u32,
    /// Reciprocal HDR render-target dimensions `[1.0 / hdr_w, 1.0 / hdr_h]` packed into `hud_xform_{x,y}.w`.
    pub inv_hdr_size: [f32; 2],
    /// Multi-view debug tile descriptor `[tile_count, packed_views, flags (bit 0 = ssr_only), 0]`.
    pub debug_tiles: [u32; 4],
}

impl FrameLightingPack {
    /// Classic per-draw lighting (`lighting_mode = 0`) with valid default depth range for `LinearDepth`.
    #[must_use]
    pub const fn classic(debug_view: RenderDebugView) -> Self {
        Self {
            lighting_mode: 0,
            debug_view,
            sky_ambient: None,
            ground_ambient: [0.0, 0.0, 0.0, 1.0],
            hemi_up: [0.0, 0.0, 1.0],
            cluster_view_rect: [0.0, 0.0, 1.0, 1.0],
            near_z: 0.25,
            far_z: 2200.0,
            cluster_meta: [0, 0, 0, 0],
            time_secs: 0.0,
            wetness: 0.0,
            rain_intensity: 0.0,
            env_mip_max: 0.0,
            reflection_flags: 0,
            post_flags: 0,
            inv_hdr_size: [1.0, 1.0],
            debug_tiles: [0, 0, 0, 0],
        }
    }
}

/// Packed `@group(0) @binding(0)` `FrameUniforms` (`640` bytes, deduplicated across draws).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedFrameUniforms {
    pub words: [u32; FRAME_UNIFORMS_WORDS],
}

impl PackedFrameUniforms {
    /// Packs view/projection/fog/ambient/HUD-xform/cluster fields from [`Draw3DState`], converting
    /// `fog_color`, `global_ambient`, and `ground_ambient` from sRGB to linear light.
    #[must_use]
    pub fn from_draw_3d(
        state: &Draw3DState,
        clip_remap: [f32; 4],
        prev_view_proj: &[f32; 16],
        frame_index: u32,
        lighting: &FrameLightingPack,
    ) -> (Self, [f32; 16]) {
        let mut words = [0u32; FRAME_UNIFORMS_WORDS];
        let mut cur = 0usize;
        let push_mat4 = |w: &mut [u32; FRAME_UNIFORMS_WORDS], c: &mut usize, m: &[f32; 16]| {
            for &f in m {
                w[*c] = f.to_bits();
                *c += 1;
            }
        };
        let push_f4 = |w: &mut [u32; FRAME_UNIFORMS_WORDS], c: &mut usize, vals: [f32; 4]| {
            for f in vals {
                w[*c] = f.to_bits();
                *c += 1;
            }
        };
        let push_u4 = |w: &mut [u32; FRAME_UNIFORMS_WORDS], c: &mut usize, vals: [u32; 4]| {
            for u in vals {
                w[*c] = u;
                *c += 1;
            }
        };

        let proj_rev = reverse_z_proj_matrix(&state.proj_matrix);
        let view_proj = mul_mat4_col_major(&proj_rev, &state.view_matrix);

        // 0..96: view, proj (Reversed-Z), view_proj, prev_view_proj, tex_mat0, tex_mat1
        push_mat4(&mut words, &mut cur, &state.view_matrix);
        push_mat4(&mut words, &mut cur, &proj_rev);
        push_mat4(&mut words, &mut cur, &view_proj);
        push_mat4(&mut words, &mut cur, prev_view_proj);
        push_mat4(&mut words, &mut cur, &state.stages[0].tex_matrix);
        push_mat4(&mut words, &mut cur, &state.stages[1].tex_matrix);

        // 96..100: cam_world_pos
        let cam = camera_world_pos_from_view(&state.view_matrix);
        push_f4(&mut words, &mut cur, [cam[0], cam[1], cam[2], 0.0]);

        // 100..104: viewport (logical)
        push_f4(
            &mut words,
            &mut cur,
            [
                state.logical_viewport.x,
                state.logical_viewport.y,
                state.logical_viewport.width,
                state.logical_viewport.height,
            ],
        );

        // 104..108: vp_remap
        push_f4(&mut words, &mut cur, clip_remap);

        // 108..112: fog_color (linear RGB)
        push_f4(&mut words, &mut cur, srgb_rgba_to_linear(state.fog_color));

        // 112..116: fog_params (start, end, density, env_mip_max)
        push_f4(
            &mut words,
            &mut cur,
            [
                state.fog_start,
                state.fog_end,
                state.fog_density,
                lighting.env_mip_max,
            ],
        );

        // 116..120: ambient_color (linear sky/global ambient RGB)
        let sky_amb = lighting.sky_ambient.unwrap_or(state.global_ambient);
        push_f4(&mut words, &mut cur, srgb_rgba_to_linear(sky_amb));

        // 120..124: frame_meta (time_secs, wetness, exposure, rain_intensity)
        push_f4(
            &mut words,
            &mut cur,
            [
                lighting.time_secs,
                lighting.wetness,
                1.0,
                lighting.rain_intensity,
            ],
        );

        // 124..132: hud_xform_x (.w = inv_hdr_w), hud_xform_y (.w = inv_hdr_h)
        let [inv_hdr_w, inv_hdr_h] = lighting.inv_hdr_size;
        if state.is_rhw && state.hud_xform.active && !state.hud_xform.apply_to_viewport {
            push_f4(
                &mut words,
                &mut cur,
                [
                    state.hud_xform.src_anchor_x,
                    state.hud_xform.scale_x,
                    state.hud_xform.dst_anchor_x,
                    inv_hdr_w,
                ],
            );
            push_f4(
                &mut words,
                &mut cur,
                [
                    state.hud_xform.src_anchor_y,
                    state.hud_xform.scale_y,
                    state.hud_xform.dst_anchor_y,
                    inv_hdr_h,
                ],
            );
        } else {
            push_f4(&mut words, &mut cur, [0.0, 1.0, 0.0, inv_hdr_w]);
            push_f4(&mut words, &mut cur, [0.0, 1.0, 0.0, inv_hdr_h]);
        }

        // 132..136: frame_flags (frame_index, fog_enable, fog_mode, mode | (debug << 8) | (refl << 16) | (post << 24))
        let mode_debug = (lighting.lighting_mode & 0xFF)
            | ((lighting.debug_view as u32) << 8)
            | ((lighting.reflection_flags & 0xFF) << 16)
            | ((lighting.post_flags & 0xFF) << 24);
        push_u4(
            &mut words,
            &mut cur,
            [
                frame_index,
                u32::from(state.fog_enable),
                state.fog_mode,
                mode_debug,
            ],
        );

        // 136..140: ground_ambient (linear ground/nadir ambient RGB)
        push_f4(
            &mut words,
            &mut cur,
            srgb_rgba_to_linear(lighting.ground_ambient),
        );

        // 140..144: hemi_up (normalized world-up direction in active shading space)
        let hu = lighting.hemi_up;
        let hu_len =
            openkor_math::safe_sqrt(f64::from(hu[0] * hu[0] + hu[1] * hu[1] + hu[2] * hu[2]))
                as f32;
        let hemi_up_n = if hu_len > 1e-6 {
            [hu[0] / hu_len, hu[1] / hu_len, hu[2] / hu_len, 0.0]
        } else {
            [0.0, 0.0, 1.0, 0.0]
        };
        push_f4(&mut words, &mut cur, hemi_up_n);

        // 144..148: cluster_view_rect (clamped HDR pixel x, y, w, h)
        push_f4(&mut words, &mut cur, lighting.cluster_view_rect);

        // 148..152: cluster_z_params (z_near, z_far, z_scale, z_bias)
        let (z_near, z_far, z_scale, z_bias, _) =
            compute_cluster_z_params(lighting.near_z, lighting.far_z);
        push_f4(&mut words, &mut cur, [z_near, z_far, z_scale, z_bias]);

        // 152..156: cluster_meta
        push_u4(&mut words, &mut cur, lighting.cluster_meta);

        // 156..160: debug_tiles (tile_count, packed_views, flags (bit0=ssr_only), pad)
        let debug_tiles = if lighting.debug_tiles[0] == 0
            && !matches!(lighting.debug_view, RenderDebugView::Off)
        {
            [1, lighting.debug_view as u32, lighting.debug_tiles[2], 0]
        } else {
            lighting.debug_tiles
        };
        push_u4(&mut words, &mut cur, debug_tiles);

        debug_assert_eq!(cur, FRAME_UNIFORMS_WORDS);
        (Self { words }, view_proj)
    }
}

/// Maximum local lights stored per frustum cluster (must match `CLUSTER_MAX_LIGHTS` in `light_cull.wgsl`).
pub const CLUSTER_MAX_LIGHTS: u32 = 63;

/// Deterministic zero-readback CPU analytical mirror of `light_cull.wgsl` (`16×8×24`, `63`/cluster).
///
/// Uses the exact same frustum-cluster AABB and apex-safe spot-cone vs bounding-sphere test as the
/// compute shader, iterating over lights first with view-space Z-slice clamping so typical frames
/// (`30..128` local lights) evaluate in `< 50 µs` on CPU with zero GPU readback stalls.
#[must_use]
pub fn compute_cluster_light_stats(
    view: &[f32; 16],
    proj: &[f32; 16],
    clip_remap: [f32; 4],
    near_z: f32,
    far_z: f32,
    local_lights: &[LightDesc],
) -> ClusterLightStats {
    let mut stats = ClusterLightStats {
        light_cluster_hits: vec![0u32; local_lights.len()],
        ..ClusterLightStats::default()
    };
    if local_lights.is_empty() {
        return stats;
    }

    let (z_near, z_far, z_scale, z_bias, log_ratio) = compute_cluster_z_params(near_z, far_z);
    let inv_cz = 1.0 / (CLUSTER_DIM_Z as f32);

    // Fold clip_remap identical to `pack_cluster_cull_uniforms`.
    let eff_p00 = proj[0] * clip_remap[0];
    let eff_p11 = proj[5] * clip_remap[1];
    let eff_p20 = proj[8] * clip_remap[0] + clip_remap[2];
    let eff_p21 = proj[9] * clip_remap[1] + clip_remap[3];
    let p00 = if eff_p00.abs() > 1e-6 { eff_p00 } else { 1.0 };
    let p11 = if eff_p11.abs() > 1e-6 { eff_p11 } else { 1.0 };

    // Precompute per-column/row ray slopes and per-Z-slice bounds once (48 + 24 + 16 entries).
    let mut col_rx = [(0.0_f32, 0.0_f32); CLUSTER_DIM_X as usize];
    for (gx, slot) in col_rx.iter_mut().enumerate() {
        let ndc_x_0 = (gx as f32 / CLUSTER_DIM_X as f32) * 2.0 - 1.0;
        let ndc_x_1 = ((gx + 1) as f32 / CLUSTER_DIM_X as f32) * 2.0 - 1.0;
        let rx_a = (ndc_x_0 - eff_p20) / p00;
        let rx_b = (ndc_x_1 - eff_p20) / p00;
        *slot = (rx_a.min(rx_b), rx_a.max(rx_b));
    }
    let mut row_ry = [(0.0_f32, 0.0_f32); CLUSTER_DIM_Y as usize];
    for (gy, slot) in row_ry.iter_mut().enumerate() {
        let ndc_y_top = 1.0 - (gy as f32 / CLUSTER_DIM_Y as f32) * 2.0;
        let ndc_y_bot = 1.0 - ((gy + 1) as f32 / CLUSTER_DIM_Y as f32) * 2.0;
        let ry_a = (ndc_y_bot - eff_p21) / p11;
        let ry_b = (ndc_y_top - eff_p21) / p11;
        *slot = (ry_a.min(ry_b), ry_a.max(ry_b));
    }
    let mut z_slices = [(0.0_f32, 0.0_f32); CLUSTER_DIM_Z as usize];
    for (gz, slot) in z_slices.iter_mut().enumerate() {
        let z_min = z_near * ((gz as f32) * inv_cz * log_ratio).exp();
        let z_max = z_near * (((gz + 1) as f32) * inv_cz * log_ratio).exp();
        *slot = (z_min, z_max);
    }

    let mut cluster_counts = vec![0u32; CLUSTER_COUNT as usize];

    for (li, l) in local_lights.iter().enumerate() {
        let range = l.range;
        if !(range.is_finite() && range > 0.0) {
            continue;
        }
        // Transform light position into view space (column-major 4×4 `view`).
        let lx =
            view[0] * l.position[0] + view[4] * l.position[1] + view[8] * l.position[2] + view[12];
        let ly =
            view[1] * l.position[0] + view[5] * l.position[1] + view[9] * l.position[2] + view[13];
        let lz =
            view[2] * l.position[0] + view[6] * l.position[1] + view[10] * l.position[2] + view[14];

        let z_lo = lz - range;
        let z_hi = lz + range;
        if z_hi < z_near || z_lo > z_far {
            continue;
        }
        let gz_start = if z_lo <= z_near {
            0usize
        } else {
            ((z_lo.ln() * z_scale + z_bias).floor() as i32).clamp(0, (CLUSTER_DIM_Z - 1) as i32)
                as usize
        };
        let gz_end = if z_hi >= z_far {
            (CLUSTER_DIM_Z - 1) as usize
        } else {
            ((z_hi.ln() * z_scale + z_bias).floor() as i32).clamp(0, (CLUSTER_DIM_Z - 1) as i32)
                as usize
        };

        let is_spot = matches!(l.kind, LightType::Spot);
        let cos_phi = if is_spot {
            let phi = if l.phi.is_finite() {
                l.phi.clamp(0.0, core::f32::consts::PI)
            } else {
                0.0
            };
            (phi * 0.5).cos()
        } else {
            0.0
        };
        let spot_vs = if is_spot && cos_phi > 1e-4 {
            let sx = view[0] * l.direction[0] + view[4] * l.direction[1] + view[8] * l.direction[2];
            let sy = view[1] * l.direction[0] + view[5] * l.direction[1] + view[9] * l.direction[2];
            let sz =
                view[2] * l.direction[0] + view[6] * l.direction[1] + view[10] * l.direction[2];
            let slen = openkor_math::safe_sqrt(f64::from(sx * sx + sy * sy + sz * sz)) as f32;
            if slen > 1e-6 {
                let sin_phi =
                    openkor_math::safe_sqrt(f64::from((1.0 - cos_phi * cos_phi).max(0.0))) as f32;
                Some(([sx / slen, sy / slen, sz / slen], cos_phi, sin_phi))
            } else {
                None
            }
        } else {
            None
        };

        let range_sq = range * range;
        let mut hits = 0u32;

        for (gz, &(z_min, z_max)) in z_slices.iter().enumerate().take(gz_end + 1).skip(gz_start) {
            let cz = lz.clamp(z_min, z_max);
            let dz = lz - cz;
            let dz_sq = dz * dz;
            if dz_sq > range_sq {
                continue;
            }
            let z_center = 0.5 * (z_min + z_max);
            let z_half = 0.5 * (z_max - z_min);

            for (gy, &(min_ry, max_ry)) in row_ry.iter().enumerate() {
                let ay_min = (min_ry * z_min).min(min_ry * z_max);
                let ay_max = (max_ry * z_min).max(max_ry * z_max);
                let cy = ly.clamp(ay_min, ay_max);
                let dy = ly - cy;
                let dyz_sq = dz_sq + dy * dy;
                if dyz_sq > range_sq {
                    continue;
                }
                let y_center = 0.5 * (ay_min + ay_max);
                let y_half = 0.5 * (ay_max - ay_min);
                let row_base = (gz * (CLUSTER_DIM_Y as usize) + gy) * (CLUSTER_DIM_X as usize);

                for (gx, &(min_rx, max_rx)) in col_rx.iter().enumerate() {
                    let ax_min = (min_rx * z_min).min(min_rx * z_max);
                    let ax_max = (max_rx * z_min).max(max_rx * z_max);
                    let cx = lx.clamp(ax_min, ax_max);
                    let dx = lx - cx;
                    if dyz_sq + dx * dx > range_sq {
                        continue;
                    }

                    if let Some((s_dir, c_phi, s_phi)) = spot_vs {
                        let x_center = 0.5 * (ax_min + ax_max);
                        let x_half = 0.5 * (ax_max - ax_min);
                        let c_radius = openkor_math::safe_sqrt(f64::from(
                            x_half * x_half + y_half * y_half + z_half * z_half,
                        )) as f32;
                        let vx = x_center - lx;
                        let vy = y_center - ly;
                        let vz = z_center - lz;
                        let v1 = vx * s_dir[0] + vy * s_dir[1] + vz * s_dir[2];
                        if v1 < -c_radius || v1 > range + c_radius {
                            continue;
                        }
                        let v_sq = vx * vx + vy * vy + vz * vz;
                        let perp =
                            openkor_math::safe_sqrt(f64::from((v_sq - v1 * v1).max(0.0))) as f32;
                        let d_closest = c_phi * perp - v1 * s_phi;
                        if d_closest > c_radius {
                            continue;
                        }
                    }

                    cluster_counts[row_base + gx] += 1;
                    hits += 1;
                }
            }
        }
        stats.light_cluster_hits[li] = hits;
    }

    for &cnt in &cluster_counts {
        if cnt > 0 {
            stats.active_clusters += 1;
            stats.total_assignments += cnt.min(CLUSTER_MAX_LIGHTS);
            stats.peak_lights_per_cluster = stats.peak_lights_per_cluster.max(cnt);
            if cnt > CLUSTER_MAX_LIGHTS {
                stats.overflow_clusters += 1;
                stats.dropped_assignments += cnt - CLUSTER_MAX_LIGHTS;
            }
        }
    }
    stats
}

/// Packs `ClusterCullUniforms` (`112` bytes) for `light_cull.wgsl`, folding `clip_remap`
/// (`[sx, sy, ox, oy]`) directly into `proj_xy` so overhanging viewports and negative-X mirrors
/// align 1:1 with `scene_3d.wgsl` cluster lookup.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn pack_cluster_cull_uniforms(
    view: &[f32; 16],
    proj: &[f32; 16],
    clip_remap: [f32; 4],
    near_z: f32,
    far_z: f32,
    local_light_offset: u32,
    local_light_count: u32,
    cluster_base_word: u32,
) -> [u32; CULL_UNIFORMS_WORDS] {
    let mut words = [0u32; CULL_UNIFORMS_WORDS];
    for (i, &f) in view.iter().enumerate() {
        words[i] = f.to_bits();
    }
    let eff_p00 = proj[0] * clip_remap[0];
    let eff_p11 = proj[5] * clip_remap[1];
    let eff_p20 = proj[8] * clip_remap[0] + clip_remap[2];
    let eff_p21 = proj[9] * clip_remap[1] + clip_remap[3];
    words[16] = eff_p00.to_bits();
    words[17] = eff_p11.to_bits();
    words[18] = eff_p20.to_bits();
    words[19] = eff_p21.to_bits();

    let (z_near, z_far, _, _, log_ratio) = compute_cluster_z_params(near_z, far_z);
    let inv_cluster_z = 1.0 / (CLUSTER_DIM_Z as f32);
    words[20] = z_near.to_bits();
    words[21] = z_far.to_bits();
    words[22] = inv_cluster_z.to_bits();
    words[23] = log_ratio.to_bits();

    words[24] = local_light_offset;
    words[25] = local_light_count;
    words[26] = cluster_base_word;
    words[27] = 0;
    words
}

/// Appends one 96-byte (`24 × u32`) `GpuLight` into `@group(0) @binding(1)` `lights` staging,
/// converting sRGB light colors (`diffuse`, `ambient`) to linear light (preserving HDR gains `> 1.0`).
pub fn push_gpu_light(l: &LightDesc, out: &mut Vec<u32>) {
    let linearize_hdr_rgb = |c: [f32; 4]| -> [f32; 4] {
        let lin_ch = |v: f32| -> f32 {
            if !v.is_finite() || v <= 0.0 {
                return 0.0;
            }
            // Exact IEC sRGB EOTF on [0, 1], smooth power continuation for HDR gains > 1.0.
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        [lin_ch(c[0]), lin_ch(c[1]), lin_ch(c[2]), c[3]]
    };

    let push_f4 = |dst: &mut Vec<u32>, vals: [f32; 4]| {
        for f in vals {
            dst.push(f.to_bits());
        }
    };

    out.reserve(GPU_LIGHT_WORDS);
    let lt = l.kind as u32 as f32;
    let (slot_w, strength_w) = if matches!(l.kind, LightType::Spot) && l.shadow_slot >= 0 {
        let s = if l.shadow_strength.is_finite() {
            l.shadow_strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        (l.shadow_slot as f32, s)
    } else {
        (-1.0_f32, 0.0_f32)
    };
    match l.kind {
        LightType::Directional => {
            push_f4(out, [l.direction[0], l.direction[1], l.direction[2], -1.0]);
        }
        LightType::Point | LightType::Spot => {
            push_f4(out, [l.position[0], l.position[1], l.position[2], slot_w]);
        }
    }
    push_f4(out, linearize_hdr_rgb(l.diffuse));
    let mut amb_lin = linearize_hdr_rgb(l.ambient);
    amb_lin[3] = strength_w;
    push_f4(out, amb_lin);
    push_f4(
        out,
        [
            l.attenuation[0],
            l.attenuation[1],
            l.attenuation[2],
            l.range,
        ],
    );

    let grazing = if l.grazing_lift.is_finite() {
        l.grazing_lift.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if matches!(l.kind, LightType::Spot) {
        let (dx, dy, dz) = (l.direction[0], l.direction[1], l.direction[2]);
        let len = openkor_math::safe_sqrt(f64::from(dx * dx + dy * dy + dz * dz)) as f32;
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
        push_f4(out, [nx, ny, nz, lt]);
        push_f4(
            out,
            [(theta * 0.5).cos(), (phi * 0.5).cos(), falloff, grazing],
        );
    } else {
        push_f4(out, [0.0, 0.0, 1.0, lt]);
        let pt_grazing = if matches!(l.kind, LightType::Point) {
            grazing
        } else {
            0.0
        };
        push_f4(out, [1.0, 1.0, 0.0, pt_grazing]);
    }
}

/// Appends one 96-byte (`24 × u32`) `ObjectInstance` into `@group(2) @binding(0)` staging,
/// linearizing `tint_rgba.rgb` while preserving linear `tint_rgba.a`.
pub fn push_object_instance(
    world_matrix: &[f32; 16],
    tint_rgba_srgb: [f32; 4],
    light_offset: u32,
    light_count: u32,
    object_flags: u32,
    out: &mut Vec<u32>,
) {
    out.reserve(OBJECT_INSTANCE_WORDS);
    for &f in world_matrix {
        out.push(f.to_bits());
    }
    let tint_lin = srgb_rgba_to_linear(tint_rgba_srgb);
    for f in tint_lin {
        out.push(f.to_bits());
    }
    out.push(light_offset);
    out.push(light_count);
    out.push(object_flags);
    out.push(0);
}

/// Packed `@group(2) @binding(1)` `MaterialUniforms` (`176` bytes <= `256` B alignment quantum).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedMaterialUniforms {
    pub words: [u32; MATERIAL_UNIFORMS_WORDS],
}

impl PackedMaterialUniforms {
    /// Packs per-draw material, combiner, semantic PBR, sidecar PBR map mask, and alpha-test state
    /// from [`Draw3DState`], converting sRGB material/tex_factor colors to linear light.
    #[must_use]
    pub fn from_draw_3d(
        state: &Draw3DState,
        has_tex0: bool,
        has_tex1: bool,
        tex0_has_color_key: bool,
        eff_a2c: bool,
        effective_pbr_mask: u8,
    ) -> Self {
        let mut words = [0u32; MATERIAL_UNIFORMS_WORDS];
        let mut cur = 0usize;
        let push_f4 = |w: &mut [u32; MATERIAL_UNIFORMS_WORDS], c: &mut usize, vals: [f32; 4]| {
            for f in vals {
                w[*c] = f.to_bits();
                *c += 1;
            }
        };
        let push_u4 = |w: &mut [u32; MATERIAL_UNIFORMS_WORDS], c: &mut usize, vals: [u32; 4]| {
            for u in vals {
                w[*c] = u;
                *c += 1;
            }
        };

        // 0..16: mat_diffuse, mat_ambient, mat_emissive, tex_factor (all linear RGB + linear A)
        push_f4(
            &mut words,
            &mut cur,
            srgb_rgba_to_linear(state.material.diffuse),
        );
        push_f4(
            &mut words,
            &mut cur,
            srgb_rgba_to_linear(state.material.ambient),
        );
        let linearize_hdr_rgba = |c: [f32; 4]| -> [f32; 4] {
            let lin_ch = |v: f32| -> f32 {
                if !v.is_finite() || v <= 0.0 {
                    return 0.0;
                }
                if v <= 1.0 {
                    crate::pixels::srgb_to_linear_f32(v)
                } else {
                    v
                }
            };
            [lin_ch(c[0]), lin_ch(c[1]), lin_ch(c[2]), c[3]]
        };
        push_f4(
            &mut words,
            &mut cur,
            linearize_hdr_rgba(state.material.emissive),
        );
        push_f4(&mut words, &mut cur, srgb_rgba_to_linear(state.tex_factor));

        let s0 = &state.stages[0];
        let s1 = &state.stages[1];
        let s0_active = s0.color_op > 1;
        let (alpha_test, alpha_func, alpha_ref) = if state.alpha_test_enable {
            let raw_ref = f32::from(state.alpha_ref) / 255.0;
            let eff_ref = if eff_a2c {
                raw_ref.max(15.0 / 255.0)
            } else {
                raw_ref
            };
            (1u32, state.alpha_func as u32, eff_ref)
        } else if state.alpha_to_coverage {
            // OpaqueCutout foliage/fence: 15/255 threshold for both A2C and 1x MSAA discard fallback.
            (1u32, 5u32 /* GREATER */, 15.0 / 255.0)
        } else if state.color_key_enable && s0_active && has_tex0 && tex0_has_color_key {
            (1u32, 5u32 /* GREATER */, 0.5f32)
        } else if !eff_a2c
            && state.alpha_blend_enable
            && state.src_blend == BlendFactor::SrcAlpha
            && state.dst_blend == BlendFactor::InvSrcAlpha
            && state.z_enable
            && state.z_write_enable
        {
            (1u32, 5u32 /* GREATER */, 0.0f32)
        } else {
            (0u32, 8u32, 0.0f32)
        };

        // 16..20: stage1_planar_refl (scale_x, scale_y, active, alpha_ref)
        let (pr_x, pr_y, pr_active) = if !state.is_rhw && has_tex1 && s1.planar_refl_active {
            (s1.planar_refl_scale[0], s1.planar_refl_scale[1], 1.0)
        } else {
            (0.0, 0.0, 0.0)
        };
        push_f4(&mut words, &mut cur, [pr_x, pr_y, pr_active, alpha_ref]);

        // 20..24: pbr_params (roughness, metallic, clearcoat, emissive_gain)
        let sem = state.semantic_material;
        push_f4(
            &mut words,
            &mut cur,
            [
                sem.roughness,
                sem.metallic,
                sem.clearcoat,
                sem.emissive_gain,
            ],
        );

        // 24..32: stage0_op, stage1_op
        push_u4(
            &mut words,
            &mut cur,
            [
                s0.color_op,
                (s0.color_arg1 & 0xFF) | ((s0.color_arg2 & 0xFF) << 8),
                s0.alpha_op,
                (s0.alpha_arg1 & 0xFF) | ((s0.alpha_arg2 & 0xFF) << 8),
            ],
        );
        push_u4(
            &mut words,
            &mut cur,
            [
                s1.color_op,
                (s1.color_arg1 & 0xFF) | ((s1.color_arg2 & 0xFF) << 8),
                s1.alpha_op,
                (s1.alpha_arg1 & 0xFF) | ((s1.alpha_arg2 & 0xFF) << 8),
            ],
        );

        let lighting_on = state.lighting_enable && !state.is_rhw && state.has_normal;
        // 32..36: flags0 (is_rhw, has_diffuse, lighting, color_vertex)
        push_u4(
            &mut words,
            &mut cur,
            [
                u32::from(state.is_rhw),
                u32::from(state.has_diffuse),
                u32::from(lighting_on),
                u32::from(state.color_vertex),
            ],
        );

        // 36..40: flags1 (mat_src_packed, tex_trans_packed, tci0, tci1)
        let mat_src_packed = (state.diff_mat_src & 0xF)
            | ((state.amb_mat_src & 0xF) << 4)
            | ((state.emis_mat_src & 0xF) << 8);
        let tex_trans_packed =
            (s0.tex_transform_flags & 0xFFFF) | ((s1.tex_transform_flags & 0xFFFF) << 16);
        push_u4(
            &mut words,
            &mut cur,
            [
                mat_src_packed,
                tex_trans_packed,
                s0.tex_coord_index,
                s1.tex_coord_index,
            ],
        );

        // 40..44: flags2 (has_tex0, has_tex1, alpha_test_func_packed, surface_flags)
        // Bits 16..18 encode `early_alpha_mode` so `scene_3d.wgsl` can discard completely
        // transparent cutout/alpha-blend pixels (e.g., 95% of fullscreen windscreen `glass.txr`
        // and cutout foliage borders) BEFORE `eval_per_pixel_lights` and shadow PCF whenever
        // `cur.a <= t0.a` is guaranteed by the stage combiners:
        //   1 = alpha-test GREATER (`t0.a <= alpha_ref` discards)
        //   2 = non-depth-writing `SrcAlpha / InvSrcAlpha` (`t0.a <= 0.002` discards)
        let s0_alpha_bounded_by_tex0 = s0_active
            && has_tex0
            && ((s0.alpha_op == 2 && s0.alpha_arg1 == 2)
                || (s0.alpha_op == 4 && (s0.alpha_arg1 == 2 || s0.alpha_arg2 == 2)));
        let s1_preserves_or_scales_cur_alpha = s1.color_op <= 1
            || s1.alpha_op <= 1
            || (s1.alpha_op == 3 && s1.alpha_arg2 == 1)
            || (s1.alpha_op == 2 && s1.alpha_arg1 == 1)
            || (s1.alpha_op == 4 && (s1.alpha_arg1 == 1 || s1.alpha_arg2 == 1));
        let early_alpha_mode: u32 =
            if !eff_a2c && s0_alpha_bounded_by_tex0 && s1_preserves_or_scales_cur_alpha {
                if alpha_test != 0 && alpha_func == 5 {
                    1
                } else if lighting_on
                    && alpha_test == 0
                    && !state.z_write_enable
                    && state.alpha_blend_enable
                    && state.src_blend == BlendFactor::SrcAlpha
                    && state.dst_blend == BlendFactor::InvSrcAlpha
                {
                    2
                } else {
                    0
                }
            } else {
                0
            };
        let alpha_packed = (alpha_test & 0xFF)
            | ((alpha_func & 0xFF) << 8)
            | ((early_alpha_mode & 0x3) << 16)
            | ((u32::from(effective_pbr_mask) & 0xF) << 20)
            | (u32::from(sem.class as u8) << 24);
        push_u4(
            &mut words,
            &mut cur,
            [
                u32::from(has_tex0),
                u32::from(has_tex1),
                alpha_packed,
                sem.flags,
            ],
        );

        debug_assert_eq!(cur, MATERIAL_UNIFORMS_WORDS);
        Self { words }
    }

    /// Returns `true` when this material can execute a fragment `discard` (alpha-test or early
    /// transparent discard under non-A2C), requiring a `MAY_DISCARD = true` specialized pipeline.
    #[inline]
    #[must_use]
    pub const fn may_discard(&self) -> bool {
        let alpha_packed = self.words[42];
        (alpha_packed & 0xFF) != 0 || ((alpha_packed >> 16) & 0x3) != 0
    }
}

/// Packs `Ui2DUniforms` (`viewport: vec4<f32>`, `flags: vec4<u32>`) for `ui_2d.wgsl`.
#[must_use]
pub fn pack_ui_2d_uniforms(
    logical_w: u32,
    logical_h: u32,
    has_tex0: bool,
    sharp_2d: bool,
    color_key: bool,
    tex_is_srgb: bool,
) -> [u32; UI_2D_UNIFORMS_WORDS] {
    let alpha_ref = if color_key { 0.004f32 } else { 0.0f32 };
    [
        (logical_w.max(1) as f32).to_bits(),
        (logical_h.max(1) as f32).to_bits(),
        alpha_ref.to_bits(),
        0,
        u32::from(has_tex0),
        u32::from(has_tex0 && sharp_2d),
        u32::from(color_key),
        u32::from(has_tex0 && tex_is_srgb),
    ]
}

/// Color-space transfer mode for `resolve_blit.wgsl` (`BlitUniforms::flags.y`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum BlitColorMode {
    /// Identity LDR `[0, 1]` clamp (`present_2d`, non-sRGB swapchain present, downsampled readback).
    LdrIdentity = 0,
    /// sRGB -> linear EOTF (`scene_ldr` -> sRGB swapchain present).
    LinearizeSrgb = 1,
    /// Linear HDR -> `ResolveLinear` (`k = 0.95`) + sRGB OETF (`scene_hdr` -> `scene_ldr`).
    ResolveLinearToSrgb = 2,
    /// Linear HDR -> `ResolveLinear` (`k = 0.95`) linear output (for `Rgba8UnormSrgb` targets).
    ResolveLinearOnly = 3,
}

/// Windscreen refraction output mode for `resolve_blit.wgsl` (`BlitUniforms::flags.z`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GlassRefractMode {
    Off = 0,
    /// Target is `Rgba8Unorm`: apply `ResolveLinear` + explicit sRGB OETF.
    ToUnormSrgbEncoded = 1,
    /// Target is `Rgba8UnormSrgb`: apply `ResolveLinear` linear output (hardware encodes sRGB).
    ToSrgbHardwareEncoded = 2,
}

/// Packs `ClearUniforms` (`color: vec4<f32>`, `depth_pad: vec4<f32>`).
#[must_use]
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
#[must_use]
pub fn pack_blit_uniforms(
    uv_rect: [f32; 4],
    force_opaque_alpha: bool,
    linearize_srgb: bool,
) -> [u32; BLIT_UNIFORMS_WORDS] {
    let mode = if linearize_srgb {
        BlitColorMode::LinearizeSrgb
    } else {
        BlitColorMode::LdrIdentity
    };
    pack_blit_uniforms_mode(uv_rect, force_opaque_alpha, mode, GlassRefractMode::Off)
}

/// Packs `BlitUniforms` with explicit [`BlitColorMode`] and [`GlassRefractMode`].
#[must_use]
pub fn pack_blit_uniforms_mode(
    uv_rect: [f32; 4],
    force_opaque_alpha: bool,
    color_mode: BlitColorMode,
    glass_refract: GlassRefractMode,
) -> [u32; BLIT_UNIFORMS_WORDS] {
    [
        uv_rect[0].to_bits(),
        uv_rect[1].to_bits(),
        uv_rect[2].to_bits(),
        uv_rect[3].to_bits(),
        u32::from(force_opaque_alpha),
        color_mode as u32,
        glass_refract as u32,
        0,
    ]
}

/// Packs `BlitUniforms` for unclamped HDR-to-HDR pass-through (`flags.w = 1`, MSAA seed).
#[must_use]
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

/// Packs `BlitUniforms` for 4-tap bilinear tent downsample into `EnvProbe` `Rgba16Float` mips (`flags.w = 2`).
#[must_use]
pub fn pack_blit_uniforms_env_mip_downsample() -> [u32; BLIT_UNIFORMS_WORDS] {
    [
        0.0f32.to_bits(),
        0.0f32.to_bits(),
        1.0f32.to_bits(),
        1.0f32.to_bits(),
        0,
        0,
        0,
        2,
    ]
}

/// Packs `OverlayUniforms` (`screen_size: vec4<f32>`).
#[must_use]
pub fn pack_overlay_uniforms(screen_w: u32, screen_h: u32) -> [u32; OVERLAY_UNIFORMS_WORDS] {
    [
        (screen_w.max(1) as f32).to_bits(),
        (screen_h.max(1) as f32).to_bits(),
        0,
        0,
    ]
}

/// Packs `GtaoUniforms` (`56` `u32` words = `224` bytes) for `gtao.wgsl` and `gtao_blur.wgsl`.
#[must_use]
pub fn pack_gtao_uniforms(
    view: &[f32; 16],
    proj_rev: &[f32; 16],
    full_width: u32,
    full_height: u32,
    ao_width: u32,
    ao_height: u32,
) -> [u32; GTAO_UNIFORMS_WORDS] {
    let inv_proj = invert_mat4_f64(proj_rev).unwrap_or([
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ]);
    let mut out = [0u32; GTAO_UNIFORMS_WORDS];
    let mut c = 0usize;
    for m in [view, proj_rev, &inv_proj] {
        for &v in m {
            out[c] = v.to_bits();
            c += 1;
        }
    }
    for v in [
        full_width.max(1) as f32,
        full_height.max(1) as f32,
        ao_width.max(1) as f32,
        ao_height.max(1) as f32,
        1.15_f32, // world radius (m)
        65.0_f32, // distance fade start (m)
        85.0_f32, // distance fade end (m)
        1.35_f32, // contrast power
    ] {
        out[c] = v.to_bits();
        c += 1;
    }
    debug_assert_eq!(c, GTAO_UNIFORMS_WORDS);
    out
}

/// Packs `ResolvePostUniforms` (`8` `u32` words = `32` bytes) for `resolve_post.wgsl`.
#[must_use]
pub fn pack_resolve_post_uniforms(
    bloom_intensity: f32,
    write_luma_alpha: bool,
) -> [u32; RESOLVE_POST_UNIFORMS_WORDS] {
    pack_resolve_post_uniforms_with_debug(bloom_intensity, write_luma_alpha, 0, 0)
}

/// Packs `ResolvePostUniforms` (`8` `u32` words = `32` bytes) with optional multi-view debug tile
/// fields (`flags.y = tile_count`, `flags.z = packed_views`) for `Overexposure` visualization.
#[must_use]
pub fn pack_resolve_post_uniforms_with_debug(
    bloom_intensity: f32,
    write_luma_alpha: bool,
    debug_tile_count: u32,
    debug_packed_views: u32,
) -> [u32; RESOLVE_POST_UNIFORMS_WORDS] {
    [
        bloom_intensity.max(0.0).to_bits(),
        0,
        0,
        0,
        u32::from(write_luma_alpha),
        debug_tile_count,
        debug_packed_views,
        0,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_vertex_and_uniform_byte_sizes_match_wgsl_alignment() {
        assert_eq!(VERTEX_3D_STRIDE, 36);
        assert_eq!(VERTEX_2D_STRIDE, 28);
        assert_eq!(OVERLAY_VERTEX_STRIDE, 20);
        assert_eq!(FRAME_UNIFORMS_SIZE, 640);
        assert_eq!(FRAME_UNIFORMS_SIZE % 16, 0);
        assert_eq!(CULL_UNIFORMS_SIZE, 112);
        assert_eq!(CULL_UNIFORMS_SIZE % 16, 0);
        assert_eq!(CLUSTER_DATA_BUFFER_BYTES, 6_291_456);
        assert_eq!(GPU_LIGHT_SIZE, 96);
        assert_eq!(GPU_LIGHT_SIZE % 16, 0);
        assert_eq!(OBJECT_INSTANCE_SIZE, 96);
        assert_eq!(OBJECT_INSTANCE_SIZE % 16, 0);
        assert_eq!(MATERIAL_UNIFORMS_SIZE, 176);
        const { assert!(MATERIAL_UNIFORMS_SIZE <= 256) };
        assert_eq!(MATERIAL_UNIFORMS_SIZE % 16, 0);
        assert_eq!(UI_2D_UNIFORMS_SIZE, 32);
        assert_eq!(CLEAR_UNIFORMS_SIZE, 32);
        assert_eq!(BLIT_UNIFORMS_SIZE, 32);
        assert_eq!(OVERLAY_UNIFORMS_SIZE, 16);
        assert_eq!(GTAO_UNIFORMS_SIZE, 224);
        assert_eq!(GTAO_UNIFORMS_SIZE % 16, 0);
        assert_eq!(RESOLVE_POST_UNIFORMS_SIZE, 32);
        assert_eq!(RESOLVE_POST_UNIFORMS_SIZE % 16, 0);
    }

    #[test]
    fn vertex3d_and_vertex2d_packing_offsets_and_quantization() {
        let mut v3_words = Vec::new();
        let v3 = Vertex3D::new(
            [1.0, -2.5, 3.25],
            [0.0, 1.0, -1.0],
            [255, 128, 0, 200],
            [12.5, -4.25],
            [0.25, 0.75],
        );
        push_vertex_3d(&[v3], &mut v3_words);
        assert_eq!(v3_words.len(), VERTEX_3D_WORDS);
        assert_eq!(f32::from_bits(v3_words[0]), 1.0);
        assert_eq!(f32::from_bits(v3_words[1]), -2.5);
        assert_eq!(f32::from_bits(v3_words[2]), 3.25);
        assert_eq!(v3_words[3].to_le_bytes(), [0u8, 127u8, (-127i8) as u8, 0u8]);
        assert_eq!(v3_words[4].to_le_bytes(), [255, 128, 0, 200]);
        assert_eq!(f32::from_bits(v3_words[5]), 12.5);
        assert_eq!(f32::from_bits(v3_words[6]), -4.25);
        assert_eq!(f32::from_bits(v3_words[7]), 0.25);
        assert_eq!(f32::from_bits(v3_words[8]), 0.75);

        let mut v2_words = Vec::new();
        let v2 = Vertex2D::new(
            [100.0, 200.0],
            [0.5, 0.25],
            [10, 20, 30, 255],
            [0.0, 0.5, 1.0, 1.0],
        );
        push_vertex_2d(&[v2], &mut v2_words);
        assert_eq!(v2_words.len(), VERTEX_2D_WORDS);
        assert_eq!(f32::from_bits(v2_words[0]), 100.0);
        assert_eq!(f32::from_bits(v2_words[1]), 200.0);
        assert_eq!(f32::from_bits(v2_words[2]), 0.5);
        assert_eq!(f32::from_bits(v2_words[3]), 0.25);
        assert_eq!(v2_words[4].to_le_bytes(), [10, 20, 30, 255]);
        assert_eq!(v2_words[5] & 0xFFFF, 0);
        assert!(((v2_words[5] >> 16) as i32 - 32768).abs() <= 1);
        assert_eq!(v2_words[6] & 0xFFFF, 65535);
        assert_eq!(v2_words[6] >> 16, 65535);
    }

    #[test]
    fn packed_frame_material_and_ui2d_uniforms_match_wgsl_offsets() {
        let st = Draw3DState {
            is_rhw: true,
            fog_enable: true,
            fog_mode: 3,
            fog_start: 10.0,
            fog_end: 100.0,
            fog_density: 0.25,
            alpha_test_enable: true,
            alpha_func: crate::types::CompareFunc::Greater,
            alpha_ref: 128,
            ..Default::default()
        };

        let id = crate::types::StageState::identity_matrix();
        let lighting = FrameLightingPack {
            lighting_mode: 1,
            debug_view: RenderDebugView::LightClusterHeatmap,
            sky_ambient: None,
            ground_ambient: [0.25, 0.25, 0.25, 1.0],
            hemi_up: [0.0, 0.0, 2.0],
            cluster_view_rect: [10.0, 20.0, 320.0, 200.0],
            near_z: 0.5,
            far_z: 1000.0,
            cluster_meta: [196_608, 2, 1, 3],
            time_secs: 42.5,
            wetness: 0.75,
            rain_intensity: 0.5,
            env_mip_max: 7.0,
            reflection_flags: 0x0F,
            post_flags: POST_FLAG_AO_ACTIVE,
            inv_hdr_size: [1.0 / 640.0, 1.0 / 480.0],
            debug_tiles: [0, 0, 0, 0],
        };
        let (frame, _vp) =
            PackedFrameUniforms::from_draw_3d(&st, [1.5, 2.0, -0.5, 0.25], &id, 7, &lighting);
        assert_eq!(f32::from_bits(frame.words[104]), 1.5);
        assert_eq!(f32::from_bits(frame.words[107]), 0.25);
        assert_eq!(f32::from_bits(frame.words[112]), 10.0);
        assert_eq!(f32::from_bits(frame.words[113]), 100.0);
        assert_eq!(f32::from_bits(frame.words[114]), 0.25);
        assert_eq!(f32::from_bits(frame.words[115]), 7.0); // env_mip_max
        assert_eq!(f32::from_bits(frame.words[120]), 42.5); // time_secs
        assert_eq!(f32::from_bits(frame.words[121]), 0.75); // wetness
        assert_eq!(f32::from_bits(frame.words[123]), 0.5); // rain_intensity
        assert_eq!(f32::from_bits(frame.words[127]), 1.0 / 640.0); // inv_hdr_w
        assert_eq!(f32::from_bits(frame.words[131]), 1.0 / 480.0); // inv_hdr_h
        assert_eq!(frame.words[132], 7); // frame_index
        assert_eq!(frame.words[133], 1); // fog_enable
        assert_eq!(frame.words[134], 3); // fog_mode
        assert_eq!(
            frame.words[135],
            1 | (1 << 8) | (0x0F << 16) | (POST_FLAG_AO_ACTIVE << 24)
        ); // lighting_mode | debug_view | reflection_flags | post_flags

        let gtao_u = pack_gtao_uniforms(&id, &id, 640, 480, 320, 240);
        assert_eq!(f32::from_bits(gtao_u[48]), 640.0);
        assert_eq!(f32::from_bits(gtao_u[49]), 480.0);
        assert_eq!(f32::from_bits(gtao_u[50]), 320.0);
        assert_eq!(f32::from_bits(gtao_u[51]), 240.0);
        assert_eq!(f32::from_bits(gtao_u[52]), 1.15);

        let res_u = pack_resolve_post_uniforms(DEFAULT_BLOOM_INTENSITY, true);
        assert_eq!(f32::from_bits(res_u[0]), DEFAULT_BLOOM_INTENSITY);
        assert_eq!(res_u[4], 1);
        assert!((f32::from_bits(frame.words[142]) - 1.0).abs() < 1e-6); // normalized hemi_up.z
        assert_eq!(f32::from_bits(frame.words[144]), 10.0); // cluster_view_rect.x
        assert_eq!(f32::from_bits(frame.words[148]), 0.5); // z_near
        assert_eq!(f32::from_bits(frame.words[149]), 1000.0); // z_far
        assert_eq!(frame.words[152], 196_608); // cluster_meta.x
        assert_eq!(frame.words[153], 2); // dir_off
        assert_eq!(frame.words[154], 1); // dir_cnt
        assert_eq!(frame.words[155], 3); // local_off

        let cull = pack_cluster_cull_uniforms(
            &id,
            &id,
            [1.5, 2.0, -0.5, 0.25],
            0.5,
            1000.0,
            3,
            12,
            196_608,
        );
        assert_eq!(f32::from_bits(cull[16]), 1.5);
        assert_eq!(f32::from_bits(cull[17]), 2.0);
        assert_eq!(f32::from_bits(cull[18]), -0.5);
        assert_eq!(f32::from_bits(cull[19]), 0.25);
        assert_eq!(cull[24], 3);
        assert_eq!(cull[25], 12);
        assert_eq!(cull[26], 196_608);

        let mat = PackedMaterialUniforms::from_draw_3d(&st, true, false, false, false, 0b1011);
        assert!((f32::from_bits(mat.words[19]) - (128.0 / 255.0)).abs() < 1e-6);
        assert_eq!(mat.words[32], 1); // is_rhw
        assert_eq!(mat.words[40], 1); // has_tex0
        assert_eq!(mat.words[42] & 0xFF, 1); // alpha_test
        assert_eq!((mat.words[42] >> 8) & 0xFF, 5); // GREATER
        assert_eq!((mat.words[42] >> 20) & 0xF, 0b1011); // pbr_map_mask (bits 20..24)
        assert_eq!(
            (mat.words[42] >> 24) & 0xFF,
            st.semantic_material.class as u32
        ); // sem.class preserved

        let ui = pack_ui_2d_uniforms(800, 600, true, true, true, true);
        assert_eq!(f32::from_bits(ui[0]), 800.0);
        assert_eq!(f32::from_bits(ui[1]), 600.0);
        assert_eq!(f32::from_bits(ui[2]), 0.004);
        assert_eq!(ui[4], 1); // has_tex0
        assert_eq!(ui[5], 1); // sharp_2d
        assert_eq!(ui[6], 1); // alpha_test
        assert_eq!(ui[7], 1); // tex_is_srgb
    }

    #[test]
    fn spotlight_nan_angles_and_falloff_emit_finite_gpu_light() {
        let light = LightDesc {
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
            grazing_lift: f32::NAN,
            shadow_slot: 3,
            shadow_strength: f32::NAN,
        };
        let mut out = Vec::new();
        push_gpu_light(&light, &mut out);
        assert_eq!(out.len(), GPU_LIGHT_WORDS);
        assert_eq!(f32::from_bits(out[3]), 3.0);
        assert_eq!(f32::from_bits(out[11]), 0.0);
        for &bits in &out[20..24] {
            assert!(f32::from_bits(bits).is_finite());
        }
        // Point lights must force pos_dir.w = -1.0 and ambient.w = 0.0 even if fields are set.
        let pt = LightDesc {
            kind: LightType::Point,
            shadow_slot: 2,
            shadow_strength: 1.0,
            ..LightDesc::default()
        };
        let mut out_pt = Vec::new();
        push_gpu_light(&pt, &mut out_pt);
        assert_eq!(f32::from_bits(out_pt[3]), -1.0);
        assert_eq!(f32::from_bits(out_pt[11]), 0.0);
    }

    #[test]
    fn modular_wgsl_sources_compose_with_expected_entry_points() {
        let s3d = scene_3d_wgsl();
        assert!(s3d.contains("fn cotangent_frame("));
        assert!(s3d.contains("override ALPHA_TO_COVERAGE"));
        assert!(s3d.contains("override MAY_DISCARD"));
        assert!(s3d.contains("override SHADING_MODE"));
        assert!(s3d.contains("override SHADOWS_ON"));
        assert!(s3d.contains("override DEBUG_VIEW_ON"));
        assert!(s3d.contains("override REFLECTIONS_ON"));
        assert!(s3d.contains("override FORCE_OPAQUE_ALPHA"));
        assert!(s3d.contains("@invariant @builtin(position)"));
        assert!(s3d.contains("fn compute_wet_road_refl_weight("));
        assert!(s3d.contains("fn oct_encode("));
        assert!(s3d.contains("SURFACE_SRGB_ALPHA_BLEND"));
        assert!(s3d.contains("SURFACE_WET_SURFACE"));
        assert!(s3d.contains("SURFACE_CLASS_CAR_PAINT"));
        assert!(s3d.contains("@group(0) @binding(1) var<storage, read> lights"));
        assert!(s3d.contains("@group(0) @binding(2) var<storage, read> cluster_data"));
        assert!(s3d.contains("@group(0) @binding(3) var<uniform> shadow: ShadowUniforms"));
        assert!(s3d.contains("@group(0) @binding(4) var t_csm_shadow: texture_depth_2d_array"));
        assert!(s3d.contains("@group(0) @binding(5) var s_shadow_cmp: sampler_comparison"));
        assert!(s3d.contains("@group(0) @binding(6) var t_spot_shadow_atlas: texture_depth_2d"));
        assert!(s3d.contains("@group(0) @binding(7) var<uniform> spot_shadow: SpotShadowUniforms"));
        assert!(s3d.contains("@group(0) @binding(8) var t_env_cubemap: texture_cube<f32>"));
        assert!(s3d.contains("@group(0) @binding(9) var s_env_linear: sampler"));
        assert!(s3d.contains("textureSampleCompareLevel("));
        assert!(s3d.contains("@group(2) @binding(0) var<storage, read> objects"));

        let sd = shadow_depth_wgsl();
        assert!(sd.contains("fn vs_opaque("));
        assert!(sd.contains("fn vs_cutout("));
        assert!(sd.contains("fn vs_clear("));
        assert!(sd.contains("fn fs_cutout("));
        assert!(sd.contains("@group(1) @binding(0) var<storage, read> objects"));
        assert_eq!(SHADOW_UNIFORMS_SIZE, 336);
        assert_eq!(SPOT_SHADOW_UNIFORMS_SIZE, 1552);
        assert_eq!(SHADOW_PASS_UNIFORMS_SIZE, 80);

        let sap = spot_atlas_preview_wgsl();
        assert!(sap.contains("textureDimensions(t_spot_shadow_atlas)"));
        assert!(sap.contains("textureLoad(t_spot_shadow_atlas"));

        let lc = light_cull_wgsl();
        assert!(lc.contains("@compute @workgroup_size(4, 4, 4)"));
        assert!(lc.contains("fn cs_main("));
        assert!(lc.contains("struct GpuLight"));

        let u2d = ui_2d_wgsl();
        assert!(u2d.contains("override TARGET_IS_HDR"));
        assert!(u2d.contains("fn srgb_to_linear("));

        let rb = resolve_blit_wgsl();
        assert!(rb.contains("RESOLVE_LINEAR_K"));
        assert!(clear_wgsl().contains("fn fs_main()"));
        assert!(overlay_wgsl().contains("t_atlas"));

        let pp = prepass_wgsl();
        assert!(pp.contains("@invariant @builtin(position)"));
        assert!(pp.contains("override ALPHA_TO_COVERAGE"));
        assert!(pp.contains("override MAY_DISCARD"));
        assert!(pp.contains("fn oct_encode("));

        let dr = depth_resolve_wgsl();
        assert!(dr.contains("textureNumSamples(t_depth_ms)"));
        assert!(dr.contains("@builtin(frag_depth)"));

        let ssr = ssr_wgsl();
        assert!(ssr.contains("textureLoad(t_depth_1x"));
        assert!(ssr.contains("textureLoad(t_normal_rough"));
        assert!(ssr.contains("fn oct_decode("));
        assert!(!ssr.contains("var<storage"));

        let ssrc = ssr_composite_wgsl();
        assert!(ssrc.contains("fn sample_ssr_bilateral("));
        assert!(!ssrc.contains("var t_scene_hdr"));
        assert_eq!(SSR_UNIFORMS_SIZE, 416);
    }

    #[test]
    fn invert_mat4_f64_and_ssr_uniform_packing_preserve_large_world_coords() {
        let near = 0.5_f32;
        let far = 2200.0_f32;
        let q = far / (far - near);
        let mut proj = [0.0_f32; 16];
        proj[0] = 1.3;
        proj[5] = 1.7;
        proj[10] = q;
        proj[11] = 1.0;
        proj[14] = -q * near;
        let proj_rev = reverse_z_proj_matrix(&proj);

        // Camera at large world coordinates (±5000 m) looking along +Y (Z-up -> D3D7 view +Z).
        let view = [
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -5000.0, -120.0, 4500.0,
            1.0,
        ];
        let vp = mul_mat4_col_major(&proj_rev, &view);
        let inv_vp = invert_mat4_f64(&vp).expect("invertible view_proj");
        let prod = mul_mat4_col_major(&inv_vp, &vp);
        for c in 0..4 {
            for r in 0..4 {
                let exp = if c == r { 1.0 } else { 0.0 };
                assert!(
                    (prod[c * 4 + r] - exp).abs() < 1e-3,
                    "prod[{c},{r}] = {} expected {exp}",
                    prod[c * 4 + r]
                );
            }
        }
        assert!(invert_mat4_f64(&[0.0; 16]).is_none());

        let packed = pack_ssr_uniforms(&SsrUniformParams {
            view,
            proj_rev,
            prev_view_proj: vp,
            cam_world_pos: [5000.0, -4500.0, 120.0],
            env_mip_max: 7.0,
            time_secs: 12.5,
            wetness: 0.9,
            rain_intensity: 0.6,
            history_valid: true,
            full_width: 1280,
            full_height: 720,
            ssr_width: 640,
            ssr_height: 360,
            scale_divisor: 2,
            max_steps: 32,
            debug_view: RenderDebugView::SSRConfidence,
            frame_index: 99,
            fog_params: [10.0, 200.0, 0.0, 3.0],
            atmospheric_fog: true,
            debug_tiles: [1, RenderDebugView::SSRConfidence as u32, 1, 0],
        });
        assert_eq!(f32::from_bits(packed[80]), 5000.0);
        assert_eq!(f32::from_bits(packed[83]), 7.0);
        assert_eq!(f32::from_bits(packed[87]), 1.0);
        assert_eq!(f32::from_bits(packed[88]), 1280.0);
        assert_eq!(packed[92], 2);
        assert_eq!(packed[93] & 0xFFFF, 32);
        assert_eq!(packed[93] >> 16, 1);
        assert_eq!(packed[94], RenderDebugView::SSRConfidence as u32);
        assert_eq!(packed[95], 99);
        assert_eq!(packed[100], 1);
        assert_eq!(packed[101], RenderDebugView::SSRConfidence as u32);
        assert_eq!(packed[102], 1);
    }

    #[test]
    fn compute_cluster_light_stats_handles_empty_sparse_and_saturated_clusters() {
        let id = crate::types::StageState::identity_matrix();
        let mut proj = [0.0_f32; 16];
        proj[0] = 1.0;
        proj[5] = 1.0;
        proj[10] = 2200.0 / (2200.0 - 0.25);
        proj[11] = 1.0;
        proj[14] = -proj[10] * 0.25;
        let remap = [1.0, 1.0, 0.0, 0.0];

        // 1. Empty light slice -> all-zero stats.
        let empty = compute_cluster_light_stats(&id, &proj, remap, 0.25, 2200.0, &[]);
        assert_eq!(empty.active_clusters, 0);
        assert_eq!(empty.total_assignments, 0);
        assert_eq!(empty.peak_lights_per_cluster, 0);
        assert_eq!(empty.overflow_clusters, 0);
        assert_eq!(empty.dropped_assignments, 0);
        assert!(empty.light_cluster_hits.is_empty());

        // 2. Sparse point + spot lights in view frustum.
        let pt = LightDesc {
            kind: LightType::Point,
            position: [0.0, 0.0, 20.0],
            range: 8.0,
            ..LightDesc::default()
        };
        let spot = LightDesc {
            kind: LightType::Spot,
            position: [0.0, 0.0, 15.0],
            direction: [0.0, 0.0, 1.0],
            range: 30.0,
            phi: 0.8,
            ..LightDesc::default()
        };
        let behind = LightDesc {
            kind: LightType::Point,
            position: [0.0, 0.0, -50.0],
            range: 10.0,
            ..LightDesc::default()
        };

        let sparse =
            compute_cluster_light_stats(&id, &proj, remap, 0.25, 2200.0, &[pt, spot, behind]);
        assert!(sparse.active_clusters > 0);
        assert_eq!(sparse.overflow_clusters, 0);
        assert_eq!(sparse.dropped_assignments, 0);
        assert!(sparse.light_cluster_hits[0] > 0);
        assert!(sparse.light_cluster_hits[1] > 0);
        assert_eq!(sparse.light_cluster_hits[2], 0);

        // 3. 70 overlapping point lights at the same view-space position -> overflow > 0.
        let crowded = vec![pt; 70];
        let sat = compute_cluster_light_stats(&id, &proj, remap, 0.25, 2200.0, &crowded);
        assert!(sat.peak_lights_per_cluster >= 70);
        assert!(sat.overflow_clusters > 0);
        assert!(sat.dropped_assignments >= 7 * sat.overflow_clusters);
        assert!(sat.total_assignments >= CLUSTER_MAX_LIGHTS * sat.overflow_clusters);
    }

    #[test]
    fn reverse_z_proj_matrix_maps_near_to_one_far_to_zero_with_distant_separation() {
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
        let z990 = ndc_z(990.0);
        let z992 = ndc_z(992.0);
        assert!(z990 > z992);
        assert!((z990 - z992) > 1e-6);
    }

    #[test]
    fn all_composed_wgsl_modules_compile_without_errors() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Ok(adapter) = crate::block_on::block_on(
            instance.request_adapter(&wgpu::RequestAdapterOptions::default()),
        ) else {
            return;
        };
        let Ok((device, _queue)) =
            crate::block_on::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
        else {
            return;
        };
        let modules: [(&str, String); 20] = [
            ("scene_3d", scene_3d_wgsl()),
            ("prepass", prepass_wgsl()),
            ("depth_resolve", depth_resolve_wgsl().to_string()),
            ("depth_hiz", depth_hiz_wgsl().to_string()),
            ("depth_hiz_mip", depth_hiz_mip_wgsl().to_string()),
            ("ssr", ssr_wgsl()),
            ("ssr_composite", ssr_composite_wgsl()),
            ("gtao", gtao_wgsl()),
            ("gtao_blur", gtao_blur_wgsl().to_string()),
            ("bloom_downsample", bloom_downsample_wgsl().to_string()),
            ("bloom_upsample", bloom_upsample_wgsl().to_string()),
            ("resolve_post", resolve_post_wgsl()),
            ("fxaa", fxaa_wgsl().to_string()),
            ("shadow_depth", shadow_depth_wgsl().to_string()),
            ("spot_atlas_preview", spot_atlas_preview_wgsl().to_string()),
            ("light_cull", light_cull_wgsl()),
            ("ui_2d", ui_2d_wgsl()),
            ("clear", clear_wgsl().to_string()),
            ("resolve_blit", resolve_blit_wgsl()),
            ("overlay", overlay_wgsl().to_string()),
        ];
        for (name, src) in modules {
            let guard = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(name),
                source: wgpu::ShaderSource::Wgsl(src.as_str().into()),
            });
            let info = crate::block_on::block_on(module.get_compilation_info());
            let err = crate::block_on::block_on(guard.pop());
            if err.is_some() || !info.messages.is_empty() {
                panic!(
                    "shader {name} failed: err={err:?}, messages={:?}",
                    info.messages
                );
            }
        }
    }

    #[test]
    fn packed_material_early_alpha_mode_and_may_discard_respect_combiners() {
        let base_state = || {
            let mut st = Draw3DState {
                has_normal: true,
                lighting_enable: true,
                ..Draw3DState::default()
            };
            st.stages[0].color_op = 4; // MODULATE
            st.stages[0].alpha_op = 4; // MODULATE (tex0 * diffuse)
            st.stages[0].alpha_arg1 = 2; // TEXTURE
            st.stages[0].alpha_arg2 = 0; // DIFFUSE
            st.stages[1].color_op = 1; // DISABLE
            st
        };

        // 1. Opaque draw: early_alpha_mode = 0, may_discard = false (TBDR HSR/Early-Z enabled).
        let st_opaque = base_state();
        let pm_opaque =
            PackedMaterialUniforms::from_draw_3d(&st_opaque, true, false, false, false, 0);
        assert_eq!((pm_opaque.words[42] >> 16) & 0x3, 0);
        assert!(!pm_opaque.may_discard());

        // 2. Alpha-test GREATER cutout (non-A2C): early_alpha_mode = 1, may_discard = true.
        let mut st_cutout = base_state();
        st_cutout.alpha_test_enable = true;
        st_cutout.alpha_func = crate::CompareFunc::Greater;
        st_cutout.alpha_ref = 16;
        let pm_cut = PackedMaterialUniforms::from_draw_3d(&st_cutout, true, false, false, false, 0);
        assert_eq!((pm_cut.words[42] >> 16) & 0x3, 1);
        assert!(pm_cut.may_discard());

        // 3. Same cutout under MSAA A2C: early_alpha_mode = 0 (never discards under A2C).
        let pm_a2c = PackedMaterialUniforms::from_draw_3d(&st_cutout, true, false, false, true, 0);
        assert_eq!((pm_a2c.words[42] >> 16) & 0x3, 0);

        // 4. Lit non-Z-write SrcAlpha/InvSrcAlpha (e.g. windscreen glass.txr): mode 2, may_discard = true.
        let mut st_glass = base_state();
        st_glass.alpha_blend_enable = true;
        st_glass.src_blend = BlendFactor::SrcAlpha;
        st_glass.dst_blend = BlendFactor::InvSrcAlpha;
        st_glass.z_write_enable = false;
        let pm_glass =
            PackedMaterialUniforms::from_draw_3d(&st_glass, true, false, false, false, 0);
        assert_eq!((pm_glass.words[42] >> 16) & 0x3, 2);
        assert!(pm_glass.may_discard());

        // 5. Unlit SrcAlpha/InvSrcAlpha (rain/spray): mode 0, may_discard = false (keeps Early-Z).
        let mut st_unlit_fx = st_glass.clone();
        st_unlit_fx.lighting_enable = false;
        let pm_fx =
            PackedMaterialUniforms::from_draw_3d(&st_unlit_fx, true, false, false, false, 0);
        assert_eq!((pm_fx.words[42] >> 16) & 0x3, 0);
        assert!(!pm_fx.may_discard());

        // 6. COMPLEMENT texture alpha (0x12) must NOT trigger early_alpha_mode.
        let mut st_comp = st_glass.clone();
        st_comp.stages[0].alpha_arg1 = 0x12; // TEXTURE | COMPLEMENT
        let pm_comp = PackedMaterialUniforms::from_draw_3d(&st_comp, true, false, false, false, 0);
        assert_eq!((pm_comp.words[42] >> 16) & 0x3, 0);
        assert!(!pm_comp.may_discard());

        // 7. Non-bounding Stage 1 alpha op (ADD = 7) must reject early_alpha_mode.
        let mut st_s1_add = st_glass;
        st_s1_add.stages[1].color_op = 4;
        st_s1_add.stages[1].alpha_op = 7; // ADD
        let pm_s1 = PackedMaterialUniforms::from_draw_3d(&st_s1_add, true, true, false, false, 0);
        assert_eq!((pm_s1.words[42] >> 16) & 0x3, 0);
        assert!(!pm_s1.may_discard());
    }
}
