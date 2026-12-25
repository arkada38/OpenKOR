//! Shared glTF 2.0 PBR texture upload, channel swizzling, alpha mode, vertex-color baking,
//! and column-major 4×4 matrix helpers reused by both [`crate::cabin_3d::Cabin3dBank`] and
//! [`crate::vehicle_3d::Vehicle3dBank`].

use std::collections::BTreeMap;

use openkor_formats::gltf::{GltfAlphaMode, GltfMaterial, GltfScene, mat4_det3};

use crate::engine::RenderEngine;
use crate::pixels::{linear_to_srgb_f32, srgb_to_linear_f32};
use crate::types::{
    BlendFactor, CompareFunc, Draw3DState, PBR_MAP_EMISSIVE, PBR_MAP_METALLIC, PBR_MAP_NORMAL,
    PBR_MAP_ROUGHNESS, PbrTextureMaps, Rgba8MipLevel, TextureColorSpace, TextureId,
};

/// Uploaded GPU material corresponding to one glTF material entry.
#[derive(Debug, Clone, Copy)]
pub struct GpuGltfMaterial {
    pub base_color_factor: [f32; 4],
    pub base_color_tex: TextureId,
    pub pbr_maps: PbrTextureMaps,
    pub alpha_mode: GltfAlphaMode,
    pub double_sided: bool,
    pub is_paint_target: bool,
    pub emissive_factor: [f32; 3],
}

/// Deduplicating per-scene texture cache used while uploading a glTF asset's materials.
#[derive(Default)]
pub struct GltfTexCache {
    base_and_normal: BTreeMap<(usize, u8), TextureId>,
    rm_swizzled: BTreeMap<(usize, u8, u8), TextureId>,
    rm_solid: BTreeMap<(u8, u8), TextureId>,
    emissive_tinted: BTreeMap<(usize, [u8; 3]), TextureId>,
    emissive_solid: BTreeMap<[u8; 3], TextureId>,
}

/// Uploads a 1×1 opaque white sRGB fallback texture so untextured glTF materials remain PBR-eligible.
pub fn upload_white_fallback_tex(engine: &mut RenderEngine) -> Result<TextureId, String> {
    engine
        .upload_rgba8_mips_with_space(
            TextureId::INVALID,
            &[Rgba8MipLevel {
                width: 1,
                height: 1,
                data: &[255, 255, 255, 255],
            }],
            false,
            false,
            TextureColorSpace::Srgb,
        )
        .map_err(|e| format!("white fallback texture upload failed: {e}"))
}

/// Uploads albedo, normal, swizzled roughness/metallic, and emissive maps for one [`GltfMaterial`].
#[allow(clippy::too_many_arguments)]
pub fn upload_gltf_material(
    engine: &mut RenderEngine,
    scene: &GltfScene,
    mat: &GltfMaterial,
    white_tex: TextureId,
    loose_paint_tex: Option<TextureId>,
    paint_material_name: &str,
    tex_cache: &mut GltfTexCache,
    owned_textures: &mut Vec<TextureId>,
) -> Result<GpuGltfMaterial, String> {
    let is_paint_target = !paint_material_name.is_empty()
        && mat
            .name
            .to_ascii_lowercase()
            .contains(&paint_material_name.to_ascii_lowercase());

    // 1. Albedo (sRGB; always bound to `white_tex` when untextured so `pbr_eligible` stays true).
    let base_color_tex = if is_paint_target && let Some(ptex) = loose_paint_tex {
        ptex
    } else if let Some(tex_idx) = mat.base_color_texture {
        let kind = if matches!(mat.alpha_mode, GltfAlphaMode::Opaque) {
            0u8
        } else {
            1u8
        };
        if let Some(&cached) = tex_cache.base_and_normal.get(&(tex_idx, kind)) {
            cached
        } else {
            let t = &scene.textures[tex_idx];
            let has_ck = matches!(mat.alpha_mode, GltfAlphaMode::Mask { .. });
            let gen_mips = matches!(mat.alpha_mode, GltfAlphaMode::Opaque);
            let tid = engine
                .upload_rgba8_mips_with_space(
                    TextureId::INVALID,
                    &[Rgba8MipLevel {
                        width: t.width,
                        height: t.height,
                        data: &t.rgba,
                    }],
                    has_ck,
                    gen_mips,
                    TextureColorSpace::Srgb,
                )
                .map_err(|e| format!("albedo texture upload failed: {e}"))?;
            owned_textures.push(tid);
            tex_cache.base_and_normal.insert((tex_idx, kind), tid);
            tid
        }
    } else {
        white_tex
    };

    let mut pbr_maps = PbrTextureMaps::default();

    // 2. Tangent-space Normal map (linear).
    if let Some(norm_idx) = mat.normal_texture {
        let tid = if let Some(&cached) = tex_cache.base_and_normal.get(&(norm_idx, 2u8)) {
            cached
        } else {
            let t = &scene.textures[norm_idx];
            let uploaded = engine
                .upload_rgba8_mips_with_space(
                    TextureId::INVALID,
                    &[Rgba8MipLevel {
                        width: t.width,
                        height: t.height,
                        data: &t.rgba,
                    }],
                    false,
                    true,
                    TextureColorSpace::Linear,
                )
                .map_err(|e| format!("normal texture upload failed: {e}"))?;
            owned_textures.push(uploaded);
            tex_cache.base_and_normal.insert((norm_idx, 2u8), uploaded);
            uploaded
        };
        pbr_maps.normal = tid;
        pbr_maps.mask |= PBR_MAP_NORMAL;
    }

    // 3. Roughness / Metallic map: swizzle glTF `(G, B)` -> OpenKOR `(R, G)` linear.
    let r_u8 = (mat.roughness_factor.clamp(0.0, 1.0) * 255.0).round() as u8;
    let m_u8 = (mat.metallic_factor.clamp(0.0, 1.0) * 255.0).round() as u8;
    let rm_tid = if let Some(rm_idx) = mat.metallic_roughness_texture {
        if let Some(&cached) = tex_cache.rm_swizzled.get(&(rm_idx, r_u8, m_u8)) {
            cached
        } else {
            let t = &scene.textures[rm_idx];
            let swizzled =
                swizzle_gltf_metallic_roughness(&t.rgba, mat.roughness_factor, mat.metallic_factor);
            let uploaded = engine
                .upload_rgba8_mips_with_space(
                    TextureId::INVALID,
                    &[Rgba8MipLevel {
                        width: t.width,
                        height: t.height,
                        data: &swizzled,
                    }],
                    false,
                    true,
                    TextureColorSpace::Linear,
                )
                .map_err(|e| format!("metallicRoughness texture upload failed: {e}"))?;
            owned_textures.push(uploaded);
            tex_cache.rm_swizzled.insert((rm_idx, r_u8, m_u8), uploaded);
            uploaded
        }
    } else if let Some(&cached) = tex_cache.rm_solid.get(&(r_u8, m_u8)) {
        cached
    } else {
        let uploaded = engine
            .upload_rgba8_mips_with_space(
                TextureId::INVALID,
                &[Rgba8MipLevel {
                    width: 1,
                    height: 1,
                    data: &[r_u8, m_u8, 0, 255],
                }],
                false,
                false,
                TextureColorSpace::Linear,
            )
            .map_err(|e| format!("1x1 RM texture upload failed: {e}"))?;
        owned_textures.push(uploaded);
        tex_cache.rm_solid.insert((r_u8, m_u8), uploaded);
        uploaded
    };
    pbr_maps.roughness_metallic = rm_tid;
    pbr_maps.mask |= PBR_MAP_ROUGHNESS | PBR_MAP_METALLIC;

    // 4. Emissive map (sRGB) or 1x1 tinted emissive fallback when `emissiveFactor > 0`.
    let has_em_factor = mat.emissive_factor[0] > 1e-4
        || mat.emissive_factor[1] > 1e-4
        || mat.emissive_factor[2] > 1e-4;
    let em_key = [
        (linear_to_srgb_f32(mat.emissive_factor[0].clamp(0.0, 1.0)) * 255.0).round() as u8,
        (linear_to_srgb_f32(mat.emissive_factor[1].clamp(0.0, 1.0)) * 255.0).round() as u8,
        (linear_to_srgb_f32(mat.emissive_factor[2].clamp(0.0, 1.0)) * 255.0).round() as u8,
    ];
    if let Some(em_idx) = mat.emissive_texture {
        let uploaded = if let Some(&cached) = tex_cache.emissive_tinted.get(&(em_idx, em_key)) {
            cached
        } else {
            let t = &scene.textures[em_idx];
            let tinted = tint_srgb_emissive_rgba8(&t.rgba, mat.emissive_factor);
            let tid = engine
                .upload_rgba8_mips_with_space(
                    TextureId::INVALID,
                    &[Rgba8MipLevel {
                        width: t.width,
                        height: t.height,
                        data: &tinted,
                    }],
                    false,
                    true,
                    TextureColorSpace::Srgb,
                )
                .map_err(|e| format!("emissive texture upload failed: {e}"))?;
            owned_textures.push(tid);
            tex_cache.emissive_tinted.insert((em_idx, em_key), tid);
            tid
        };
        pbr_maps.emissive = uploaded;
        pbr_maps.mask |= PBR_MAP_EMISSIVE;
    } else if has_em_factor {
        let uploaded = if let Some(&cached) = tex_cache.emissive_solid.get(&em_key) {
            cached
        } else {
            let px = [em_key[0], em_key[1], em_key[2], 255u8];
            let tid = engine
                .upload_rgba8_mips_with_space(
                    TextureId::INVALID,
                    &[Rgba8MipLevel {
                        width: 1,
                        height: 1,
                        data: &px,
                    }],
                    false,
                    false,
                    TextureColorSpace::Srgb,
                )
                .map_err(|e| format!("1x1 emissive texture upload failed: {e}"))?;
            owned_textures.push(tid);
            tex_cache.emissive_solid.insert(em_key, tid);
            tid
        };
        pbr_maps.emissive = uploaded;
        pbr_maps.mask |= PBR_MAP_EMISSIVE;
    }

    Ok(GpuGltfMaterial {
        base_color_factor: mat.base_color_factor,
        base_color_tex,
        pbr_maps,
        alpha_mode: mat.alpha_mode,
        double_sided: mat.double_sided,
        is_paint_target,
        emissive_factor: mat.emissive_factor,
    })
}

/// Applies glTF `Opaque` / `Mask` / `Blend` state onto a [`Draw3DState`].
pub fn apply_gltf_alpha_mode(st: &mut Draw3DState, mode: GltfAlphaMode) {
    match mode {
        GltfAlphaMode::Opaque => {
            st.alpha_blend_enable = false;
            st.alpha_test_enable = false;
        }
        GltfAlphaMode::Mask { cutoff } => {
            st.alpha_blend_enable = false;
            st.alpha_test_enable = true;
            st.alpha_func = CompareFunc::GreaterEqual;
            st.alpha_ref = (cutoff.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
        GltfAlphaMode::Blend => {
            st.alpha_blend_enable = true;
            st.src_blend = BlendFactor::SrcAlpha;
            st.dst_blend = BlendFactor::InvSrcAlpha;
            st.z_write_enable = false;
        }
    }
}

/// Multiplies sRGB vertex `COLOR_0` bytes by glTF linear `baseColorFactor` into sRGB `RGBA8`.
#[inline]
#[must_use]
pub fn bake_vertex_color_with_base_factor(vcol_srgb: [u8; 4], base_linear: [f32; 4]) -> [u8; 4] {
    let mut out = [255u8; 4];
    for c in 0..3 {
        let vl = srgb_to_linear_f32(f32::from(vcol_srgb[c]) / 255.0);
        let prod = (vl * base_linear[c].clamp(0.0, 1.0)).clamp(0.0, 1.0);
        out[c] = (linear_to_srgb_f32(prod) * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    let alpha =
        ((f32::from(vcol_srgb[3]) / 255.0) * base_linear[3].clamp(0.0, 1.0)).clamp(0.0, 1.0);
    out[3] = (alpha * 255.0).round().clamp(0.0, 255.0) as u8;
    out
}

/// Swizzles glTF `metallicRoughnessTexture` `(G = roughness, B = metallic)` into OpenKOR linear
/// `RGBA8` `(R = roughness * roughness_factor, G = metallic * metallic_factor, B = 0, A = 255)`.
#[must_use]
pub fn swizzle_gltf_metallic_roughness(
    gltf_rgba: &[u8],
    roughness_factor: f32,
    metallic_factor: f32,
) -> Vec<u8> {
    let rf = roughness_factor.clamp(0.0, 1.0);
    let mf = metallic_factor.clamp(0.0, 1.0);
    let mut out = vec![0u8; gltf_rgba.len()];
    for (src, dst) in gltf_rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<4>().0.iter_mut())
    {
        let rough = ((f32::from(src[1]) / 255.0) * rf * 255.0).round() as u8;
        let metal = ((f32::from(src[2]) / 255.0) * mf * 255.0).round() as u8;
        dst[0] = rough;
        dst[1] = metal;
        dst[2] = 0;
        dst[3] = 255;
    }
    out
}

#[must_use]
pub fn tint_srgb_emissive_rgba8(rgba: &[u8], factor: [f32; 3]) -> Vec<u8> {
    if (factor[0] - 1.0).abs() < 1e-4
        && (factor[1] - 1.0).abs() < 1e-4
        && (factor[2] - 1.0).abs() < 1e-4
    {
        return rgba.to_vec();
    }
    let f = [
        factor[0].clamp(0.0, 1.0),
        factor[1].clamp(0.0, 1.0),
        factor[2].clamp(0.0, 1.0),
    ];
    let mut out = vec![0u8; rgba.len()];
    for (src, dst) in rgba
        .as_chunks::<4>()
        .0
        .iter()
        .zip(out.as_chunks_mut::<4>().0.iter_mut())
    {
        for c in 0..3 {
            let lin = srgb_to_linear_f32(f32::from(src[c]) / 255.0) * f[c];
            dst[c] = (linear_to_srgb_f32(lin.clamp(0.0, 1.0)) * 255.0).round() as u8;
        }
        dst[3] = src[3];
    }
    out
}

#[inline]
#[must_use]
pub fn mat4_has_non_uniform_scale(m: &[f32; 16]) -> bool {
    let l0 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
    let l1 = m[4] * m[4] + m[5] * m[5] + m[6] * m[6];
    let l2 = m[8] * m[8] + m[9] * m[9] + m[10] * m[10];
    let max_l = l0.max(l1).max(l2);
    let min_l = l0.min(l1).min(l2);
    (max_l - min_l).abs() > 1e-3 * max_l.max(1.0)
}

/// Computes the cofactor matrix (`det(M) * (M^-1)^T`) of the upper 3×3 of column-major `m`,
/// flipped by `sign(det)` so normals keep outward orientation even under `det < 0` reflection.
#[must_use]
pub fn mat3_cofactor_from_col4(m: &[f32; 16]) -> [f32; 9] {
    let a00 = m[0];
    let a10 = m[1];
    let a20 = m[2];
    let a01 = m[4];
    let a11 = m[5];
    let a21 = m[6];
    let a02 = m[8];
    let a12 = m[9];
    let a22 = m[10];
    let sign = if mat4_det3(m) < 0.0 { -1.0 } else { 1.0 };
    [
        sign * (a11 * a22 - a12 * a21),
        sign * (a02 * a21 - a01 * a22),
        sign * (a01 * a12 - a02 * a11),
        sign * (a12 * a20 - a10 * a22),
        sign * (a00 * a22 - a02 * a20),
        sign * (a02 * a10 - a00 * a12),
        sign * (a10 * a21 - a11 * a20),
        sign * (a01 * a20 - a00 * a21),
        sign * (a00 * a11 - a01 * a10),
    ]
}

#[inline]
#[must_use]
pub fn transform_point_col4(m: &[f32; 16], p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ]
}

#[inline]
#[must_use]
pub fn transform_vec3_col3(m: &[f32; 9], v: [f32; 3]) -> [f32; 3] {
    [
        m[0] * v[0] + m[3] * v[1] + m[6] * v[2],
        m[1] * v[0] + m[4] * v[1] + m[7] * v[2],
        m[2] * v[0] + m[5] * v[1] + m[8] * v[2],
    ]
}

#[inline]
#[must_use]
pub fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if len > 1e-6 {
        [v[0] / len, v[1] / len, v[2] / len]
    } else {
        [0.0, 0.0, 1.0]
    }
}
