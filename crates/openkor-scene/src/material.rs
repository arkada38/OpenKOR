//! Headless D3D7-parity material, 2-stage combiner, planar road reflection, and
//! per-vertex UV / alpha evaluators (`Material_Select` & `Material_SetStages` in
//! `src/engine/renderer.cpp:947-955, 2432-2465, 2691-2862, 4697-4816`;
//! `Mesh_TexCoords` in `src/engine/scene.cpp:4017-4231`).

use std::borrow::Cow;

use openkor_formats::plm::Palette256;
use openkor_formats::scene_res::MaterialSpec;
use openkor_formats::txr::TxrPixelFormat;
use openkor_math::{Mat3x4, Vec3, safe_acos};

use crate::graph::SceneMaterial;
use crate::ids::ClusterId;
use crate::overrides::LayeredOverrides;
use crate::visibility::RoomEnvMap;

const MAX_MATERIAL_CHAIN_HOPS: usize = 16;

// Exact retail IEEE-754 constants (`renderer.cpp:4697-4700`, `scene.cpp:4017-4035`).
const MT_INV_255_F32: f32 = f32::from_bits(0x3b80_8081);
const MT_ALPHA_SNAP_99: f64 = f64::from_bits(0x3fef_ae14_7ae1_47ae);
const MT_INV_256: f64 = f64::from_bits(0x3f70_0000_0000_0000);

const TC_WAVE_RATE: f64 = f64::from_bits(0x4012_0000_0000_0000);
const TC_EPS_1E5: f64 = f64::from_bits(0x3ee4_f8b5_88e3_68f1);
const TC_HALF: f64 = f64::from_bits(0x3fe0_0000_0000_0000);
const TC_TWO_OVER_PI: f64 = f64::from_bits(0x3fe4_5f30_739e_4f68);
const TC_TWO_PI: f64 = f64::from_bits(0x4019_21fb_4d12_d84a);
const TC_HALF_OVER_PI: f64 = f64::from_bits(0x3fc4_5f30_739e_4f68);
const TC_INV_7_F32: f32 = f32::from_bits(0x3e12_4925);
const TC_QUARTER_F32: f32 = f32::from_bits(0x3e80_0000);
const TC_FLAT_V_BIAS: f64 = f64::from_bits(0x3fe3_3333_3333_3333);
const TC_WAVE_KX: f64 = f64::from_bits(0x4004_1b2f_70db_e03c);
const TC_WAVE_KY: f64 = f64::from_bits(0x4001_97c9_82c0_6433);
const TC_WAVE_KSUM: f64 = f64::from_bits(0x3fee_28c7_2949_d058);
const TC_WAVE_KDIFF: f64 = f64::from_bits(0x3ff4_1b2f_70db_e03c);
const TC_WAVE_AMP_ENV: f64 = f64::from_bits(0x3f54_7ae1_47ae_147b);
const TC_WAVE_AMP_STD: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b);

/// Direct3D 7 `D3DTEXTUREOP` discriminants matching `openkor-render`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SceneStageOp {
    Disable = 1,
    SelectArg1 = 2,
    SelectArg2 = 3,
    Modulate = 4,
    BlendTextureAlpha = 13,
    BlendFactorAlpha = 14,
    BlendCurrentAlpha = 16,
}

/// Direct3D 7 `D3DTEXTUREADDRESS` discriminants matching `openkor-render`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SceneAddressMode {
    Wrap = 1,
    Clamp = 3,
}

/// Direct3D 7 texture filter discriminants matching `openkor-render`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SceneFilterMode {
    Nearest = 1,
    Linear = 2,
}

/// Direct3D 7 `D3DCMPFUNC` depth/alpha comparison discriminants matching `openkor-render`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SceneCompareFunc {
    LessEqual = 4,
    Always = 8,
}

/// Direct3D 7 `D3DCULL` discriminants matching `openkor-render` (`1=None, 2=Cw, 3=Ccw`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SceneCullMode {
    None = 1,
    Cw = 2,
    Ccw = 3,
}

/// Source texture reference bound to a compiled texture stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StageTextureSource {
    None,
    /// `TEXTUREFILES[tex_idx]` of the active cluster.
    ClusterTexture {
        tex_idx: usize,
        color_key: Option<u16>,
    },
    /// Room projected environment lightmap (`RoomEnvMap`).
    RoomEnvLightmap {
        cluster: ClusterId,
        material_idx: usize,
    },
}

/// Metadata known about a cluster texture slot when compiling material stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureSlotMeta {
    pub format: TxrPixelFormat,
    pub mip_count: u32,
    pub force_clamp: bool,
}

impl Default for TextureSlotMeta {
    fn default() -> Self {
        Self {
            format: TxrPixelFormat::Rgb565,
            mip_count: 1,
            force_clamp: false,
        }
    }
}

/// Compiled Direct3D 7 texture stage state (`Stage 0` or `Stage 1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompiledStageState {
    pub source: StageTextureSource,
    pub material_idx: Option<usize>,
    pub coord_index: usize,
    pub color_op: SceneStageOp,
    pub color_arg1: u32,
    pub color_arg2: u32,
    pub alpha_op: SceneStageOp,
    pub alpha_arg1: u32,
    pub alpha_arg2: u32,
    pub address_mode_u: SceneAddressMode,
    pub address_mode_v: SceneAddressMode,
    pub filter: SceneFilterMode,
    pub mipmap_enable: bool,
    pub planar_refl_active: bool,
    pub planar_refl_scale: [f32; 2],
    /// Local `bumpcoord` (`0x80000`) -> `wave` (`0x100000`) fallback (`scene.cpp:4227-4228`).
    pub force_wave_uv: bool,
}

impl Default for CompiledStageState {
    fn default() -> Self {
        Self {
            source: StageTextureSource::None,
            material_idx: None,
            coord_index: 0,
            color_op: SceneStageOp::Disable,
            color_arg1: 2,
            color_arg2: 0,
            alpha_op: SceneStageOp::Disable,
            alpha_arg1: 2,
            alpha_arg2: 0,
            address_mode_u: SceneAddressMode::Wrap,
            address_mode_v: SceneAddressMode::Wrap,
            filter: SceneFilterMode::Linear,
            mipmap_enable: false,
            planar_refl_active: false,
            planar_refl_scale: [1.0, 1.0],
            force_wave_uv: false,
        }
    }
}

/// Hardware capability configuration for `compile_material_state` (defaults match `openkor-render`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaterialCaps {
    pub multi_texture: bool,
    pub blend_factor_alpha: bool,
    pub select_arg2: bool,
    pub colorkey_linear_filter: bool,
    pub mipmaps_enabled: bool,
    pub quality_level: usize,
}

impl Default for MaterialCaps {
    fn default() -> Self {
        Self {
            multi_texture: true,
            blend_factor_alpha: true,
            select_arg2: true,
            colorkey_linear_filter: true,
            mipmaps_enabled: true,
            quality_level: 0,
        }
    }
}

/// Complete headless material & render state produced by [`compile_material_state`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompiledMaterialState {
    pub resolved_material_idx: usize,
    pub diffuse: [f32; 4],
    pub ambient: [f32; 4],
    pub specular: [f32; 4],
    pub power: f32,
    pub lighting_enable: bool,
    pub color_vertex: bool,
    pub alpha_blend_enable: bool,
    pub fog_enable: bool,
    pub z_enable: bool,
    pub z_write_enable: bool,
    pub z_func: SceneCompareFunc,
    pub texture_factor: u32,
    pub stages: [CompiledStageState; 2],
}

fn get_spec_with_overrides<'a>(
    materials: &'a [SceneMaterial],
    cluster_id: Option<ClusterId>,
    idx: usize,
    override_idx: usize,
    override_spec: Option<&'a MaterialSpec>,
    overrides: LayeredOverrides<'_>,
) -> Option<Cow<'a, MaterialSpec>> {
    if idx == override_idx
        && let Some(ov) = override_spec
    {
        return Some(Cow::Borrowed(ov));
    }
    let base = &materials.get(idx)?.spec;
    if let Some(cid) = cluster_id
        && let Some(mat_ov) = overrides.material(cid, idx)
    {
        return Some(Cow::Owned(mat_ov.apply_to(base)));
    }
    Some(Cow::Borrowed(base))
}

fn resolve_quality_material_opt<'a>(
    materials: &'a [SceneMaterial],
    cluster_id: Option<ClusterId>,
    start_idx: usize,
    quality_level: usize,
    override_spec: Option<&'a MaterialSpec>,
    overrides: LayeredOverrides<'_>,
) -> Option<(usize, Cow<'a, MaterialSpec>)> {
    let mut idx = start_idx;
    let mut cur = get_spec_with_overrides(
        materials,
        cluster_id,
        idx,
        start_idx,
        override_spec,
        overrides,
    )?;
    let max_steps = quality_level.min(MAX_MATERIAL_CHAIN_HOPS);
    for _ in 0..max_steps {
        if cur.par_idx < 0 {
            break;
        }
        let next = cur.par_idx as usize;
        let Some(spec) = get_spec_with_overrides(
            materials,
            cluster_id,
            next,
            start_idx,
            override_spec,
            overrides,
        ) else {
            break;
        };
        idx = next;
        cur = spec;
    }
    Some((idx, cur))
}

/// Resolves `par_idx` quality fallback chain (`Material_Select`, `renderer.cpp:4718-4719`).
#[must_use]
pub fn resolve_quality_material(
    materials: &[SceneMaterial],
    start_idx: usize,
    quality_level: usize,
) -> Option<(usize, &MaterialSpec)> {
    let mut idx = start_idx;
    let mut cur = &materials.get(idx)?.spec;
    let max_steps = quality_level.min(MAX_MATERIAL_CHAIN_HOPS);
    for _ in 0..max_steps {
        if cur.par_idx < 0 {
            break;
        }
        let next = cur.par_idx as usize;
        let Some(m) = materials.get(next) else {
            break;
        };
        idx = next;
        cur = &m.spec;
    }
    Some((idx, cur))
}

/// Compiles a cluster material into a headless 2-stage D3D7 state matching
/// `Material_Select` + `Material_SetStages` (`renderer.cpp:2691-2862, 4713-4816`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn compile_material_state<F>(
    materials: &[SceneMaterial],
    material_idx: usize,
    lit: bool,
    color_mode: i32,
    lod_alpha: u8,
    noz_group_override: bool,
    fog_active: bool,
    room_env: Option<RoomEnvMap>,
    palette: &Palette256,
    caps: MaterialCaps,
    tex_meta: F,
) -> Option<CompiledMaterialState>
where
    F: FnMut(usize) -> TextureSlotMeta,
{
    compile_material_state_with_override(
        materials,
        material_idx,
        None,
        lit,
        color_mode,
        lod_alpha,
        noz_group_override,
        fog_active,
        room_env,
        palette,
        caps,
        tex_meta,
    )
}

/// Zero-allocation variant of [`compile_material_state`] substituting `override_spec` at
/// `material_idx` (used by `Effect_Draw*` / `Fx_GlareDraw` without cloning `materials`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn compile_material_state_with_override<F>(
    materials: &[SceneMaterial],
    material_idx: usize,
    override_spec: Option<&MaterialSpec>,
    lit: bool,
    color_mode: i32,
    lod_alpha: u8,
    noz_group_override: bool,
    fog_active: bool,
    room_env: Option<RoomEnvMap>,
    palette: &Palette256,
    caps: MaterialCaps,
    tex_meta: F,
) -> Option<CompiledMaterialState>
where
    F: FnMut(usize) -> TextureSlotMeta,
{
    compile_material_state_with_overrides(
        materials,
        None,
        material_idx,
        override_spec,
        LayeredOverrides::empty(),
        lit,
        color_mode,
        lod_alpha,
        noz_group_override,
        fog_active,
        room_env,
        palette,
        caps,
        tex_meta,
    )
}

/// Like [`compile_material_state_with_override`], additionally consulting read-only
/// [`LayeredOverrides`] across `par_idx` quality chains and both stage-0 / stage-1 (`att_idx`)
/// material links (e.g. wet-road `mat_refl_road` and `road_materials` color-4 overrides).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn compile_material_state_with_overrides<F>(
    materials: &[SceneMaterial],
    cluster_id: Option<ClusterId>,
    material_idx: usize,
    override_spec: Option<&MaterialSpec>,
    overrides: LayeredOverrides<'_>,
    lit: bool,
    color_mode: i32,
    lod_alpha: u8,
    noz_group_override: bool,
    fog_active: bool,
    room_env: Option<RoomEnvMap>,
    palette: &Palette256,
    caps: MaterialCaps,
    mut tex_meta: F,
) -> Option<CompiledMaterialState>
where
    F: FnMut(usize) -> TextureSlotMeta,
{
    let (resolved_idx, m) = resolve_quality_material_opt(
        materials,
        cluster_id,
        material_idx,
        caps.quality_level,
        override_spec,
        overrides,
    )?;
    let rgb = palette.rgb[(m.color & 255) as usize];

    let mut a = (1.0 - f64::from(m.alpha)) * f64::from(lod_alpha) * f64::from(MT_INV_255_F32);
    if a > MT_ALPHA_SNAP_99 {
        a = 1.0;
    }

    let (r, g, b, al) = if (m.flags & 1) != 0 {
        if (color_mode == 0 && (m.flags & 0x1000) != 0) || !(0..=3).contains(&color_mode) {
            if color_mode == 0 {
                (
                    (f64::from(rgb[0]) * MT_INV_256) as f32,
                    (f64::from(rgb[1]) * MT_INV_256) as f32,
                    (f64::from(rgb[2]) * MT_INV_256) as f32,
                    a as f32,
                )
            } else {
                (0.0, 0.0, 0.0, 0.0)
            }
        } else {
            (
                if color_mode == 0 || color_mode == 1 {
                    1.0
                } else {
                    0.0
                },
                if color_mode == 0 || color_mode == 2 {
                    1.0
                } else {
                    0.0
                },
                if color_mode == 0 || color_mode == 3 {
                    1.0
                } else {
                    0.0
                },
                a as f32,
            )
        }
    } else {
        (
            (f64::from(rgb[0]) * MT_INV_256) as f32,
            (f64::from(rgb[1]) * MT_INV_256) as f32,
            (f64::from(rgb[2]) * MT_INV_256) as f32,
            a as f32,
        )
    };

    let mut stages = [CompiledStageState::default(); 2];
    let mut texture_factor = 0xFFFF_FFFFu32;
    let mut stage_needs_blend = false;
    let mut alphamirr_active = false;

    // Skip unsupported `bumpcoord` (`0x80000`) / `V8U8` links and track local `wave` propagation (`scene.cpp:4227-4228`, `framework.cpp:7387-7388`).
    if let Some((st0_idx, st0_spec, st0_wave)) = skip_bumpcoord_links(
        materials,
        cluster_id,
        resolved_idx,
        material_idx,
        override_spec,
        overrides,
        &mut tex_meta,
    ) && (st0_spec.flags & 1) != 0
        && st0_spec.tex_idx >= 0
    {
        let tex0_idx = st0_spec.tex_idx as usize;
        let meta0 = tex_meta(tex0_idx);
        let ckey0 =
            ((st0_spec.flags & 2) != 0).then(|| palette.rgb565_at((st0_spec.color & 255) as u8));
        if meta0.format.has_alpha_channel() && (st0_spec.flags & 0x4000) == 0 {
            stage_needs_blend = true;
        }
        if (st0_spec.flags & 0x2000) != 0 {
            let tf = (f64::from(st0_spec.reflect) * 255.0) as i32 as u32;
            texture_factor = (tf & 0xFF) << 24;
        }
        let (alpha_op, alpha_arg1, alpha_arg2) = if (st0_spec.flags & 0x4000) != 0 {
            if caps.multi_texture && caps.blend_factor_alpha {
                alphamirr_active = true;
                (SceneStageOp::SelectArg1, 2, 0)
            } else {
                (SceneStageOp::Modulate, 2, 0)
            }
        } else if (st0_spec.flags & 2) != 0 {
            (SceneStageOp::SelectArg1, 2, 0)
        } else {
            (SceneStageOp::Modulate, 2, 0)
        };

        let planar_refl = (st0_spec.flags & 0x2800) == 0x2800
            && st0_spec.env_kind == 0
            && !st0_wave
            && (st0_spec.flags & 0x10_0000) == 0;

        stages[0] = CompiledStageState {
            source: StageTextureSource::ClusterTexture {
                tex_idx: tex0_idx,
                color_key: ckey0,
            },
            material_idx: Some(st0_idx),
            coord_index: if caps.multi_texture {
                st0_spec.coord_idx.max(0) as usize
            } else {
                0
            },
            color_op: SceneStageOp::Modulate,
            color_arg1: 2,
            color_arg2: 0,
            alpha_op,
            alpha_arg1,
            alpha_arg2,
            // Deviation DEV-010: honor per-axis `notileu` (`0x8000`) and `notilev` (`0x1_0000`)
            // in addition to combined `notile` (`0x200`).
            address_mode_u: if !meta0.force_clamp && (st0_spec.flags & (0x200 | 0x8000)) == 0 {
                SceneAddressMode::Wrap
            } else {
                SceneAddressMode::Clamp
            },
            address_mode_v: if !meta0.force_clamp && (st0_spec.flags & (0x200 | 0x1_0000)) == 0 {
                SceneAddressMode::Wrap
            } else {
                SceneAddressMode::Clamp
            },
            filter: if ckey0.is_some() && !caps.colorkey_linear_filter {
                SceneFilterMode::Nearest
            } else {
                SceneFilterMode::Linear
            },
            mipmap_enable: caps.mipmaps_enabled && meta0.mip_count > 1,
            planar_refl_active: planar_refl,
            planar_refl_scale: [st0_spec.scale_u, st0_spec.scale_v],
            force_wave_uv: st0_wave,
        };

        // Stage 1 via `att_idx` (`Material_SetStages`, `renderer.cpp:2850-2858`).
        let allow_next = (st0_spec.flags & 0x4000) == 0 || caps.blend_factor_alpha;
        if caps.multi_texture
            && allow_next
            && st0_spec.att_idx >= 0
            && (st0_spec.flags & 0x2_0000) == 0
            && let Some((st1_idx, st1_spec, st1_from_bump)) = skip_bumpcoord_links(
                materials,
                cluster_id,
                st0_spec.att_idx as usize,
                material_idx,
                override_spec,
                overrides,
                &mut tex_meta,
            )
            && (st1_spec.flags & 1) != 0
            && st1_spec.tex_idx >= 0
        {
            let tex1_idx = st1_spec.tex_idx as usize;
            let meta1 = tex_meta(tex1_idx);
            let ckey1 = ((st1_spec.flags & 2) != 0)
                .then(|| palette.rgb565_at((st1_spec.color & 255) as u8));
            if meta1.format.has_alpha_channel()
                && (st1_spec.flags & 0x4000) == 0
                && !alphamirr_active
            {
                stage_needs_blend = true;
            }
            if (st1_spec.flags & 0x2000) != 0 {
                let tf = (f64::from(st1_spec.reflect) * 255.0) as i32 as u32;
                texture_factor = (tf & 0xFF) << 24;
            }

            let (color_op, alpha_op, alpha_arg1, alpha_arg2) = if (st1_spec.flags & 64) != 0 {
                if meta1.format.has_alpha_channel() {
                    (SceneStageOp::Modulate, SceneStageOp::Modulate, 2, 1)
                } else if caps.select_arg2 {
                    (SceneStageOp::Modulate, SceneStageOp::SelectArg2, 2, 1)
                } else {
                    (SceneStageOp::Modulate, SceneStageOp::SelectArg1, 1, 0)
                }
            } else {
                let mut cop = if alphamirr_active {
                    SceneStageOp::BlendCurrentAlpha
                } else if (st1_spec.flags & 0x2000) == 0 && meta1.format.has_alpha_channel() {
                    SceneStageOp::BlendTextureAlpha
                } else {
                    SceneStageOp::BlendFactorAlpha
                };
                if st1_spec.env_kind == 3 {
                    cop = SceneStageOp::SelectArg1;
                }
                let active_arg = u32::from(!alphamirr_active);
                if caps.select_arg2 {
                    (cop, SceneStageOp::SelectArg2, 2, active_arg)
                } else {
                    (cop, SceneStageOp::SelectArg1, active_arg, 0)
                }
            };

            let force_wave1 = st1_from_bump || (st0_spec.flags & 0x8_0000) != 0;
            let planar_refl1 = (st1_spec.flags & 0x2800) == 0x2800
                && st1_spec.env_kind == 0
                && !force_wave1
                && (st1_spec.flags & 0x10_0000) == 0;

            stages[1] = CompiledStageState {
                source: StageTextureSource::ClusterTexture {
                    tex_idx: tex1_idx,
                    color_key: ckey1,
                },
                material_idx: Some(st1_idx),
                coord_index: st1_spec.coord_idx.max(0) as usize,
                color_op,
                color_arg1: 2,
                color_arg2: 1,
                alpha_op,
                alpha_arg1,
                alpha_arg2,
                // Deviation DEV-010: honor per-axis `notileu` (`0x8000`) and `notilev` (`0x1_0000`).
                address_mode_u: if !meta1.force_clamp && (st1_spec.flags & (0x200 | 0x8000)) == 0 {
                    SceneAddressMode::Wrap
                } else {
                    SceneAddressMode::Clamp
                },
                address_mode_v: if !meta1.force_clamp && (st1_spec.flags & (0x200 | 0x1_0000)) == 0
                {
                    SceneAddressMode::Wrap
                } else {
                    SceneAddressMode::Clamp
                },
                filter: if ckey1.is_some() && !caps.colorkey_linear_filter {
                    SceneFilterMode::Nearest
                } else {
                    SceneFilterMode::Linear
                },
                mipmap_enable: caps.mipmaps_enabled && meta1.mip_count > 1,
                planar_refl_active: planar_refl1,
                planar_refl_scale: [st1_spec.scale_u, st1_spec.scale_v],
                force_wave_uv: force_wave1,
            };
        }
    }

    // Room projected lightmap on stage 1 (`Material_Select`, `renderer.cpp:4764-4783`).
    if lit
        && caps.multi_texture
        && (m.flags & 2) == 0
        && (m.att_idx == -1 || (m.flags & 0x2_0000) != 0)
        && let Some(env) = room_env
    {
        stages[1] = CompiledStageState {
            source: StageTextureSource::RoomEnvLightmap {
                cluster: env.cluster,
                material_idx: env.material_idx,
            },
            material_idx: Some(env.material_idx),
            coord_index: 1,
            color_op: SceneStageOp::Modulate,
            color_arg1: 2,
            color_arg2: 1,
            alpha_op: SceneStageOp::SelectArg1,
            alpha_arg1: 2,
            alpha_arg2: 0,
            address_mode_u: SceneAddressMode::Clamp,
            address_mode_v: SceneAddressMode::Clamp,
            filter: SceneFilterMode::Linear,
            mipmap_enable: false,
            planar_refl_active: false,
            planar_refl_scale: [1.0, 1.0],
            force_wave_uv: false,
        };
    }

    let alpha_blend_enable = (m.flags & 32) != 0 || lod_alpha != 255 || stage_needs_blend;
    let (z_enable, z_write_enable, z_func) = if (m.flags & 128) != 0 {
        // Material `"noz"` (`renderer.cpp:4803-4806`): disables Z-test and Z-write.
        (false, false, SceneCompareFunc::Always)
    } else if noz_group_override {
        // `"noz*"` group (`Obj_DrawTested`, `scene.cpp:639-652`): keeps Z-test on with `Always`, disables Z-write.
        (true, false, SceneCompareFunc::Always)
    } else {
        (true, (m.flags & 0x4_0000) == 0, SceneCompareFunc::LessEqual)
    };

    let diffuse = [r, g, b, al];
    let ambient = if lit { diffuse } else { [0.0; 4] };

    Some(CompiledMaterialState {
        resolved_material_idx: resolved_idx,
        diffuse,
        ambient,
        specular: [m.specular, m.specular, m.specular, 0.0],
        power: m.power as f32,
        lighting_enable: lit,
        color_vertex: !lit,
        alpha_blend_enable,
        fog_enable: fog_active && (m.flags & 0x100) == 0,
        z_enable,
        z_write_enable,
        z_func,
        texture_factor,
        stages,
    })
}

#[allow(clippy::too_many_arguments)]
fn skip_bumpcoord_links<'a, F>(
    materials: &'a [SceneMaterial],
    cluster_id: Option<ClusterId>,
    start_idx: usize,
    override_idx: usize,
    override_spec: Option<&'a MaterialSpec>,
    overrides: LayeredOverrides<'_>,
    tex_meta: &mut F,
) -> Option<(usize, Cow<'a, MaterialSpec>, bool)>
where
    F: FnMut(usize) -> TextureSlotMeta,
{
    let mut idx = start_idx;
    let mut cur = get_spec_with_overrides(
        materials,
        cluster_id,
        idx,
        override_idx,
        override_spec,
        overrides,
    )?;
    let mut skipped_bump = false;
    for _ in 0..MAX_MATERIAL_CHAIN_HOPS {
        let is_v8u8 =
            cur.tex_idx >= 0 && tex_meta(cur.tex_idx as usize).format == TxrPixelFormat::V8U8;
        if (cur.flags & 0x8_0000) == 0 && !is_v8u8 {
            return Some((idx, cur, skipped_bump));
        }
        if cur.att_idx < 0 || (cur.flags & 0x2_0000) != 0 {
            return None;
        }
        skipped_bump = true;
        idx = cur.att_idx as usize;
        cur = get_spec_with_overrides(
            materials,
            cluster_id,
            idx,
            override_idx,
            override_spec,
            overrides,
        )?;
    }
    None
}

/// Evaluates dynamic per-vertex UVs matching `Mesh_TexCoords` (`scene.cpp:4055-4231`).
///
/// `eye_in_model` is `Render_CurrentFrame` (camera origin in the mesh's local space);
/// `mvp_mat` is `mats2240[matIdx]` (used only by `env_kind == 3`).
#[must_use]
pub fn eval_layer_uv(
    mat: &MaterialSpec,
    force_wave_uv: bool,
    frame_time: f64,
    pos: Vec3,
    base_uv: [f32; 2],
    eye_in_model: Vec3,
    mvp_mat: &Mat3x4,
) -> [f32; 2] {
    let flags = if force_wave_uv {
        mat.flags | 0x10_0000
    } else {
        mat.flags
    };
    if (flags & (4 | 8 | 0x800 | 0x10_0000)) == 0 {
        return base_uv;
    }

    let mut sn = 0.0f32;
    let mut cs = 1.0f32;
    if (flags & 8) != 0 {
        let a = f64::from(mat.rot_rate) * frame_time;
        sn = a.sin() as f32;
        cs = a.cos() as f32;
    }
    let (off_u, off_v) = if (flags & 4) != 0 {
        (
            (f64::from(mat.move_u) * frame_time) as f32,
            (f64::from(mat.move_v) * frame_time) as f32,
        )
    } else {
        (0.0, 0.0)
    };
    if (flags & 0x10_0000) != 0 {
        let a = frame_time * TC_WAVE_RATE;
        sn = a.sin() as f32;
        cs = a.cos() as f32;
    }

    let mut u = f64::from(base_uv[0]);
    let mut v = f64::from(base_uv[1]);

    if (flags & 4) != 0 {
        u += f64::from(off_u);
        v += f64::from(off_v);
    }
    if (flags & 8) != 0 {
        let vf = v as f32;
        let du = u - f64::from(mat.rot_point_u);
        let rot_v = f64::from(mat.rot_point_v);
        v = (v - rot_v) * f64::from(cs) - f64::from(sn) * du + rot_v;
        u = (f64::from(vf) - rot_v) * f64::from(sn)
            + f64::from(cs) * du
            + f64::from(mat.rot_point_u);
    }
    if (flags & 0x800) != 0 {
        let mut p = pos;
        if mat.env_kind == 3 {
            p = p.transform_point(mvp_mat);
        } else {
            // Reflection vector against Z-up `(0, 0, 1)`: `P = 2 * (U · nv) * U - nv`.
            let nv = (eye_in_model - pos).normalized();
            let dot = nv.z;
            p = Vec3::new(
                -nv.x,
                -nv.y,
                (2.0 * f64::from(dot) - f64::from(nv.z)) as f32,
            );
            if f64::from(p.z).abs() < TC_EPS_1E5 {
                p.z = 1e-5;
            } else {
                p.z = clamp_unit(p.z);
            }
            p.x = clamp_unit(p.x);
        }

        match mat.env_kind {
            0 => {
                if f64::from(p.z) < TC_EPS_1E5 {
                    p.z = 1e-5;
                }
                let q = f64::from(p.z).abs();
                u = f64::from(mat.scale_u) * f64::from(p.x) * TC_HALF / q + TC_HALF;
                v = f64::from(mat.scale_v) * f64::from(p.y) * TC_HALF / q + TC_HALF;
            }
            1 | 2 => {
                v = if mat.env_kind == 1 {
                    safe_acos(f64::from(p.z)) * TC_TWO_OVER_PI
                } else {
                    1.0 - f64::from(p.z) * 0.5
                };
                let mut a = safe_acos(f64::from(p.x));
                if p.y < 0.0 {
                    a = TC_TWO_PI - a;
                }
                u = a * TC_HALF_OVER_PI;
            }
            3 => {
                u = f64::from(p.x) * f64::from(TC_INV_7_F32) + TC_HALF;
                v = TC_FLAT_V_BIAS - f64::from(p.z) * f64::from(TC_QUARTER_F32);
            }
            _ => {}
        }
    }
    if (flags & 0x10_0000) != 0 {
        let a =
            ((f64::from(pos.x) * TC_WAVE_KX).sin() + (f64::from(pos.y) * TC_WAVE_KY).cos()) as f32;
        let b = ((f64::from(pos.y) + f64::from(pos.x)) * TC_WAVE_KSUM).cos()
            + ((f64::from(pos.x) - f64::from(pos.y)) * TC_WAVE_KDIFF).sin();
        let bf = b as f32;
        let k = if (flags & 0x800) != 0 {
            TC_WAVE_AMP_ENV
        } else {
            TC_WAVE_AMP_STD
        };
        let dv = (b * f64::from(cs) - f64::from(a) * f64::from(sn)) * k;
        let du = (f64::from(a) * f64::from(cs) + f64::from(bf) * f64::from(sn)) * k;
        u += du;
        v += dv;
    }

    [u as f32, v as f32]
}

#[inline]
fn clamp_unit(v: f32) -> f32 {
    v.clamp(-1.0, 1.0)
}

/// Projects `p` into `(x, z)` of `m` (`Points_Project2`, `renderer.cpp:2432-2446`).
#[inline]
#[must_use]
pub fn project_point_xz(p: Vec3, m: &Mat3x4) -> [f32; 2] {
    let x = f64::from(m.m[3]) * f64::from(p.y)
        + f64::from(p.z) * f64::from(m.m[6])
        + f64::from(p.x) * f64::from(m.m[0])
        + f64::from(m.m[9]);
    let z = f64::from(p.z) * f64::from(m.m[8])
        + f64::from(p.x) * f64::from(m.m[2])
        + f64::from(m.m[5]) * f64::from(p.y)
        + f64::from(m.m[11]);
    [x as f32, z as f32]
}

/// Projects `p` through `m` into room environment rectangle `rect` (`Points_TexCoords`, `renderer.cpp:2450-2465`).
#[inline]
#[must_use]
pub fn project_room_env_uv(p: Vec3, m: &Mat3x4, rect: [f32; 4]) -> [f32; 2] {
    let wx = f64::from(m.m[6]) * f64::from(p.z)
        + f64::from(p.x) * f64::from(m.m[0])
        + f64::from(m.m[3]) * f64::from(p.y)
        + f64::from(m.m[9]);
    let wy = f64::from(p.y) * f64::from(m.m[4])
        + f64::from(p.z) * f64::from(m.m[7])
        + f64::from(p.x) * f64::from(m.m[1])
        + f64::from(m.m[10]);
    let u = (wx - f64::from(rect[0])) / (f64::from(rect[2]) - f64::from(rect[0]));
    let v = (wy - f64::from(rect[3])) / (f64::from(rect[1]) - f64::from(rect[3]));
    [u as f32, v as f32]
}

/// Computes packed top-byte alpha `(dot(p, col1(m)) + m[10]) * 255` (`Vertices_Alpha`, `renderer.cpp:947-955`).
#[inline]
#[must_use]
pub fn eval_distance_alpha_byte(p: Vec3, m: &Mat3x4) -> u8 {
    let a = f64::from(p.x) * f64::from(m.m[1])
        + f64::from(p.z) * f64::from(m.m[7])
        + f64::from(m.m[4]) * f64::from(p.y)
        + f64::from(m.m[10]);
    ((a * 255.0) as i32) as u8
}

#[cfg(test)]
mod tests {
    use super::*;
    use openkor_formats::scene_res::parse_material_spec;

    #[test]
    fn material_select_and_stages_match_retail_flags_and_bump_fallback() {
        let pal = Palette256::default_retail();
        let mats = vec![
            // 0: bumpcoord material chaining to 1 -> skips 0 and propagates force_wave_uv to 1!
            SceneMaterial {
                name: "bump0".into(),
                spec: parse_material_spec("tex 1 bumpcoord att 2", false),
            },
            // 1: planar reflection road material (`env 0.5 0.5 reflect 0.4`, flags 0x2800)
            SceneMaterial {
                name: "mat_refl_road".into(),
                spec: parse_material_spec("tex 2 env 0.5 0.5 reflect 0.4", false),
            },
            // 2: plain road with `"ttx"` col 6 and `noz`
            SceneMaterial {
                name: "cutout_noz".into(),
                spec: parse_material_spec("ttx 3 col 6 noz nof", false),
            },
        ];

        // Direct planar reflection (`idx 1`): `planar_refl_active == true`.
        let st_refl = compile_material_state(
            &mats,
            1,
            true,
            0,
            255,
            false,
            true,
            None,
            &pal,
            MaterialCaps::default(),
            |_| TextureSlotMeta::default(),
        )
        .expect("refl");
        assert!(st_refl.stages[0].planar_refl_active);
        assert_eq!(st_refl.stages[0].planar_refl_scale, [0.5, 0.5]);
        assert_eq!(st_refl.texture_factor >> 24, (0.4f64 * 255.0) as u32);

        // Chained from bumpcoord (`idx 0`): skips bump stage to `idx 1`, sets `force_wave_uv`,
        // which suppresses `planar_refl_active` (`!(flags & 0x100000)` parity!).
        let st_bump = compile_material_state(
            &mats,
            0,
            true,
            0,
            255,
            false,
            true,
            None,
            &pal,
            MaterialCaps::default(),
            |_| TextureSlotMeta::default(),
        )
        .expect("bump fallback");
        assert_eq!(st_bump.stages[0].material_idx, Some(1));
        assert!(st_bump.stages[0].force_wave_uv);
        assert!(!st_bump.stages[0].planar_refl_active);

        // `"ttx"` + `noz` + `nof` (`idx 2`) vs `"noz*"` group override.
        let st_noz = compile_material_state(
            &mats,
            2,
            false,
            0,
            255,
            false,
            true,
            None,
            &pal,
            MaterialCaps::default(),
            |_| TextureSlotMeta::default(),
        )
        .expect("noz");
        assert!(!st_noz.z_enable);
        assert!(!st_noz.z_write_enable);
        assert_eq!(st_noz.z_func, SceneCompareFunc::Always);
        assert!(!st_noz.fog_enable);
        assert_eq!(
            st_noz.stages[0].source,
            StageTextureSource::ClusterTexture {
                tex_idx: 2,
                color_key: Some(pal.rgb565_at(5)), // col 6 -> 0-based index 5 (red = 0xF800)
            }
        );

        let st_group_noz = compile_material_state(
            &mats,
            1,
            true,
            0,
            255,
            true,
            true,
            None,
            &pal,
            MaterialCaps::default(),
            |_| TextureSlotMeta::default(),
        )
        .expect("group noz");
        assert!(st_group_noz.z_enable);
        assert!(!st_group_noz.z_write_enable);
        assert_eq!(st_group_noz.z_func, SceneCompareFunc::Always);
    }

    #[test]
    fn uv_evaluators_handle_move_rot_env_modes_and_room_projection_without_nan() {
        let mut spec = parse_material_spec("tex 1 move 2.0 -1.0 RotPoint 0.5 0.5 rot 90", false);
        let uv = eval_layer_uv(
            &spec,
            false,
            1.0,
            Vec3::new(1.0, 2.0, 3.0),
            [0.5, 1.5],
            Vec3::new(0.0, -10.0, 5.0),
            &Mat3x4::IDENTITY,
        );
        assert!(uv[0].is_finite() && uv[1].is_finite());

        // Test all 4 `env_kind` modes (`0..=3`), including coaxial eye (`nv == (0,0,1)`) for `safe_acos`.
        for kind in 0..=3 {
            spec.flags = 1 | 0x800;
            spec.env_kind = kind;
            let euv = eval_layer_uv(
                &spec,
                true,
                0.5,
                Vec3::ZERO,
                [0.0, 0.0],
                Vec3::new(0.0, 0.0, 10.0),
                &Mat3x4::IDENTITY,
            );
            assert!(
                euv[0].is_finite() && euv[1].is_finite(),
                "env_kind {kind} NaN"
            );
        }

        let ruv = project_room_env_uv(
            Vec3::new(15.0, 30.0, 0.0),
            &Mat3x4::IDENTITY,
            [10.0, 40.0, 20.0, 20.0],
        );
        assert!((ruv[0] - 0.5).abs() < 1e-6);
        assert!((ruv[1] - 0.5).abs() < 1e-6);

        // `Vertices_Alpha` dots with column 1 (`m[1], m[4], m[7], m[10]`).
        let m = Mat3x4::from_array([0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0]);
        assert_eq!(
            eval_distance_alpha_byte(Vec3::new(0.5, 0.0, 0.0), &m),
            ((0.5 * 0.5 + 0.25) * 255.0) as u8
        );
    }

    #[test]
    fn v8u8_bump_attachment_skips_to_refl_water_and_room_env_carries_cluster() {
        let mk_mat = |name: &str, spec: &str| SceneMaterial {
            name: name.into(),
            spec: parse_material_spec(spec, false),
        };
        // Retail `ENV/bf.res` sea chain: `mat_sea0` -> `mat_bump_water` (`V8U8`, no `bumpcoord` flag) -> `mat_refl_water`
        let mats = vec![
            mk_mat("mat_refl_water", "tex 1 env 0.07 0.07 notile coord 3"),
            mk_mat("mat_bump_water", "tex 2 coord 2 att 1"),
            mk_mat("mat_sea0", "tex 3 att 2 wave"),
        ];
        let pal = Palette256::default_retail();
        let meta_fn = |tex_idx: usize| match tex_idx {
            0 => TextureSlotMeta {
                format: TxrPixelFormat::Argb4444,
                mip_count: 1,
                force_clamp: true,
            },
            1 => TextureSlotMeta {
                format: TxrPixelFormat::V8U8,
                mip_count: 1,
                force_clamp: false,
            },
            _ => TextureSlotMeta {
                format: TxrPixelFormat::Argb4444,
                mip_count: 1,
                force_clamp: false,
            },
        };
        let compiled = compile_material_state(
            &mats,
            2,
            true,
            0,
            255,
            false,
            true,
            None,
            &pal,
            MaterialCaps::default(),
            meta_fn,
        )
        .expect("mat_sea0");
        assert_eq!(
            compiled.stages[0].source,
            StageTextureSource::ClusterTexture {
                tex_idx: 2,
                color_key: None
            }
        );
        assert_eq!(
            compiled.stages[1].source,
            StageTextureSource::ClusterTexture {
                tex_idx: 0,
                color_key: None
            },
            "V8U8 mat_bump_water must be skipped to bind mat_refl_water on stage 1"
        );
        assert!(compiled.stages[1].force_wave_uv);
        assert_eq!(compiled.stages[1].coord_index, 2);

        // Cross-cluster RoomEnvLightmap preserves owning room ClusterId.
        let room_env = RoomEnvMap {
            cluster: ClusterId(7),
            material_idx: 1,
            bounds: [0.0, 0.0, 100.0, 100.0],
        };
        let lit_base = compile_material_state(
            &[mk_mat("body", "tex 1")],
            0,
            true,
            0,
            255,
            false,
            false,
            Some(room_env),
            &pal,
            MaterialCaps::default(),
            |_| TextureSlotMeta::default(),
        )
        .expect("room env");
        assert_eq!(
            lit_base.stages[1].source,
            StageTextureSource::RoomEnvLightmap {
                cluster: ClusterId(7),
                material_idx: 1
            }
        );

        // Deviation DEV-010: per-axis `notileu` (`0x8000`) and `notilev` (`0x1_0000`).
        let mat_u = compile_material_state(
            &[mk_mat("clamp_u", "tex 1 notileu")],
            0,
            false,
            0,
            255,
            false,
            false,
            None,
            &pal,
            MaterialCaps::default(),
            |_| TextureSlotMeta::default(),
        )
        .expect("clamp_u");
        assert_eq!(mat_u.stages[0].address_mode_u, SceneAddressMode::Clamp);
        assert_eq!(mat_u.stages[0].address_mode_v, SceneAddressMode::Wrap);

        let mat_v = compile_material_state(
            &[mk_mat("clamp_v", "tex 1 notilev")],
            0,
            false,
            0,
            255,
            false,
            false,
            None,
            &pal,
            MaterialCaps::default(),
            |_| TextureSlotMeta::default(),
        )
        .expect("clamp_v");
        assert_eq!(mat_v.stages[0].address_mode_u, SceneAddressMode::Wrap);
        assert_eq!(mat_v.stages[0].address_mode_v, SceneAddressMode::Clamp);
    }

    #[test]
    fn argb8888_matches_argb4444_alpha_blending_and_stage1_combiners_while_xrgb8888_stays_opaque() {
        let mk_mat = |name: &str, spec: &str| SceneMaterial {
            name: name.into(),
            spec: parse_material_spec(spec, false),
        };
        let pal = Palette256::default_retail();
        let mats = vec![
            mk_mat("base_st0", "tex 1"),
            mk_mat("base_xrgb_ckey", "ttx 1 col 4"),
        ];
        let att_blend_mats = vec![
            mk_mat("road", "tex 1 att 2"),
            mk_mat("overlay_alpha", "tex 2"),
        ];

        let compile =
            |list: &[SceneMaterial], idx: usize, fmt0: TxrPixelFormat, fmt1: TxrPixelFormat| {
                compile_material_state(
                    list,
                    idx,
                    false,
                    0,
                    255,
                    false,
                    false,
                    None,
                    &pal,
                    MaterialCaps::default(),
                    |tidx| TextureSlotMeta {
                        format: if tidx == 0 { fmt0 } else { fmt1 },
                        mip_count: 1,
                        force_clamp: false,
                    },
                )
                .expect("compile material")
            };

        // Stage-0 Argb8888 enables alpha blending identically to Argb4444; Xrgb8888 remains opaque.
        let s0_4444 = compile(&mats, 0, TxrPixelFormat::Argb4444, TxrPixelFormat::Rgb565);
        let s0_8888 = compile(&mats, 0, TxrPixelFormat::Argb8888, TxrPixelFormat::Rgb565);
        let s0_xrgb = compile(&mats, 0, TxrPixelFormat::Xrgb8888, TxrPixelFormat::Rgb565);
        assert!(s0_4444.alpha_blend_enable);
        assert!(s0_8888.alpha_blend_enable);
        assert!(!s0_xrgb.alpha_blend_enable);

        // Stage-1 Argb8888 triggers BlendTextureAlpha and alpha_blend_enable; Xrgb8888 uses BlendFactorAlpha.
        let s1_8888 = compile(
            &att_blend_mats,
            0,
            TxrPixelFormat::Rgb565,
            TxrPixelFormat::Argb8888,
        );
        assert!(s1_8888.alpha_blend_enable);
        assert_eq!(s1_8888.stages[1].color_op, SceneStageOp::BlendTextureAlpha);

        let s1_xrgb = compile(
            &att_blend_mats,
            0,
            TxrPixelFormat::Rgb565,
            TxrPixelFormat::Xrgb8888,
        );
        assert!(!s1_xrgb.alpha_blend_enable);
        assert_eq!(s1_xrgb.stages[1].color_op, SceneStageOp::BlendFactorAlpha);

        // Stage-1 with flags & 64 uses Modulate alpha for Argb8888 and SelectArg2 for Xrgb8888.
        let mut mod_mats = att_blend_mats;
        mod_mats[1].spec.flags |= 64;
        let mod_8888 = compile(
            &mod_mats,
            0,
            TxrPixelFormat::Rgb565,
            TxrPixelFormat::Argb8888,
        );
        let mod_xrgb = compile(
            &mod_mats,
            0,
            TxrPixelFormat::Rgb565,
            TxrPixelFormat::Xrgb8888,
        );
        assert_eq!(mod_8888.stages[1].alpha_op, SceneStageOp::Modulate);
        assert_eq!(mod_xrgb.stages[1].alpha_op, SceneStageOp::SelectArg2);

        // Stage-0 Xrgb8888 with `ttx` honors colorkey and stays unblended.
        let ckey_xrgb = compile(&mats, 1, TxrPixelFormat::Xrgb8888, TxrPixelFormat::Rgb565);
        assert!(!ckey_xrgb.alpha_blend_enable);
        assert!(matches!(
            ckey_xrgb.stages[0].source,
            StageTextureSource::ClusterTexture {
                color_key: Some(_),
                ..
            }
        ));
    }
}
