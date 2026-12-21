use openkor_formats::plm::Palette256;
use openkor_formats::scene_res::MaterialSpec;
use openkor_math::{Mat3x4, Vec3, safe_acos, safe_sqrt};

use crate::effects::{EffectFadeMode, EffectQuad};
use crate::graph::{SceneGraph, SceneMaterial};
use crate::ids::{BoundingSphere, ClusterId, NodeId};
use crate::lighting::{CompiledFogAmbient, SceneLightDesc};
use crate::material::{
    CompiledMaterialState, MaterialCaps, SceneCullMode, TextureSlotMeta, compile_material_state,
    compile_material_state_with_override,
};
use crate::visibility::{DrawPacket, PortalViewState};

use super::mesh::triangulate_poly_or_strip;
use super::{
    DrawCompileOptions, DustGlowParams, GlareEmitterDesc, SceneBatchGeometry, SceneDrawBatch,
    ScenePrimitive, SceneVertex3D, Sprite2DDrawCmd, compute_sky_light_rgb,
};

const MT_INV_256: f64 = f64::from_bits(0x3f70_0000_0000_0000);
const SPRITE_NEAR_DEPTH: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b); // 0.01
const SPRITE_SCALE_FP16: f64 = 65_536.0;

// `Effect_Draw*` (`world_objects.cpp:24-27`) fade constants.
const EFF_FADE_MAX: f32 = f32::from_bits(0x3f4c_cccd); // 0.8f
const EFF_FADE_SOFT_SCALE: f32 = f32::from_bits(0x3f19_999a); // 0.6f
const EFF_FADE_SOFT_BASE: f32 = f32::from_bits(0x3e4c_cccd); // 0.2f
pub(super) const EFF_FADE_TINTED_ALPHA: f32 = f32::from_bits(1_063_004_406u32); // ~0.86f

// `Fx_GlareDraw` (`effects.cpp:7501-7508`) & `Fx_GlowDraw` constants.
const GL_HALF_SLOPE: f64 = f32::from_bits(0x3cfd_f3b6) as f64;
const GL_NEG_HALF: f64 = -0.5;
const GL_POS_HALF: f64 = 0.5;
const GL_BASE_0: f64 = f32::from_bits(0x407b_53d0) as f64; // 5*pi/4
const GL_BASE_1: f64 = f32::from_bits(0x40af_eddf) as f64; // 7*pi/4
const GL_BASE_2: f64 = f32::from_bits(0x3f49_0fda) as f64; // pi/4
const GL_BASE_3: f64 = f32::from_bits(0x4016_cbe4) as f64; // 3*pi/4
const GL_UV_RADIUS: f64 = f32::from_bits(0x3f35_04f3) as f64; // sqrt(2)/2
const GL_BEAM_U: [f32; 4] = [
    f32::from_bits(0x3ee6_6666),
    f32::from_bits(0x3f0c_cccd),
    f32::from_bits(0x3f0c_cccd),
    f32::from_bits(0x3ee6_6666),
];
pub(super) const GW_HALF_HEIGHT: f64 = f32::from_bits(0xc000_0000) as f64; // -2.0f (`g_gw64c96c`, `world_objects.cpp:3377`)

#[derive(Clone, Copy)]
pub(super) enum SpriteMaterialMod {
    None,
    Effect {
        mode: EffectFadeMode,
        duration: f32,
        elapsed: f32,
        tint_palette_idx: Option<u8>,
    },
    GlareAlpha(f32),
}

fn apply_sprite_material_mod(base: &MaterialSpec, m: SpriteMaterialMod) -> Option<MaterialSpec> {
    match m {
        SpriteMaterialMod::None => None,
        SpriteMaterialMod::GlareAlpha(a) => {
            let mut s = base.clone();
            s.alpha = a;
            s.flags |= 32;
            Some(s)
        }
        SpriteMaterialMod::Effect {
            mode,
            duration,
            elapsed,
            tint_palette_idx,
        } => match mode {
            // `Effect_Draw` (`world_objects.cpp:596-605`): leaves `alpha` and `flags` untouched!
            EffectFadeMode::Opaque => tint_palette_idx.map(|tc| {
                let mut s = base.clone();
                s.color = i32::from(tc);
                s
            }),
            EffectFadeMode::Fade => {
                let mut s = base.clone();
                s.alpha = eval_effect_fade_alpha(mode, duration, elapsed);
                s.flags |= 32;
                if let Some(tc) = tint_palette_idx {
                    s.color = i32::from(tc);
                }
                Some(s)
            }
            // `Effect_DrawSoftFade` (`world_objects.cpp:620-629`): sets `flags |= 32` and clears `usecol` (`0x1000`).
            EffectFadeMode::SoftFade => {
                let mut s = base.clone();
                s.alpha = eval_effect_fade_alpha(mode, duration, elapsed);
                s.flags = (s.flags | 32) & !0x1000;
                if let Some(tc) = tint_palette_idx {
                    s.color = i32::from(tc);
                }
                Some(s)
            }
            // `Effect_DrawTinted` (`world_objects.cpp:632-642`): `alpha = 0.86` (`opacity = 0.14`) and `flags |= 32 | 0x1000`.
            EffectFadeMode::Tinted => {
                let mut s = base.clone();
                s.alpha = EFF_FADE_TINTED_ALPHA;
                s.flags |= 32 | 0x1000;
                if let Some(tc) = tint_palette_idx {
                    s.color = i32::from(tc);
                }
                Some(s)
            }
        },
    }
}

/// Builds a hardware billboard batch matching `Sprite_DrawStrip` (`renderer.cpp:5673-5814`),
/// including `mirror_parity` vertex order reversal (`n - 1 - i`) with `Cw` culling.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_sprite_strip_batch<T>(
    cluster: ClusterId,
    node: Option<NodeId>,
    view_idx: usize,
    world_mat: Mat3x4,
    origin: Vec3,
    xy: &[[f32; 2]],
    uvs: Option<&[[f32; 2]]>,
    has_uv: bool,
    camera_perpendicular: bool,
    mirror_parity: bool,
    lod_alpha: u8,
    noz_override: bool,
    mat_mod: SpriteMaterialMod,
    materials: &[SceneMaterial],
    material_idx: usize,
    view: &PortalViewState,
    palette: &Palette256,
    fog_ambient: &CompiledFogAmbient,
    caps: MaterialCaps,
    tex_meta: T,
) -> Option<SceneDrawBatch>
where
    T: FnMut(usize) -> TextureSlotMeta,
{
    if xy.len() < 3 || u32::try_from(xy.len()).is_err() {
        return None;
    }
    let fv = &view.mvp_mat.m;
    let depth = f64::from(origin.z) * f64::from(fv[7])
        + f64::from(origin.x) * f64::from(fv[1])
        + f64::from(origin.y) * f64::from(fv[4])
        + f64::from(fv[10]);
    if !(depth > 1.0 && depth < view.far_z) {
        return None;
    }

    let base_spec = &materials.get(material_idx)?.spec;
    let ov_spec = apply_sprite_material_mod(base_spec, mat_mod);
    let mat_state = compile_material_state_with_override(
        materials,
        material_idx,
        ov_spec.as_ref(),
        false,
        0,
        lod_alpha,
        noz_override,
        fog_ambient.fog_enable,
        None,
        palette,
        caps,
        tex_meta,
    )?;
    let spec = ov_spec.as_ref().unwrap_or(base_spec);

    let alpha = if (spec.flags & 32) != 0 {
        (1.0 - f64::from(spec.alpha)).clamp(0.0, 1.0)
    } else {
        1.0
    };

    // Billboard basis (`Sprite_DrawStrip`, `renderer.cpp:5694-5714`).
    let mv = world_mat.mul_mat(&view.cam_view_mat);
    let inv = mv.inverse();
    let fwd = Vec3::new(inv.m[3], inv.m[4], inv.m[5]).normalized();
    let mut up = Vec3::new(0.0, 0.0, 1.0);
    let c = fwd.cross(up);
    let side = if c.length() < 1e-5 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        c.normalized()
    };
    if camera_perpendicular {
        up = side.cross(fwd).normalized();
    }

    let pal_rgb = palette.rgb[(spec.color & 255) as usize];
    let v_color = if (spec.flags & 1) != 0 {
        if (spec.flags & 0x1000) != 0 {
            let r = (f64::from(pal_rgb[0]) * MT_INV_256 * 255.0) as u32;
            let g = (f64::from(pal_rgb[1]) * MT_INV_256 * 255.0) as u32;
            let b = (f64::from(pal_rgb[2]) * MT_INV_256 * 255.0) as u32;
            let a = (alpha * 255.0) as u32;
            (a << 24) | (r << 16) | (g << 8) | b
        } else {
            (((alpha * 255.0) as u32) << 24) | 0x00FF_FFFF
        }
    } else {
        (0xFF00_0000)
            | (u32::from(pal_rgb[0]) << 16)
            | (u32::from(pal_rgb[1]) << 8)
            | u32::from(pal_rgb[2])
    };

    let n = xy.len();
    let mut vertices = Vec::with_capacity(n);
    for k in 0..n {
        let src_i = if mirror_parity { n - 1 - k } else { k };
        let sx = xy[src_i][0];
        let sz = xy[src_i][1];
        let p = origin + side.scale(sx) + up.scale(sz);
        let uv = if has_uv {
            uvs.and_then(|u| u.get(src_i).copied())
                .unwrap_or([0.0, 0.0])
        } else {
            [0.0, 0.0]
        };
        vertices.push(SceneVertex3D {
            pos: [p.x, p.y, p.z],
            normal: [0.0, 0.0, 1.0],
            color: v_color,
            specular: 0xFF00_0000,
            uv0: uv,
            uv1: [0.0, 0.0],
        });
    }
    let indices = triangulate_poly_or_strip(n, false);

    // Note: `n - 1 - k` vertex reversal above already compensates reflection winding,
    // so D3D7 keeps `D3DCULL_CW` (`renderer.cpp:5740-5813`).
    Some(SceneDrawBatch {
        cluster,
        node,
        view_idx,
        world_mat,
        primitive: ScenePrimitive::TriangleList,
        cull_mode: SceneCullMode::Cw,
        material: mat_state,
        fog_ambient: *fog_ambient,
        lights: Vec::new(),
        unlit_tint_rgba: None,
        geometry: SceneBatchGeometry::Dynamic { vertices, indices },
    })
}

/// Compiles one retail `$$TreeGenerator1` procedural roadside tree into a 3D draw batch:
/// - `still == false`: upright `TreeGen_Draw` (`src/engine/media.cpp:5667-6123`), swaying in wind
///   with a single camera-facing crown ribbon + optional 3-sided trunk prism.
/// - `still == true`: knocked-down `TreeGen_DrawStill` (`src/engine/media.cpp:6170-6475`), zero
///   wind sway and 4 fixed 3D intersecting crown planes (`Marker_DrawRays` / `Axes_Draw`,
///   `media.cpp:3611-3631, 4226-4238`) so fallen trees keep full 3D volume at every view angle.
#[allow(clippy::too_many_arguments)]
pub fn compile_procedural_tree_batch<T>(
    cluster: ClusterId,
    node: NodeId,
    view_idx: usize,
    world_mat: Mat3x4,
    base: Vec3,
    height: f32,
    flags: u32,
    still: bool,
    alpha: u8,
    noz_override: bool,
    materials: &[SceneMaterial],
    view: &PortalViewState,
    palette: &Palette256,
    fog_ambient: &CompiledFogAmbient,
    global_lights: &[SceneLightDesc],
    opts: &DrawCompileOptions,
    tex_meta: T,
) -> Option<SceneDrawBatch>
where
    T: FnMut(usize) -> TextureSlotMeta,
{
    compile_procedural_tree_batch_with_sway(
        cluster,
        node,
        view_idx,
        world_mat,
        base,
        height,
        flags,
        still,
        alpha,
        noz_override,
        [0.0, 0.0],
        materials,
        view,
        palette,
        fog_ambient,
        global_lights,
        opts,
        tex_meta,
    )
}

const TREE_PAIR_NAMES: [&str; 8] = [
    "tree01", "tree23", "tree45", "tree67", "tree89", "tree1011", "tree1213", "tree1415",
];
const TREE_SINGLE_NAMES: [&str; 16] = [
    "tree0", "tree1", "tree2", "tree3", "tree4", "tree5", "tree6", "tree7", "tree8", "tree9",
    "tree10", "tree11", "tree12", "tree13", "tree14", "tree15",
];

/// Resolves the cluster material index for a `$$TreeGenerator1` variant `lv` (`0..16`) without
/// heap-allocating lookup strings.
pub(super) fn resolve_tree_material_idx(materials: &[SceneMaterial], lv: u32) -> Option<usize> {
    let lv_idx = (lv & 15) as usize;
    let pair_name = TREE_PAIR_NAMES[lv_idx >> 1];
    let single_name = TREE_SINGLE_NAMES[lv_idx];
    materials
        .iter()
        .position(|m| m.name.eq_ignore_ascii_case(pair_name))
        .or_else(|| {
            materials
                .iter()
                .position(|m| m.name.eq_ignore_ascii_case(single_name))
        })
        .or_else(|| {
            materials
                .iter()
                .position(|m| m.name.eq_ignore_ascii_case("tree01"))
        })
}

/// Like [`compile_procedural_tree_batch`], adding presentation-only `extra_sway` (`[dx, dy]` m)
/// from retail `Sign_Swing` damped-spring impacts.
#[allow(clippy::too_many_arguments)]
pub fn compile_procedural_tree_batch_with_sway<T>(
    cluster: ClusterId,
    node: NodeId,
    view_idx: usize,
    world_mat: Mat3x4,
    base: Vec3,
    height: f32,
    flags: u32,
    still: bool,
    alpha: u8,
    noz_override: bool,
    extra_sway: [f32; 2],
    materials: &[SceneMaterial],
    view: &PortalViewState,
    palette: &Palette256,
    fog_ambient: &CompiledFogAmbient,
    global_lights: &[SceneLightDesc],
    opts: &DrawCompileOptions,
    tex_meta: T,
) -> Option<SceneDrawBatch>
where
    T: FnMut(usize) -> TextureSlotMeta,
{
    let lv = (flags >> 4) & 15;
    let mat_idx = resolve_tree_material_idx(materials, lv)?;
    compile_procedural_tree_batch_inner(
        cluster,
        node,
        view_idx,
        world_mat,
        base,
        height,
        flags,
        still,
        alpha,
        noz_override,
        extra_sway,
        materials,
        mat_idx,
        view,
        palette,
        fog_ambient,
        global_lights,
        opts,
        tex_meta,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn compile_procedural_tree_batch_inner<T>(
    cluster: ClusterId,
    node: NodeId,
    view_idx: usize,
    world_mat: Mat3x4,
    base: Vec3,
    height: f32,
    flags: u32,
    still: bool,
    alpha: u8,
    noz_override: bool,
    extra_sway: [f32; 2],
    materials: &[SceneMaterial],
    mat_idx: usize,
    view: &PortalViewState,
    palette: &Palette256,
    fog_ambient: &CompiledFogAmbient,
    global_lights: &[SceneLightDesc],
    opts: &DrawCompileOptions,
    mut tex_meta: T,
) -> Option<SceneDrawBatch>
where
    T: FnMut(usize) -> TextureSlotMeta,
{
    if height <= 0.05 {
        return None;
    }
    let lv = (flags >> 4) & 15;
    let shape = (flags >> 8) & 15;

    let mut mat_state = compile_material_state(
        materials,
        mat_idx,
        opts.lit_procedural_trees,
        0,
        alpha,
        noz_override,
        fog_ambient.fog_enable,
        None,
        palette,
        opts.material_caps,
        &mut tex_meta,
    )?;
    if opts.lit_procedural_trees {
        mat_state.lighting_enable = true;
        mat_state.color_vertex = true;
    }

    // Retail `Sky_LightColours` (`media.cpp:5426-5467`):
    // when `opts.lit_procedural_trees` is true (Clustered Forward+), emit neutral grayscale
    // vertical-AO (`1.0 / 0.84 / 0.66`) so per-pixel HDR lighting modulates the canopy without
    // double-baking `Sky_LightColours`. Otherwise preserve exact retail baked colors.
    let base_rgb = if opts.lit_procedural_trees {
        [1.0_f32, 1.0, 1.0]
    } else {
        let amb_r = f32::from(((fog_ambient.ambient_color_argb >> 16) & 0xFF) as u8) / 255.0;
        let amb_g = f32::from(((fog_ambient.ambient_color_argb >> 8) & 0xFF) as u8) / 255.0;
        let amb_b = f32::from((fog_ambient.ambient_color_argb & 0xFF) as u8) / 255.0;
        let (sun_r, sun_g, sun_b) = global_lights
            .iter()
            .find(|l| l.light_type == crate::lighting::SceneLightType::Directional)
            .map_or((0.55_f32, 0.55, 0.55), |l| {
                (l.diffuse[0], l.diffuse[1], l.diffuse[2])
            });
        if let Some(sky) = opts.sky_rgb {
            compute_sky_light_rgb(sky, [sun_r, sun_g, sun_b], [amb_r, amb_g, amb_b])
        } else {
            [
                (amb_r + sun_r * 0.65).clamp(0.08, 1.0),
                (amb_g + sun_g * 0.65).clamp(0.08, 1.0),
                (amb_b + sun_b * 0.65).clamp(0.08, 1.0),
            ]
        }
    };
    let pack_shade = |mul: f32| -> u32 {
        let r = (base_rgb[0] * mul).clamp(0.08, 1.0);
        let g = (base_rgb[1] * mul).clamp(0.08, 1.0);
        let b = (base_rgb[2] * mul).clamp(0.08, 1.0);
        (u32::from(alpha) << 24)
            | ((r * 255.0) as u32) << 16
            | ((g * 255.0) as u32) << 8
            | ((b * 255.0) as u32)
    };
    let c_top = pack_shade(1.0);
    let c_mid = pack_shade(0.84);
    let c_bot = pack_shade(0.66);

    // Deterministic wind sway + `Sign_Swing` spring displacement (`TreeGen_Draw`); `still` has none.
    let (sway_x, sway_y) = if still {
        (0.0_f32, 0.0_f32)
    } else {
        let phase = (f64::from(base.x) * 0.07 + f64::from(base.y) * 0.11)
            .rem_euclid(core::f64::consts::TAU);
        let wind_mul = opts.tree_wind_sway.clamp(0.0, 4.0);
        let sway_amp = height * 0.012 * wind_mul;
        (
            (opts.frame_time * 1.35 + phase).sin() as f32 * sway_amp + extra_sway[0],
            (opts.frame_time * 1.05 + phase * 1.7).cos() as f32 * sway_amp + extra_sway[1],
        )
    };

    // Trunk spine points `p0..p3` (`src/engine/media.cpp:5777-5826, 6208-6241`).
    let seg = height / 3.0;
    let p0 = base;
    let p1 = Vec3::new(base.x + sway_x * 0.25, base.y + sway_y * 0.25, base.z + seg);
    let p2 = Vec3::new(
        base.x + sway_x * 0.7,
        base.y + sway_y * 0.7,
        base.z + seg * 2.0,
    );
    let p3 = Vec3::new(base.x + sway_x, base.y + sway_y, base.z + seg * 3.0);

    // Crown endpoints `(a, b)`, width divisor `w_div`, vertical split `t_split`, and atlas UV mode.
    let u_half = if !lv.is_multiple_of(2) {
        0.5_f32
    } else {
        0.0_f32
    };
    let half_top = (p3 - p2).scale(0.5);
    let (crown_a, crown_b, full_atlas_u, w_div, t_split, trunk_segs, trunk_scale) = match shape {
        0 => (p0, p3, false, 2.0_f32, 0.2_f32, 0usize, 1.0_f32),
        1 => (p1, p3 + half_top, false, 2.0, 0.2, 1, 1.0),
        2 => (
            p0 + (p1 - p0).scale(0.5),
            p3 + half_top,
            false,
            1.5,
            0.3,
            1,
            1.0,
        ),
        3 => (
            p0 + (p1 - p0).scale(0.5),
            p3 + half_top,
            true,
            1.0,
            0.3,
            1,
            1.0,
        ),
        4 => (p0, p3, true, 1.0, 0.3, 0, 1.0),
        5 => (
            p1 + (p2 - p1).scale(0.5),
            p3 + half_top,
            true,
            1.0,
            0.5,
            2,
            1.56,
        ),
        6 => (
            p0 + (p3 - p0).scale(0.25),
            p3 + half_top,
            true,
            1.0,
            0.4,
            1,
            3.0,
        ),
        _ => (p0, p3, false, 2.0, 0.2, 0, 1.0),
    };

    let d = crown_b - crown_a;
    let m = crown_a + d.scale(t_split);

    // Exact retail UV slice (`Ribbon_DrawSegment` / `Beam_Draw`, `media.cpp:4408-4665`).
    let du = 1.0_f32 / 256.0;
    let (u_start, u_span) = if full_atlas_u {
        (du, 0.95 - du)
    } else {
        (u_half + du, 0.45 - du)
    };
    let u_mid = u_start + u_span * 0.5;
    let tv = 1.0 - t_split;
    let flip = ((f64::from(base.y) * f64::from(base.x)) as i32) & 1 != 0;
    let (ua, ub) = if flip {
        (u_start, u_start + u_span)
    } else {
        (u_start + u_span, u_start)
    };

    let plane_count = if still { 4usize } else { 1usize };
    let mut vertices = Vec::with_capacity(plane_count * 12 + (trunk_segs + 1) * 3);
    let mut indices = Vec::with_capacity(plane_count * 24 + trunk_segs * 18);

    let crown_center = (crown_a + crown_b).scale(0.5);
    let push_v =
        |verts: &mut Vec<SceneVertex3D>, pos: Vec3, normal: Vec3, color: u32, u: f32, v: f32| {
            let n = if normal.length_sq() > 1e-6 {
                normal.normalized()
            } else {
                Vec3::new(0.0, 0.0, 1.0)
            };
            verts.push(SceneVertex3D {
                pos: [pos.x, pos.y, pos.z],
                normal: [n.x, n.y, n.z],
                color,
                specular: 0xFF00_0000,
                uv0: [u, v],
                uv1: [0.0, 0.0],
            });
        };
    let crown_normal = |pos: Vec3| -> Vec3 {
        let raw = pos - crown_center;
        let radial = if raw.length_sq() > 1e-6 {
            raw.normalized()
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        let blended = Vec3::new(radial.x * 0.55, radial.y * 0.55, radial.z * 0.55 + 0.45);
        if blended.length_sq() > 1e-6 {
            blended.normalized()
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        }
    };

    // Optional 3-sided trunk prism (`Strip_Draw` / `Strip_DrawArch`, `media.cpp:4793-5297`).
    if trunk_segs > 0 {
        let tw = seg * 0.05 * trunk_scale;
        let trunk_u0 = if full_atlas_u { 0.5 } else { u_half };
        let t1 = (trunk_u0 + 0.48).min(0.999);
        let t2 = (trunk_u0 + 0.465).min(0.999);
        let t3 = (trunk_u0 + 0.499).min(0.999);
        let spine = [p0, p1, p2];
        let base_vi = vertices.len() as u32;
        let n_t0 = Vec3::new(-1.0, -1.0, 0.0).normalized();
        let n_t1 = Vec3::new(2.0, -1.0, 0.0).normalized();
        let n_t2 = Vec3::new(-1.0, 2.0, 0.0).normalized();
        for (i, &sp) in spine.iter().take(trunk_segs + 1).enumerate() {
            let v_coord = 1.0 - (i as f32) / (trunk_segs as f32);
            let col = if i == 0 { c_bot } else { c_mid };
            push_v(&mut vertices, sp, n_t0, col, t1, v_coord);
            push_v(
                &mut vertices,
                Vec3::new(sp.x + tw, sp.y, sp.z),
                n_t1,
                col,
                t2,
                v_coord,
            );
            push_v(
                &mut vertices,
                Vec3::new(sp.x, sp.y + tw, sp.z),
                n_t2,
                col,
                t3,
                v_coord,
            );
            if i > 0 {
                let d_vi = base_vi + (i as u32) * 3;
                indices.extend_from_slice(&[
                    d_vi - 3,
                    d_vi - 2,
                    d_vi + 1,
                    d_vi - 3,
                    d_vi + 1,
                    d_vi, //
                    d_vi - 1,
                    d_vi - 3,
                    d_vi,
                    d_vi - 1,
                    d_vi,
                    d_vi + 2, //
                    d_vi - 2,
                    d_vi - 1,
                    d_vi + 2,
                    d_vi - 2,
                    d_vi + 2,
                    d_vi + 1,
                ]);
            }
        }
    }

    let mut push_crown_plane = |half_side: Vec3| {
        // Lower crown fan (6 vertices -> 4 triangles).
        let lo = vertices.len() as u32;
        for (pos, col, u, v) in [
            (m, c_mid, u_mid, tv),
            (m - half_side, c_mid, ua, tv),
            (crown_a - half_side, c_bot, ua, 1.0),
            (crown_a, c_bot, u_mid, 1.0),
            (crown_a + half_side, c_bot, ub, 1.0),
            (m + half_side, c_mid, ub, tv),
        ] {
            push_v(&mut vertices, pos, crown_normal(pos), col, u, v);
        }
        for k in 1u32..5 {
            indices.extend_from_slice(&[lo, lo + k, lo + k + 1]);
        }

        // Upper crown fan (6 vertices -> 4 triangles).
        let hi = vertices.len() as u32;
        for (pos, col, u, v) in [
            (crown_b, c_top, u_mid, 0.0),
            (crown_b - half_side, c_top, ua, 0.0),
            (m - half_side, c_mid, ua, tv),
            (m, c_mid, u_mid, tv),
            (m + half_side, c_mid, ub, tv),
            (crown_b + half_side, c_top, ub, 0.0),
        ] {
            push_v(&mut vertices, pos, crown_normal(pos), col, u, v);
        }
        for k in 1u32..5 {
            indices.extend_from_slice(&[hi, hi + k, hi + k + 1]);
        }
    };

    if still {
        // Retail `Marker_DrawRays` / `Axes_Draw` (`media.cpp:3611-3631, 4226-4238`):
        // 4 fixed intersecting 3D planes around local trunk axis (ahead/side * 0.75, diagonals * 0.5).
        const CARDINAL: f32 = 0.75;
        const DIAG: f32 = 0.5 * core::f32::consts::FRAC_1_SQRT_2;
        for n in [
            Vec3::new(0.0, CARDINAL, 0.0),
            Vec3::new(CARDINAL, 0.0, 0.0),
            Vec3::new(DIAG, DIAG, 0.0),
            Vec3::new(-DIAG, DIAG, 0.0),
        ] {
            push_crown_plane(d.cross(n).scale(0.5 / w_div));
        }
    } else {
        // Camera backward normal in local tree space (`Tg_Normal`, `src/engine/media.cpp:5635-5644`).
        let mv_inv = world_mat.mul_mat(&view.cam_view_mat).inverse();
        let cam_back = Vec3::new(-mv_inv.m[3], -mv_inv.m[4], -mv_inv.m[5]);
        let raw_side = d.cross(cam_back);
        let side = if raw_side.length() > 1e-4 {
            raw_side.scale(1.0 / w_div)
        } else {
            Vec3::new((d.length() as f32) / w_div, 0.0, 0.0)
        };
        push_crown_plane(side.scale(0.5));
    }

    Some(SceneDrawBatch {
        cluster,
        node: Some(node),
        view_idx,
        world_mat,
        primitive: ScenePrimitive::TriangleList,
        cull_mode: SceneCullMode::None,
        material: mat_state,
        fog_ambient: *fog_ambient,
        lights: Vec::new(),
        unlit_tint_rgba: None,
        geometry: SceneBatchGeometry::Dynamic { vertices, indices },
    })
}

pub(super) fn compile_unlit_point_material(
    fog_ambient: &CompiledFogAmbient,
) -> Option<CompiledMaterialState> {
    let dummy = [SceneMaterial {
        name: String::new(),
        spec: MaterialSpec::default(),
    }];
    compile_material_state(
        &dummy,
        0,
        false,
        0,
        255,
        false,
        fog_ambient.fog_enable,
        None,
        &Palette256::default_retail(),
        MaterialCaps::default(),
        |_| TextureSlotMeta::default(),
    )
}

pub(super) fn select_sprite_lod_image(
    pos4: [f32; 4],
    levels: &[(f32, i32)],
    view: &PortalViewState,
) -> Option<usize> {
    if levels.is_empty() {
        return None;
    }
    let m = &view.mvp_mat.m;
    let depth = (f64::from(m[7]) * f64::from(pos4[2])
        + f64::from(pos4[1]) * f64::from(m[4])
        + f64::from(m[1]) * f64::from(pos4[0])
        + f64::from(m[10])) as f32;
    let pm = &view.proj_mat.m;
    let proj_scale = f64::from(pm[0]).max(f64::from(pm[4]));
    let r = proj_scale * f64::from(pos4[3]);
    if crate::ids::le_or_nan(f64::from(depth) + r, 1.0) {
        return None;
    }

    let mut chosen: isize = (levels.len() as isize) - 1;
    if f64::from(depth) > SPRITE_NEAR_DEPTH {
        let half = view.render_level_width() / 2;
        let size = (f64::from(half) * ((r + r) / f64::from(depth))) as f32;
        while chosen >= 0 {
            if levels[chosen as usize].0 < size {
                break;
            }
            chosen -= 1;
        }
        if chosen < 0 {
            return None;
        }
    }
    let img_idx = levels.get(chosen as usize)?.1;
    (img_idx >= 0).then_some(img_idx as usize)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn eval_render_sprite(
    cluster: ClusterId,
    node: NodeId,
    view_idx: usize,
    mode: i32,
    align: i32,
    pos: Vec3,
    mask_idx: usize,
    w: i32,
    h: i32,
    view: &PortalViewState,
) -> Option<Sprite2DDrawCmd> {
    let (mut px, mut py, scale_fp16) = if mode == 1 {
        let p = pos.transform_point(&view.mvp_mat);
        if !(p.y > 1.0 && f64::from(p.y) < view.far_z) {
            return None;
        }
        let scale = (1.0 / f64::from(p.y) * SPRITE_SCALE_FP16) as i32;
        let qx = p.x / p.y;
        let qz = p.z / p.y;
        let sx =
            ((((f64::from(qx) + 1.0) * (view.viewport[2] as f64)) as i64 + view.viewport[0] + 128)
                >> 20) as i32;
        let sy =
            ((((1.0 - f64::from(qz)) * (view.viewport[3] as f64)) as i64 + view.viewport[1] + 128)
                >> 20) as i32;
        (sx, sy, scale)
    } else {
        (pos.x as i32, pos.y as i32, 0)
    };

    match align {
        1 => px -= w / 2,
        2 => px -= w,
        3 => py -= h / 2,
        4 => {
            px -= w / 2;
            py -= h / 2;
        }
        5 => {
            px -= w;
            py -= h / 2;
        }
        6 => py -= h,
        7 => {
            px -= w / 2;
            py -= h;
        }
        8 => {
            px -= w;
            py -= h;
        }
        _ => {}
    }

    let vp_min_x = (view.viewport[0] >> 20) as i32;
    let vp_min_y = (view.viewport[1] >> 20) as i32;
    let vp_max_x = ((view.viewport[0] + view.viewport[2] * 2) >> 20) as i32;
    let vp_max_y = ((view.viewport[1] + view.viewport[3] * 2) >> 20) as i32;
    if px >= vp_max_x || py >= vp_max_y || px + w <= vp_min_x || py + h <= vp_min_y {
        return None;
    }

    Some(Sprite2DDrawCmd {
        cluster,
        node,
        view_idx,
        mask_or_bitmap_idx: mask_idx,
        px,
        py,
        scale_fp16,
    })
}

pub(super) fn effect_bound_radius(quad: &EffectQuad) -> f32 {
    let mut r2 = 0.25f32;
    for k in 0..4 {
        let d2 = quad.x[k] * quad.x[k] + quad.z[k] * quad.z[k];
        if d2 > r2 {
            r2 = d2;
        }
    }
    safe_sqrt(f64::from(r2)) as f32
}

/// Evaluates `CluMaterial::alpha` (`1.0 - opacity`) written by `Effect_Draw*` (`world_objects.cpp:596-642`).
fn eval_effect_fade_alpha(mode: EffectFadeMode, duration: f32, elapsed: f32) -> f32 {
    if duration <= 1e-6 {
        return 0.0;
    }
    let rem_frac =
        ((f64::from(duration) - f64::from(elapsed)) / f64::from(duration)).clamp(0.0, 1.0);
    let progress = 1.0 - rem_frac;
    match mode {
        EffectFadeMode::Opaque => 0.0,
        EffectFadeMode::Fade => {
            // `Effect_DrawFade`: `alpha = min(0.8, progress * 0.8)`.
            (progress * f64::from(EFF_FADE_MAX)).min(f64::from(EFF_FADE_MAX)) as f32
        }
        EffectFadeMode::SoftFade => (progress * f64::from(EFF_FADE_SOFT_SCALE)
            + f64::from(EFF_FADE_SOFT_BASE))
        .min(f64::from(EFF_FADE_MAX)) as f32,
        EffectFadeMode::Tinted => 1.0 - EFF_FADE_TINTED_ALPHA,
    }
}

/// Evaluates `Fx_GlowDraw` dust-puff quad corners & UVs (`world_objects.cpp:3387-3444`).
pub(super) fn compute_fx_glow_dust_quad(
    eff_pos: Vec3,
    cam_pos: Vec3,
    cam_yaw: f32,
    p: DustGlowParams,
) -> EffectQuad {
    let rz = Mat3x4::rotation_z(cam_yaw);
    let fwd = Vec3::new(rz.m[3], rz.m[4], rz.m[5]);
    let n = (cam_pos - eff_pos).normalized();
    let ac = safe_acos(n.dot(fwd)) as f32;
    let mut ang = (f64::from(cam_yaw) * f64::from(p.spin_rate) + f64::from(p.spin_phase)) as f32;
    let r = p.radius;

    let mut quad = EffectQuad {
        x: [0.0; 4],
        z: [0.0; 4],
        u: [0.0; 4],
        v: [0.0; 4],
        alpha: 1.0,
    };

    if p.kind == 1 {
        let hs = (f64::from(r) * GW_HALF_HEIGHT) as f32;
        quad.u = GL_BEAM_U;
        quad.v = [1.0, 1.0, 0.0, 0.0];
        quad.z = [hs, hs, r + r, r + r];
        let a = f64::from(ang) + f64::from(ac);
        ang = a as f32;
        let c1 = ((a + GL_HALF_SLOPE) * f64::from(r)) as f32;
        let c0 = (f64::from(ang) * f64::from(r) - f64::from(r) * GL_HALF_SLOPE) as f32;
        quad.x = [c0, c1, -c0, -c1];
    } else if p.kind == 0 {
        quad.x = [-r, r, r, -r];
        quad.z = [-r, -r, r, r];
        let base = [GL_BASE_0, GL_BASE_1, GL_BASE_2, GL_BASE_3];
        for k in 0..4 {
            let ak = base[k] + f64::from(ang);
            quad.u[k] = (ak.cos() * f64::from(p.uv_radius_u) + 0.5) as f32;
            quad.v[k] = (ak.sin() * f64::from(p.uv_radius_v) + 0.5) as f32;
        }
    }
    quad
}

/// Evaluates `Fx_GlareDraw` (`src/truck/effects.cpp:7527-7615`), returning
/// `(draw_pos, xy_corners, uv_corners, mat_alpha_transp)`.
pub(super) fn compute_fx_glare_quad(
    g: &GlareEmitterDesc,
    cam_pos: Vec3,
    cam_yaw: f32,
    scaled_fog_start: f64,
    scaled_fog_end: f64,
) -> (Vec3, [[f32; 2]; 4], [[f32; 2]; 4], f32) {
    let rz = Mat3x4::rotation_z(cam_yaw);
    let fwd = Vec3::new(rz.m[3], rz.m[4], rz.m[5]);
    let d_vec = cam_pos - g.eval_pos;
    let n = d_vec.normalized();
    let c = f64::from(n.z) * f64::from(fwd.z)
        + f64::from(n.y) * f64::from(fwd.y)
        + f64::from(n.x) * f64::from(fwd.x);
    let mut sn = safe_sqrt(1.0 - c * c) as f32;
    let dx = f64::from(cam_pos.x) - f64::from(g.eval_pos.x);
    let dy = f64::from(cam_pos.y) - f64::from(g.eval_pos.y);
    if dy * f64::from(fwd.x) - f64::from(fwd.y) * dx > 0.0 {
        sn = -sn;
    }

    let dz = f64::from(cam_pos.z) - f64::from(g.eval_pos.z);
    let d2 = (dx * dx + dy * dy + dz * dz) as f32;
    let denom_sq = f64::from(g.dist_sq_far) - f64::from(g.dist_sq_near);
    let tc = if denom_sq.abs() > 1e-9 {
        ((f64::from(d2) - f64::from(g.dist_sq_near)) / denom_sq).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let ang = f64::from(cam_yaw) * f64::from(g.spin_rate) + f64::from(g.spin_phase);

    let mut c16 = [0.0f32; 4];
    let mut c20 = [0.0f32; 4];
    let mut t8 = [0.0f32; 4];
    let mut t12 = [0.0f32; 4];

    if g.kind == 0 {
        let sz = (f64::from(g.size_far) - f64::from(g.size_near)) * tc + f64::from(g.size_near);
        let a = (sz * GL_NEG_HALF) as f32;
        let b = (sz * GL_POS_HALF) as f32;
        c16 = [a, b, b, a];
        c20 = [a, a, b, b];
        let bases = [GL_BASE_0, GL_BASE_1, GL_BASE_2, GL_BASE_3];
        for k in 0..4 {
            let ak = bases[k] + ang;
            t8[k] = (ak.cos() * GL_UV_RADIUS + 0.5) as f32;
            t12[k] = (ak.sin() * GL_UV_RADIUS + 0.5) as f32;
        }
    } else if g.kind == 1 {
        let sz = (f64::from(g.size_far) - f64::from(g.size_near)) * tc + f64::from(g.size_near);
        t8 = GL_BEAM_U;
        t12 = [1.0, 1.0, 0.0, 0.0];
        let a = (sz * GL_NEG_HALF) as f32;
        let half = (sz * GL_POS_HALF) as f32;
        c20 = [a, a, half, half];
        c16[1] = ((f64::from(sn) + GL_HALF_SLOPE) * f64::from(half)) as f32;
        c16[0] = (f64::from(half) * f64::from(sn) - f64::from(half) * GL_HALF_SLOPE) as f32;
        c16[3] = -c16[1];
        c16[2] = -c16[0];
    }

    let r = ((f64::from(g.offset_far) - f64::from(g.offset_near)) * tc + f64::from(g.offset_near))
        as f32;
    let u = (cam_pos - g.anchor_pos).normalized();
    let draw_pos = g.anchor_pos + u.scale(r);

    let h = scaled_fog_start * 0.5;
    let fog_denom = scaled_fog_end - h;
    let mat_alpha = if fog_denom.abs() > 1e-6 {
        ((safe_sqrt(f64::from(d2)) - h) / fog_denom).clamp(0.0, 1.0) as f32
    } else {
        0.0
    };

    (
        draw_pos,
        [
            [c16[0], c20[0]],
            [c16[1], c20[1]],
            [c16[2], c20[2]],
            [c16[3], c20[3]],
        ],
        [
            [t8[0], t12[0]],
            [t8[1], t12[1]],
            [t8[2], t12[2]],
            [t8[3], t12[3]],
        ],
        mat_alpha,
    )
}

/// Compiles a `$$People` cylindrical vertical billboard (`Fx_ReflectionQuad`).
#[allow(clippy::too_many_arguments)]
pub(super) fn compile_people_billboard_batch(
    pkt: &DrawPacket,
    local_center: Vec3,
    info: &openkor_formats::b3d::B3dInts3,
    materials: &[SceneMaterial],
    view: &PortalViewState,
    pal: &Palette256,
    fog_ambient: &CompiledFogAmbient,
    opts: &DrawCompileOptions,
    mut tex_meta: impl FnMut(usize) -> TextureSlotMeta,
) -> Option<SceneDrawBatch> {
    if info.values.len() != 22 {
        return None;
    }
    let id80 = info.values[20];
    let mat_name = format!("people{id80}");
    let mat_idx = materials
        .iter()
        .position(|m| m.name.eq_ignore_ascii_case(&mat_name))?;
    let mat = compile_material_state(
        materials,
        mat_idx,
        false,
        0,
        pkt.alpha,
        pkt.noz_override,
        true,
        None,
        pal,
        opts.material_caps,
        &mut tex_meta,
    )?;

    let pos = local_center.transform_point(&pkt.world_mat);
    let up = Vec3::new(0.0, 0.0, 1.0);
    let vm = &view.cam_view_mat.m;
    let fwd_raw = Vec3::new(vm[1], vm[4], vm[7]);
    let fwd = if fwd_raw.length_sq() > 1e-8 {
        fwd_raw.normalized()
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let cross = Vec3::new(
        up.z * fwd.y - up.y * fwd.z,
        up.x * fwd.z - up.z * fwd.x,
        up.y * fwd.x - up.x * fwd.y,
    );
    let right = if cross.length() < 1e-5 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        cross.normalized()
    };
    let neg_fwd = Vec3::new(-fwd.x, -fwd.y, -fwd.z);

    let mut vertices = Vec::with_capacity(4);
    for k in 0..4 {
        let base = k * 5;
        let ox = f32::from_bits(info.values[base] as u32);
        let oy = f32::from_bits(info.values[base + 1] as u32);
        let oz = f32::from_bits(info.values[base + 2] as u32);
        let u = f32::from_bits(info.values[base + 3] as u32);
        let v = f32::from_bits(info.values[base + 4] as u32);
        let p = Vec3::new(
            pos.x + right.x * ox + fwd.x * oy + up.x * oz,
            pos.y + right.y * ox + fwd.y * oy + up.y * oz,
            pos.z + right.z * ox + fwd.z * oy + up.z * oz,
        );
        vertices.push(SceneVertex3D {
            pos: [p.x, p.y, p.z],
            normal: [neg_fwd.x, neg_fwd.y, neg_fwd.z],
            color: 0xFFFF_FFFF,
            specular: 0xFF00_0000,
            uv0: [u, v],
            uv1: [u, v],
        });
    }

    Some(SceneDrawBatch {
        cluster: pkt.cluster,
        node: Some(pkt.node),
        view_idx: pkt.view_idx,
        world_mat: Mat3x4::IDENTITY,
        material: mat,
        fog_ambient: *fog_ambient,
        cull_mode: SceneCullMode::None,
        primitive: ScenePrimitive::TriangleList,
        lights: Vec::new(),
        unlit_tint_rgba: None,
        geometry: SceneBatchGeometry::Dynamic {
            vertices,
            indices: vec![0, 1, 2, 0, 2, 3],
        },
    })
}

/// Decodes a `$$DynamicGlow` / `$$StaticGlow` B3D callback node (`LampGlows_Draw`)
/// into up to 1024 per-frame [`GlareEmitterDesc`] items compiled by `compute_fx_glare_quad`.
pub(super) fn collect_lamp_glow_emitters(
    graph: &SceneGraph,
    pkt: &DrawPacket,
    local_center: Vec3,
    info: &openkor_formats::b3d::B3dInts3,
    cam_pos: Vec3,
    out: &mut Vec<GlareEmitterDesc>,
) {
    const MAX_GLOWS: usize = 1024;
    const EXPECTED_COUNTS: [usize; 10] = [9, 9, 9, 7, 9, 11, 11, 11, 9, 11];
    if out.len() >= MAX_GLOWS || !(0..=9).contains(&info.a) {
        return;
    }
    let ty = info.a as usize;
    if info.values.len() != EXPECTED_COUNTS[ty] {
        return;
    }
    let mut bytes = [0u8; 44];
    for (i, &word) in info.values.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&word.to_le_bytes());
    }
    let f32_at = |off: usize| -> f32 {
        f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
    };
    let p = [
        f32_at(0),
        f32_at(4),
        f32_at(8),
        f32_at(12),
        f32_at(16),
        f32_at(20),
    ];
    let two = ty >= 5;
    let small = ty == 3 || ty == 8;
    let name_off = if small { 16 } else { 24 };
    let name_end = if two {
        if small { 26 } else { 34 }
    } else {
        info.values.len() * 4
    };
    let name_slice = &bytes[name_off..name_end];
    let end = name_slice
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(name_slice.len());
    let Ok(mat_name) = std::str::from_utf8(&name_slice[..end]) else {
        return;
    };
    if mat_name.is_empty() {
        return;
    }

    let find_mat = |cid: ClusterId| -> Option<(ClusterId, usize)> {
        let cl = graph.cluster(cid)?;
        cl.materials
            .iter()
            .position(|m| m.name.eq_ignore_ascii_case(mat_name))
            .map(|idx| (cid, idx))
    };
    let Some((mat_cluster, mat_idx)) = find_mat(pkt.cluster).or_else(|| {
        graph
            .clusters()
            .iter()
            .find_map(|c| c.alive.then(|| find_mat(c.id)).flatten())
    }) else {
        return;
    };

    let (offset_near, offset_far) = if two {
        let off = if small { 26 } else { 34 };
        (f32_at(off), f32_at(off + 4))
    } else {
        (0.0, 0.0)
    };

    let v_pos = local_center.transform_point(&pkt.world_mat);
    let r1_sq = p[0] * p[0];
    let r2_sq = p[1] * p[1];
    let push_one = |out: &mut Vec<GlareEmitterDesc>,
                    kind: u8,
                    at: Vec3,
                    phase: f32,
                    sz_near: f32,
                    sz_far: f32,
                    rate: f32| {
        if out.len() >= MAX_GLOWS {
            return;
        }
        let max_sz = sz_near.abs().max(sz_far.abs()).max(1.0);
        out.push(GlareEmitterDesc {
            kind,
            cluster: mat_cluster,
            material_idx: mat_idx,
            view_idx: pkt.view_idx,
            fog_idx: pkt.fog_idx,
            mirror_parity: pkt.mirror_parity,
            eval_pos: at,
            anchor_pos: at,
            sphere: BoundingSphere::new(at, max_sz),
            spin_phase: phase,
            spin_rate: rate,
            dist_sq_far: r2_sq,
            dist_sq_near: r1_sq,
            size_far: sz_far,
            size_near: sz_near,
            offset_near,
            offset_far,
        });
    };

    let push_trail = |out: &mut Vec<GlareEmitterDesc>| {
        let d = Vec3::new(
            v_pos.x - cam_pos.x,
            v_pos.y - cam_pos.y,
            v_pos.z - cam_pos.z,
        );
        let dn = if d.length_sq() > 1e-8 {
            d.normalized()
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        const KS: [f32; 6] = [0.5, 1.0, 2.0, 0.5, 1.0, 2.0];
        const BKS: [f32; 6] = [0.5, 1.1, 1.8, 2.4, 3.0, 3.6];
        const RATE_MULS: [f32; 6] = [-1.0, 0.5, 0.75, -0.5, -0.75, 1.25];
        for i in 0..6 {
            let sign = if i < 3 { 1.0 } else { -1.0 };
            let off = KS[i] * sign;
            let q = Vec3::new(
                v_pos.x + dn.x * off,
                v_pos.y + dn.y * off,
                v_pos.z + dn.z * off,
            );
            push_one(out, 0, q, p[5] + BKS[i], p[2], p[3], p[4] * RATE_MULS[i]);
        }
    };

    match ty % 5 {
        0 => {
            push_one(out, 0, v_pos, p[5], p[2], p[3], p[4]);
            push_trail(out);
            push_one(out, 1, v_pos, 0.0, p[2] * 2.0, p[3] * 2.0, 1.0);
        }
        1 => push_one(out, 0, v_pos, p[5], p[2], p[3], p[4]),
        2 => {
            push_one(out, 0, v_pos, p[5], p[2], p[3], p[4]);
            push_trail(out);
        }
        3 => push_one(out, 1, v_pos, 0.0, p[2], p[3], 1.0),
        _ => {
            push_one(out, 0, v_pos, p[5], p[2], p[3], p[4]);
            push_one(out, 1, v_pos, 0.0, p[2] * 2.0, p[3] * 2.0, 1.0);
        }
    }
}
