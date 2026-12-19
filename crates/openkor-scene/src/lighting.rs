//! Headless D3D7-parity light compilation, 8-light priority ranking, Z-up-to-LH
//! camera view & Hor+ projection matrices, and linear fog/ambient descriptors
//! (`Renderer_PushLight`, `Render_SetCamera`, `Render_SetFog`, and `Render_SetAmbient`
//! in `src/engine/renderer.cpp:2485-2591, 3399-3440, 4389-4450`;
//! `Lights_Choose` in `src/truck/effects.cpp:5557-5620`).

use openkor_formats::b3d::B3dLightKind;
use openkor_formats::plm::Palette256;
use openkor_math::{Mat3x4, Vec3, safe_sqrt};

use crate::graph::{SceneGraph, SceneNodeKind};
use crate::ids::BoundingSphere;
use crate::overrides::LayeredOverrides;
use crate::visibility::{ScopedFogAmbient, ScopedLightInstance};

/// Maximum simultaneous hardware lights matching `openkor-render::MAX_SHADER_LIGHTS`.
pub const MAX_ACTIVE_LIGHTS: usize = 8;

/// Retail point/spot range numerator (`g_rl64b7c0 = 4.0` in `renderer.cpp:4429`).
const LIGHT_RANGE_NUM: f64 = 4.0;
const DIR_LIGHT_RANGE: f32 = 10_000.0;
/// `Render_SetCamera` Z-up -> D3D7 LH rotation (`-1.5707963f` = `0xbfc90fda`, `renderer.cpp:3436`).
const CAM_ROTX_NEG_HALF_PI: f32 = f32::from_bits(0xbfc9_0fda);

// Exact retail IEEE-754 constants from `Lights_Choose` (`effects.cpp:5557-5564`).
const CL_SPOT_BASE: f64 = f32::from_bits(0x40a0_0000) as f64; // 5.0
const CL_DIR_BASE: f64 = f32::from_bits(0x42e6_0000) as f64; // 115.0
const CL_LUM_B: f64 = f32::from_bits(0x3de1_47ae) as f64; // 0.11
const CL_LUM_G: f64 = f32::from_bits(0x3f17_0a3d) as f64; // 0.59
const CL_LUM_R: f64 = f32::from_bits(0x3e99_999a) as f64; // 0.30
const CL_LUM_SCALE: f64 = f32::from_bits(0x4120_0000) as f64; // 10.0
const CL_DIR_DIST_BONUS: f64 = f32::from_bits(0x4296_0000) as f64; // 75.0
const CL_FADE_SCALE: f64 = f32::from_bits(0x3ec8_c8c9) as f64; // 100.0 / 255.0

/// Direct3D 7 `D3DLIGHTTYPE` discriminants (`1=Point, 2=Spot, 3=Directional`),
/// matching both `openkor-render` and `EffLightSlot120::kind0` (`renderer.cpp:4422-4435`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum SceneLightType {
    Point = 1,
    Spot = 2,
    Directional = 3,
}

/// World-space D3D7-compatible light descriptor (`Renderer_PushLight` + `EffLightSlot120`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SceneLightDesc {
    pub light_type: SceneLightType,
    pub diffuse: [f32; 4],
    pub specular: [f32; 4],
    pub ambient: [f32; 4],
    pub position: Vec3,
    pub direction: Vec3,
    pub range: f32,
    pub falloff: f32,
    pub attenuation: [f32; 3],
    pub theta: f32,
    pub phi: f32,
    /// Retail `LightObj::i_72` fade/priority weight (`default = 70` in `Light_Init:126`).
    pub fader_priority: i32,
}

/// Compiled linear vertex fog + ambient state (`Render_SetFog` & `Render_SetAmbient`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CompiledFogAmbient {
    pub fog_enable: bool,
    pub fog_mode: u32,
    pub fog_start: f32,
    pub fog_end: f32,
    /// Packed `0x00RRGGBB` D3D7 fog color.
    pub fog_color_argb: u32,
    /// Packed `0xFFRRGGBB` D3D7 ambient color.
    pub ambient_color_argb: u32,
}

/// Transforms a `SceneNodeKind::Light` into a world-space [`SceneLightDesc`] matching
/// `Renderer_PushLight` (`renderer.cpp:4389-4450`).
#[must_use]
pub fn compile_scene_light(
    graph: &SceneGraph,
    inst: &ScopedLightInstance,
) -> Option<SceneLightDesc> {
    compile_scene_light_with_overrides(graph, LayeredOverrides::empty(), inst)
}

/// Like [`compile_scene_light`], honoring read-only [`LayeredOverrides`] for `enabled` (`i136`),
/// `alpha` (`color[3]`), and `rgb` (`extra[0..3]`).
#[must_use]
pub fn compile_scene_light_with_overrides(
    graph: &SceneGraph,
    overrides: LayeredOverrides<'_>,
    inst: &ScopedLightInstance,
) -> Option<SceneLightDesc> {
    let node = graph.node(inst.node)?;
    let SceneNodeKind::Light {
        i136,
        light_kind,
        pos,
        dir,
        color,
        cone_inner,
        cone_outer,
        extra,
        legacy_lamp,
        ..
    } = &node.kind
    else {
        return None;
    };
    let ov = overrides.light(inst.node);
    let eff_enabled = ov.and_then(|o| o.enabled).unwrap_or(*i136);
    if eff_enabled == 0 {
        return None;
    }

    let world_pos = pos.transform_point(&inst.world_mat);
    let world_dir = dir.transform_dir(&inst.world_mat);
    let k = f64::from(ov.and_then(|o| o.alpha).unwrap_or(color[3]));
    let base_rgb = ov
        .and_then(|o| o.rgb)
        .unwrap_or([extra[0], extra[1], extra[2]]);
    let rgb = [
        (f64::from(base_rgb[0]) * k) as f32,
        (f64::from(base_rgb[1]) * k) as f32,
        (f64::from(base_rgb[2]) * k) as f32,
        1.0,
    ];

    let (light_type, range) = match light_kind {
        B3dLightKind::Ambient => return None,
        B3dLightKind::Directional => (SceneLightType::Directional, DIR_LIGHT_RANGE),
        B3dLightKind::Point => (SceneLightType::Point, atten_range(color[2])),
        B3dLightKind::Spot => (SceneLightType::Spot, atten_range(color[2])),
    };

    // `Light_Read` (`scene.cpp:2585-2593`): non-legacy static lights set `i128` (`fader_priority`)
    // to `210` (`Directional`), `130` (`Spot`), and `70` (`Point`).
    let fader_priority = match (*legacy_lamp, light_type) {
        (false, SceneLightType::Directional) => 210,
        (false, SceneLightType::Spot) => 130,
        _ => 70,
    };

    Some(SceneLightDesc {
        light_type,
        diffuse: rgb,
        specular: rgb,
        ambient: [0.0, 0.0, 0.0, 1.0],
        position: world_pos,
        direction: world_dir,
        range,
        falloff: 1.0,
        attenuation: [color[0], color[1], color[2]],
        theta: *cone_inner,
        phi: (f64::from(*cone_outer) + f64::from(*cone_inner)) as f32,
        fader_priority,
    })
}

#[inline]
fn atten_range(att2: f32) -> f32 {
    let denom = safe_sqrt(f64::from(att2));
    if denom > 1e-9 {
        (LIGHT_RANGE_NUM / denom) as f32
    } else {
        DIR_LIGHT_RANGE
    }
}

/// Tests whether `light` can illuminate `world_sphere` (`Light_ReachesSphere`, `renderer.cpp:2599-2622`).
#[must_use]
pub fn light_reaches_sphere(light: &SceneLightDesc, world_sphere: BoundingSphere) -> bool {
    if light.light_type == SceneLightType::Directional {
        return true;
    }
    let dist = (light.position - world_sphere.center).length();
    dist <= f64::from(light.range) + f64::from(world_sphere.radius)
}

/// Computes the exact retail `Lights_Choose` priority score (`effects.cpp:5585-5605`).
///
/// Crucially branches on `SceneLightType` (`D3DLIGHTTYPE`: `1=Point, 2=Spot, 3=Directional`),
/// giving directional lights (sun/moon) `115.0 + (1.0 - dist_xy / far_clip) * 75.0` and
/// summing `Cl_Lum(diffuse) + Cl_Lum(specular) + Cl_Lum(ambient)`.
#[must_use]
pub fn score_light_priority(light: &SceneLightDesc, camera_pos: Vec3, far_clip: f64) -> f32 {
    let base = match light.light_type {
        SceneLightType::Point => 0.0,
        SceneLightType::Spot => CL_SPOT_BASE,
        SceneLightType::Directional => CL_DIR_BASE,
    };
    let mut pri = base + cl_lum(&light.diffuse) + cl_lum(&light.specular) + cl_lum(&light.ambient);
    if light.light_type == SceneLightType::Directional {
        let pf = pri as f32;
        let dx = f64::from(camera_pos.x) - f64::from(light.position.x);
        let dy = f64::from(camera_pos.y) - f64::from(light.position.y);
        let len = safe_sqrt(dx * dx + dy * dy);
        let far = if far_clip.abs() > 1e-6 { far_clip } else { 1.0 };
        pri = (1.0 - len / far) * CL_DIR_DIST_BONUS + f64::from(pf);
    }
    (f64::from(light.fader_priority) * CL_FADE_SCALE + pri) as f32
}

#[inline]
fn cl_lum(c: &[f32; 4]) -> f64 {
    (f64::from(c[2]) * CL_LUM_B + f64::from(c[1]) * CL_LUM_G + f64::from(c[0]) * CL_LUM_R)
        * CL_LUM_SCALE
}

/// Ranks `candidates` (capped at 255 matching `EffLightMgr`) and returns the top `<= 8`
/// lights in deterministic priority order (`Lights_Choose`, `effects.cpp:5579-5620`).
#[must_use]
pub fn choose_top_lights(
    candidates: &[SceneLightDesc],
    camera_pos: Vec3,
    far_clip: f64,
    max_lights: usize,
) -> Vec<SceneLightDesc> {
    let limit = max_lights.min(MAX_ACTIVE_LIGHTS);
    if limit == 0 || candidates.is_empty() {
        return Vec::new();
    }
    let mut scored: Vec<(f32, SceneLightDesc)> = candidates
        .iter()
        .take(255)
        .map(|&l| (score_light_priority(&l, camera_pos, far_clip), l))
        .collect();
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    scored.into_iter().take(limit).map(|(_, l)| l).collect()
}

/// Builds the column-major 4×4 D3D7 view matrix (`cam_view_mat * RotX(-pi/2) * Scale(1, 1, -1)`)
/// and optionally Hor+-widened `proj_mat` (`Render_SetCamera`, `renderer.cpp:3399-3440`).
#[must_use]
pub fn build_d3d_camera_matrices(
    cam_view_mat: &Mat3x4,
    proj_mat: &Mat3x4,
    near_z: f64,
    native_aspect: Option<f32>,
) -> ([f32; 16], Mat3x4) {
    let mut widened_proj = *proj_mat;
    if let Some(aspect) = native_aspect
        && near_z > 1e-4
        && aspect > 1.34
    {
        widened_proj.m[0] *= (4.0 / 3.0) / aspect;
    }

    let rot = Mat3x4::rotation_x(CAM_ROTX_NEG_HALF_PI);
    let scale = Mat3x4::scale(Vec3::new(1.0, 1.0, -1.0));
    let r = cam_view_mat.mul_mat(&rot).mul_mat(&scale);
    let m = &r.m;
    let view_4x4 = [
        m[0], m[1], m[2], 0.0, //
        m[3], m[4], m[5], 0.0, //
        m[6], m[7], m[8], 0.0, //
        m[9], m[10], m[11], 1.0,
    ];
    (view_4x4, widened_proj)
}

/// Compiles `ScopedFogAmbient` into D3D7 linear vertex fog & packed ambient colors
/// (`Render_SetFog` & `Render_SetAmbient`, `renderer.cpp:2485-2591`).
#[must_use]
pub fn compile_fog_ambient(scope: &ScopedFogAmbient, palette: &Palette256) -> CompiledFogAmbient {
    let amb_r = (scope.ambient[0].clamp(0.0, 1.0) * 255.0) as u32;
    let amb_g = (scope.ambient[1].clamp(0.0, 1.0) * 255.0) as u32;
    let amb_b = (scope.ambient[2].clamp(0.0, 1.0) * 255.0) as u32;
    let ambient_color_argb = 0xFF00_0000 | (amb_r << 16) | (amb_g << 8) | amb_b;

    if scope.fog_palette_idx >= 0 && (scope.fog_palette_idx as usize) < 256 {
        let c = palette.rgb[scope.fog_palette_idx as usize];
        let fog_color_argb = (u32::from(c[0]) << 16) | (u32::from(c[1]) << 8) | u32::from(c[2]);
        CompiledFogAmbient {
            fog_enable: true,
            fog_mode: 3, // D3DFOG_LINEAR
            fog_start: scope.fog_start as f32,
            fog_end: scope.fog_end as f32,
            fog_color_argb,
            ambient_color_argb,
        }
    } else {
        CompiledFogAmbient {
            fog_enable: false,
            fog_mode: 0,
            fog_start: scope.fog_start as f32,
            fog_end: scope.fog_end as f32,
            fog_color_argb: 0,
            ambient_color_argb,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choose_top_lights_keeps_directional_sun_above_headlights_and_points() {
        let mut lights = Vec::new();
        // 8 bright Spot headlights (`dltType = 2`, base = 5.0, no distance bonus)
        for i in 0..8 {
            lights.push(SceneLightDesc {
                light_type: SceneLightType::Spot,
                diffuse: [1.0, 1.0, 1.0, 1.0],
                specular: [1.0, 1.0, 1.0, 1.0],
                ambient: [0.0, 0.0, 0.0, 1.0],
                position: Vec3::new(i as f32, 2.0, 1.0),
                direction: Vec3::new(0.0, 1.0, 0.0),
                range: 80.0,
                falloff: 1.0,
                attenuation: [1.0, 0.0, 0.01],
                theta: 0.3,
                phi: 0.6,
                fader_priority: 70,
            });
        }
        // 2 Point lights (`dltType = 1`, base = 0.0)
        for _ in 0..2 {
            lights.push(SceneLightDesc {
                light_type: SceneLightType::Point,
                ..lights[0]
            });
        }
        // 1 Directional Sun (`dltType = 3`, base = 115.0 + distance bonus ~75.0)
        let sun = SceneLightDesc {
            light_type: SceneLightType::Directional,
            diffuse: [0.8, 0.8, 0.8, 1.0],
            specular: [0.8, 0.8, 0.8, 1.0],
            position: Vec3::new(0.0, 0.0, 500.0),
            range: DIR_LIGHT_RANGE,
            ..lights[0]
        };
        lights.push(sun);

        let top = choose_top_lights(&lights, Vec3::ZERO, 1000.0, MAX_ACTIVE_LIGHTS);
        assert_eq!(top.len(), 8);
        assert_eq!(
            top[0].light_type,
            SceneLightType::Directional,
            "directional sun MUST rank #1 above spot headlights and point lights"
        );
        assert!(
            top[1..]
                .iter()
                .all(|l| l.light_type == SceneLightType::Spot)
        );

        // Verify `compile_scene_light` assigns `Light_Read` priorities (`210` / `130` / `70`).
        let mut g = SceneGraph::new();
        let clu = g.add_empty_cluster("lt");
        for (kind, legacy, expected_prio) in [
            (B3dLightKind::Directional, false, 210),
            (B3dLightKind::Spot, false, 130),
            (B3dLightKind::Point, false, 70),
            (B3dLightKind::Spot, true, 70),
        ] {
            let nid = g.insert_node(crate::graph::SceneNode {
                id: crate::ids::NodeId(0),
                cluster: clu,
                alive: true,
                name: String::new(),
                raw_kind: 31,
                parent: None,
                flags: 0,
                sphere: BoundingSphere::default(),
                slots: Vec::new(),
                kind: SceneNodeKind::Light {
                    i136: 1,
                    global_pass: false,
                    light_kind: kind,
                    pos: Vec3::ZERO,
                    dir: Vec3::AXIS_Y,
                    color: [1.0, 0.0, 0.01, 1.0],
                    cone_inner: 0.2,
                    cone_outer: 0.4,
                    extra: [1.0, 1.0, 1.0],
                    legacy_lamp: legacy,
                },
            });
            let desc = compile_scene_light(
                &g,
                &ScopedLightInstance {
                    node: nid,
                    cluster: clu,
                    world_mat: Mat3x4::IDENTITY,
                },
            )
            .expect("light desc");
            assert_eq!(desc.fader_priority, expected_prio);
        }
    }

    #[test]
    fn zup_to_d3d7_lh_camera_and_hor_plus_aspect_match_render_set_camera() {
        let proj = Mat3x4::from_array([
            1.0,
            0.0,
            0.0, //
            0.0,
            1.0,
            0.0, //
            0.0,
            0.0,
            1.333_333_4, //
            0.0,
            0.0,
            0.0,
        ]);
        let (view4, wide_proj) =
            build_d3d_camera_matrices(&Mat3x4::IDENTITY, &proj, 1.0, Some(16.0 / 9.0));
        // Identity Z-up camera maps `+Y` (world forward) -> `+Z` (D3D7 depth) and `+Z` (world up) -> `+Y`!
        let fwd_y_to_z = view4[6]; // row 1 (`+Y`), z component (`view4[4..8]` = `[0, 0, 1, 0]`)
        let up_z_to_y = view4[9]; // row 2 (`+Z`), y component (`view4[8..12]` = `[0, 1, 0, 0]`)
        assert!((fwd_y_to_z - 1.0).abs() < 1e-5, "view4={view4:?}");
        assert!((up_z_to_y - 1.0).abs() < 1e-5, "view4={view4:?}");
        // Hor+ scales `proj[0]` by `(4/3) / (16/9) = 0.75`.
        assert!((wide_proj.m[0] - 0.75).abs() < 1e-5);
    }
}
