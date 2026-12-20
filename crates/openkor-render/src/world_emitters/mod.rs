//! Reusable pure-Rust visual emitters for Hard Truck 2 world subsystems:
//! - [`TerrainRenderer`]: `terrain0..2.raw` 3×3 tile heightfield (`459.4` `ter000`/`ter100`
//!   split, front CCW winding, and `openkor-terrain` foliage billboards).
//! - [`MarineRenderer`]: `openkor-marine` animated wave grid (`X[-2650..1850], Y[2500..4500]`),
//!   2-stage `mat_sea0`/`mat_refl_water`, `mat_horizon`, and opaque `"zero"` foam `PointList`.
//! - [`WeatherVisuals`]: `Day`/`Sunset`/`Night`/`Rain`/`Storm` sky/fog/palette-8/switch
//!   presets, directional sun/moon lighting, and `"flash"` lightning billboard quads.
//! - [`VehicleVisuals`]: `*BoothSpace`-discovered `COMMON/TRUCKS.B3D` vehicles with animated
//!   wheels, cab rock, headlight spotlights, and glare cones.

use crate::engine::RenderEngine;
use crate::formats_upload::SceneAssetBank;
use crate::pixels::unpack_d3d_argb;
use crate::scene_submit::{
    FrameRenderParams, apply_compiled_material_to_draw_state, map_scene_light,
};
use crate::types::{
    BlendFactor, CompareFunc, CullMode, Draw3DState, FillMode, LogicalViewport, MAX_SHADER_LIGHTS,
    MaterialDesc, PixelViewport, PrimitiveType, StageState,
};
use openkor_marine::particles::MarineRand;
use openkor_math::Vec3;
use openkor_scene::{
    BoundingSphere, ClusterId, MaterialCaps, SceneGraph, SceneLightDesc, SceneMaterial,
    ScopedFogAmbient, VisibilityCamera, choose_top_lights, compile_material_state,
    light_reaches_sphere,
};
use openkor_vfs::Vfs;

mod marine;
mod precipitation;
mod terrain;
mod vehicles;
mod weather;

#[cfg(test)]
mod tests;

pub use marine::{
    MarineRenderer, SEA_BASE_Z, SEA_EXCLUDE_MAX_X, SEA_EXCLUDE_MAX_Y, SEA_MAX_X, SEA_MAX_Y,
    SEA_MIN_X, SEA_MIN_Y,
};
pub use precipitation::{
    PrecipitationLiveInput, PrecipitationVisuals, WindParticlesLiveInput, WindParticlesVisuals,
    rgb_to_hsl_mod,
};
pub use terrain::{TERRAIN_GRID_BOUNDS, TERRAIN_SPLIT_HEIGHT, TerrainRenderer};
pub use vehicles::{
    CabDashboardParts, ChasePanelParts, ClusteredVehicleLight, CompiledWorldVehicle,
    DiscoveredVehicleModel, VehicleCarParts, VehicleInstancePose, VehicleLampGeometry,
    VehicleLightRole, VehicleVisuals, WorldVehicleRenderDesc, append_tree_shadow_quad,
    compute_chase_panel_local_offset, compute_odometer_digits, project_vehicle_shadow_quad,
    resolve_cab_dashboard_parts, resolve_chase_panel_parts, retail_tree_shadow_spec,
};
pub use weather::{
    WeatherFrameOutput, WeatherGraphBackup, WeatherLiveParams, WeatherPreset, WeatherVisuals,
    build_storm_lightning_directional_light, compute_hemisphere_ambient,
};

/// Deterministic 15-bit LCG (`0..=32767`) for reproducible terrain normals, noise, and sea foam.
#[derive(Debug, Clone, Copy)]
struct DetRng(u32);

impl DetRng {
    const fn new(seed: u32) -> Self {
        Self(seed)
    }

    fn next_i32(&mut self) -> i32 {
        self.0 = self.0.wrapping_mul(214_013).wrapping_add(2_531_011);
        ((self.0 >> 16) & 0x7FFF) as i32
    }
}

impl MarineRand for DetRng {
    fn rand_i32(&mut self) -> i32 {
        self.next_i32()
    }
}

/// Shared camera/lighting context passed to [`TerrainRenderer::render`] and [`MarineRenderer::render`].
#[derive(Debug, Clone, Copy)]
pub struct WorldEmitterCamera<'a> {
    pub camera: &'a VisibilityCamera,
    pub camera_world_pos: Vec3,
    pub camera_yaw: f32,
    pub fog_scope: ScopedFogAmbient,
    pub global_lights: &'a [SceneLightDesc],
    pub frame_time_secs: f64,
    pub params: FrameRenderParams,
}

fn find_material_idx(graph: &SceneGraph, cluster: ClusterId, name: &str) -> Option<usize> {
    graph
        .cluster(cluster)?
        .materials
        .iter()
        .position(|m| m.name.eq_ignore_ascii_case(name))
}

fn rank_lights_for_sphere(
    candidates: &[SceneLightDesc],
    world_sphere: BoundingSphere,
    camera_pos: Vec3,
    far_clip: f64,
) -> Vec<SceneLightDesc> {
    let reaching: Vec<SceneLightDesc> = candidates
        .iter()
        .copied()
        .filter(|l| light_reaches_sphere(l, world_sphere))
        .collect();
    choose_top_lights(&reaching, camera_pos, far_clip, MAX_SHADER_LIGHTS)
}

#[allow(clippy::too_many_arguments)]
pub fn build_named_material_draw_state(
    engine: &mut RenderEngine,
    assets: &mut SceneAssetBank,
    graph: &SceneGraph,
    cluster: ClusterId,
    mat_name: &str,
    lit: bool,
    fallback_diffuse: [f32; 4],
    cull_mode: CullMode,
    dev_vp: &openkor_scene::DeviceViewportProjection,
    view_4x4: [f32; 16],
    fog_amb: &openkor_scene::CompiledFogAmbient,
    lights: &[SceneLightDesc],
    params: &FrameRenderParams,
    vfs: Option<&dyn Vfs>,
) -> Draw3DState {
    let pal = assets.palette_for_cluster(cluster);
    let materials: &[SceneMaterial] = graph
        .cluster(cluster)
        .map_or(&[], |c| c.materials.as_slice());

    let compiled_mat = find_material_idx(graph, cluster, mat_name).and_then(|idx| {
        compile_material_state(
            materials,
            idx,
            lit,
            0,
            255,
            false,
            fog_amb.fog_enable,
            None,
            &pal,
            MaterialCaps::default(),
            |tidx| assets.tex_meta(cluster, tidx),
        )
    });

    let mut st = Draw3DState {
        primitive: PrimitiveType::TriangleList,
        is_rhw: false,
        has_normal: lit,
        has_diffuse: true,
        has_specular: false,
        pixel_viewport: PixelViewport {
            x: dev_vp.rect[0],
            y: dev_vp.rect[1],
            width: dev_vp.rect[2],
            height: dev_vp.rect[3],
            min_depth: 0.0,
            max_depth: 1.0,
        },
        logical_viewport: LogicalViewport::new(
            0.0,
            0.0,
            params.logical_size.0.max(1) as f32,
            params.logical_size.1.max(1) as f32,
        ),
        world_matrix: StageState::identity_matrix(),
        view_matrix: view_4x4,
        proj_matrix: dev_vp.proj_4x4,
        z_enable: true,
        z_write_enable: true,
        z_func: CompareFunc::LessEqual,
        cull_mode,
        fill_mode: if params.wireframe {
            FillMode::Wireframe
        } else {
            FillMode::Solid
        },
        alpha_blend_enable: false,
        src_blend: BlendFactor::SrcAlpha,
        dst_blend: BlendFactor::InvSrcAlpha,
        color_key_enable: true,
        lighting_enable: lit,
        color_vertex: !lit,
        diff_mat_src: u32::from(!lit),
        amb_mat_src: 0,
        emis_mat_src: 0,
        global_ambient: unpack_d3d_argb(fog_amb.ambient_color_argb),
        material: MaterialDesc {
            diffuse: fallback_diffuse,
            ambient: if lit { fallback_diffuse } else { [0.0; 4] },
            emissive: [0.0; 4],
        },
        fog_enable: !params.fog_override_disabled && fog_amb.fog_enable,
        fog_mode: fog_amb.fog_mode,
        fog_start: fog_amb.fog_start,
        fog_end: fog_amb.fog_end,
        fog_density: 1.0,
        fog_color: unpack_d3d_argb(fog_amb.fog_color_argb | 0xFF00_0000),
        specular_enable: false,
        tex_factor: [1.0, 1.0, 1.0, 1.0],
        semantic_material: assets.semantic_material_by_name(cluster, mat_name),
        ..Draw3DState::default()
    };

    if lit {
        let count = lights.len().min(MAX_SHADER_LIGHTS);
        st.light_count = count;
        for (dst, src) in st.lights.iter_mut().zip(lights.iter().take(count)) {
            *dst = map_scene_light(src);
        }
    }

    if let Some(cm) = compiled_mat {
        apply_compiled_material_to_draw_state(
            &mut st,
            engine,
            assets,
            graph,
            cluster,
            &cm,
            params.fog_override_disabled,
            vfs,
        );
    } else {
        st.stages[0].color_op = 2; // SELECTARG1 DIFFUSE
        st.stages[0].color_arg1 = 0;
        st.stages[0].alpha_op = 2;
        st.stages[0].alpha_arg1 = 0;
        st.stages[1].color_op = 1; // DISABLE
        st.stages[1].alpha_op = 1;
    }

    st
}

/// Retail `Cab_Update` (`src/truck/vehicle.cpp:1162-1168`) interior cabin daylight
/// ambient factor: `sin(hour * pi / 24)^2 * 0.5 + 0.5` (`0.5` at midnight, `1.0` at noon).
#[must_use]
pub fn retail_cab_daylight_scale(weather_hour: f64) -> f64 {
    let t = (weather_hour * (core::f64::consts::PI / 24.0)).sin();
    t * t * 0.5 + 0.5
}

/// All 23 retail effect switches & density scales computed by `Effects_FromSettings`
/// (`src/truck/effects.cpp:6225-6252`, `g_wq696030..696088`) from `TRUCK.INI` `grf` and `dtl` (`0..=100`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectsQualityTable {
    /// `g_wq696030`: `a > 0.0 && b > 0.0` (wheel dust `Fx_WheelDust`).
    pub wheel_dust: bool,
    /// `g_wq69604c`: `a > 0.0 && b > 0.0` (basic particle FX).
    pub basic_fx: bool,
    /// `g_wq696068`: `a > 0.0 && b > 0.0` (Layer 1 road headlight beams `Fx_Beam`).
    pub road_headlight_beams: bool,
    /// `g_wq69607c`: `a > 0.2 && b > 0.8` (Layer 3 volumetric light cones).
    pub volumetric_cones_hi: bool,
    /// `g_wq696038`: `a > 0.2 && b > 0.8` (wind debris / dust billows `CWindDebris`).
    pub wind_debris: bool,
    /// `g_wq696048`: `a` (`grf * 0.01`).
    pub scale_grf_48: f32,
    /// `g_wq696034`: `a > 0.0 && b > 0.2` (vehicle & tree shadows `Fx_CarShadows`).
    pub car_shadows: bool,
    /// `g_wq696054`: `a > 0.0 && b > 0.2` (related ground decals).
    pub decals: bool,
    /// `g_wq69603c`: `a > 0.2 && b > 0.8` (wind-blown leaves `leave01..04`).
    pub wind_leaves: bool,
    /// `g_wq69606c`: `b` (`dtl * 0.01`).
    pub scale_dtl_6c: f32,
    /// `g_wq696088`: `a > 0.2 && b > 0.5` (extended light glares).
    pub glare_ext: bool,
    /// `g_wq696050`: `a > 0.2 && b > 0.8` (volumetric cone puffs `Car_ScrapeSparks`).
    pub volumetric_cones: bool,
    /// `g_wq696084`: `a > 0.2 && b > 0.5` (extended weather FX).
    pub weather_fx_ext: bool,
    /// `g_wq696060`: `a > 0.5 && b > 0.5` (road rain drops `CDrops`).
    pub road_drops: bool,
    /// `g_wq696080`: `a > 0.5 && b > 0.5` (water/sea rain drops `CDrops`).
    pub water_drops: bool,
    /// `g_wq696044`: `a > 0.5 && b > 0.2` (skidmarks `trace0`/`trace1` & extra glares).
    pub skidmarks: bool,
    /// `g_wq696064`: `a > 0.5 && b > 0.5` (surface reflections).
    pub reflections: bool,
    /// `g_wq696070`: `a > 0.2 && b > 0.2` (vapor / braking smoke `Effect_NewVapor`).
    pub vapor_smoke: bool,
    /// `g_wq696040`: `a > 0.5 && b > 0.5` (maximum-tier FX).
    pub max_fx: bool,
    /// `g_wq696074`: `a` (`grf * 0.01`).
    pub scale_grf_74: f32,
    /// `g_wq69605c`: `a` (`grf * 0.01`).
    pub scale_grf_5c: f32,
    /// `g_wq696078`: `a` (`grf * 0.01`).
    pub scale_grf_78: f32,
    /// `g_wq696058`: constant `1.0`.
    pub always_one: f32,
}

impl EffectsQualityTable {
    /// Evaluates all 23 switches matching `Effects_FromSettings` (`effects.cpp:6225-6252`).
    #[must_use]
    pub fn from_settings(grf: i16, dtl: i16) -> Self {
        const SCALE: f64 = f32::from_bits(0x3c23_d70a) as f64; // 0.01f
        const T_00: f64 = 0.0;
        const T_20: f64 = f32::from_bits(0x3e4c_cccd) as f64; // 0.2f
        const T_50: f64 = 0.5;
        const T_80: f64 = f32::from_bits(0x3f4c_cccd) as f64; // 0.8f
        let a = f64::from(grf) * SCALE;
        let b = f64::from(dtl) * SCALE;
        Self {
            wheel_dust: a > T_00 && b > T_00,
            basic_fx: a > T_00 && b > T_00,
            road_headlight_beams: a > T_00 && b > T_00,
            volumetric_cones_hi: a > T_20 && b > T_80,
            wind_debris: a > T_20 && b > T_80,
            scale_grf_48: a as f32,
            car_shadows: a > T_00 && b > T_20,
            decals: a > T_00 && b > T_20,
            wind_leaves: a > T_20 && b > T_80,
            scale_dtl_6c: b as f32,
            glare_ext: a > T_20 && b > T_50,
            volumetric_cones: a > T_20 && b > T_80,
            weather_fx_ext: a > T_20 && b > T_50,
            road_drops: a > T_50 && b > T_50,
            water_drops: a > T_50 && b > T_50,
            skidmarks: a > T_50 && b > T_20,
            reflections: a > T_50 && b > T_50,
            vapor_smoke: a > T_20 && b > T_20,
            max_fx: a > T_50 && b > T_50,
            scale_grf_74: a as f32,
            scale_grf_5c: a as f32,
            scale_grf_78: a as f32,
            always_one: 1.0,
        }
    }
}
