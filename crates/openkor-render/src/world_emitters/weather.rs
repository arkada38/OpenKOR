use crate::engine::RenderEngine;
use crate::formats_upload::SceneAssetBank;
use crate::types::{BlendFactor, CullMode, LightDesc, LightType, RenderError, Vertex3D};
use openkor_math::{Mat3x4, Vec3};
use openkor_scene::{
    ClusterId, EnvFogOverride, MatrixApplyMode, NodeId, PortalViewState, SceneGraph,
    SceneLightDesc, SceneLightType, SceneNodeKind, SceneOverrides, ScopedFogAmbient,
    build_d3d_camera_matrices, compile_fog_ambient,
};
use openkor_vfs::Vfs;

use super::{WorldEmitterCamera, build_named_material_draw_state};

// ============================================================================
// WeatherVisuals
// ============================================================================

/// Visual time-of-day / weather presets for [`WeatherVisuals`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WeatherPreset {
    Day,
    Sunset,
    Night,
    Rain,
    Storm,
}

impl WeatherPreset {
    #[must_use]
    pub const fn next(self) -> Self {
        match self {
            Self::Day => Self::Sunset,
            Self::Sunset => Self::Night,
            Self::Night => Self::Rain,
            Self::Rain => Self::Storm,
            Self::Storm => Self::Day,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Day => "Day",
            Self::Sunset => "Sunset",
            Self::Night => "Night",
            Self::Rain => "Rain",
            Self::Storm => "Storm",
        }
    }
}

/// Live simulated weather parameters supplied by `NativeWorldHost` (`WeatherRuntime::step_frame`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherLiveParams {
    pub fog_palette_rgb: [u8; 3],
    /// Upper sky clear color (`WEATHER.INI` `sunsky_*`, normalized `[0, 1]`).
    pub sky_color_rgb: [f32; 3],
    pub env_amb_rgb: [f32; 3],
    /// Sky-dome ambient RGB (`sky_env` `d72/d80/d88`).
    pub sky_amb_rgb: [f32; 3],
    /// Sky-dome scaled near/far fog (`sky_env` `d56/d64`).
    pub sky_fog_d56: f64,
    pub sky_fog_d64: f64,
    pub fog_start: f64,
    pub fog_end: f64,
    pub sun_light_rgb: [f32; 3],
    pub sun_light_bright: i32,
    pub sun_light_alpha: f32,
    /// Sky-dome fill (`sky_lamp`) and cloud rim (`sky_lamp1`) light colors.
    pub fill_light_rgb: [f32; 3],
    pub rim_light_rgb: [f32; 3],
    /// Night moon light (`moon_lamp`).
    pub amb_light_rgb: [f32; 3],
    pub amb_light_bright: i32,
    /// Star dome Y rotation (`sky_space`, `Weather_Frame`).
    pub star_dome_rot_y: f32,
    pub sun_dir: Vec3,
    pub switch_states: [i32; 16],
    pub is_night: bool,
    pub raining: bool,
    pub lightning_flash: bool,
    /// Retail `SkyDomeKey` region index (`0` = `gr_main`, `1` = `gr_mount`).
    pub sky_idx: i32,
    /// Retail `daylight.root_palette_grey` applied to shared palette entry 4 (`weather.cpp:1144`).
    pub root_palette_grey: u8,
    /// Live rain stillness in `[0.0, 1.0]` modulating `mat_refl_road` `reflect = stillness * 0.2`.
    pub stillness: f32,
    /// Live weather wave value in `[0.0, 1.0]` driving `"skyMirrorKey"` switches (`Copter_OnModuleLoad`).
    pub wave_value: f32,
    /// Retail `Effects_FromSettings` `g_wq696064` road-surface reflections gate (`grf > 50 && dtl > 50`).
    pub reflections_enabled: bool,
    /// Deviation DEV-037: when Phase 5 dynamic cubemap/wet-road reflections are active, suppress
    /// retail's flat static `mat_refl_road` planar sky-stretch so wet roads do not double-reflect.
    pub dynamic_reflections_active: bool,
    /// Camera world pose applied to `"Observer"` (parent of `"sun_s0"` in `COMMON.B3D`).
    pub observer_world_mat: Option<Mat3x4>,
    /// Precomputed retail `Sun_FlareStep` (`sun_g0`/`sun_g1`/`sun_s0..sun_s8`) state.
    pub sun_flare_hide_all: bool,
    pub sun_flare_mat: Option<Mat3x4>,
    pub sun_flare_glow1_hidden: bool,
    pub sun_flare_ring_offsets: [[f32; 3]; 8],
    pub sun_flare_ring_count: usize,
}

impl Default for WeatherLiveParams {
    fn default() -> Self {
        Self {
            fog_palette_rgb: [138, 178, 224],
            sky_color_rgb: [138.0 / 255.0, 178.0 / 255.0, 224.0 / 255.0],
            env_amb_rgb: [0.52, 0.54, 0.58],
            sky_amb_rgb: [0.46, 0.56, 0.72],
            sky_fog_d56: 260.0 / 15.0,
            sky_fog_d64: 1150.0 / 15.0,
            fog_start: 260.0,
            fog_end: 1150.0,
            sun_light_rgb: [0.96, 0.94, 0.88],
            sun_light_bright: 1,
            sun_light_alpha: 1.0,
            fill_light_rgb: [0.54, 0.70, 0.88],
            rim_light_rgb: [0.92, 0.92, 0.90],
            amb_light_rgb: [0.0, 0.0, 0.0],
            amb_light_bright: 0,
            star_dome_rot_y: 0.0,
            sun_dir: Vec3::new(0.42, 0.35, -0.84).normalized(),
            switch_states: [0; 16],
            is_night: false,
            raining: false,
            lightning_flash: false,
            sky_idx: 0,
            root_palette_grey: 255,
            stillness: 0.0,
            wave_value: 0.0,
            reflections_enabled: true,
            dynamic_reflections_active: false,
            observer_world_mat: None,
            sun_flare_hide_all: true,
            sun_flare_mat: None,
            sun_flare_glow1_hidden: true,
            sun_flare_ring_offsets: [[0.0; 3]; 8],
            sun_flare_ring_count: 0,
        }
    }
}

/// Saved `SceneGraph` weather switch/visibility/sky-node state captured before
/// [`WeatherVisuals::apply_live`] so presentation passes restore exact pre-render graph state.
#[derive(Debug, Clone, Default)]
pub struct WeatherGraphBackup {
    switches: Vec<(NodeId, i32)>,
    hidden_flags: Vec<(NodeId, bool)>,
    env_fogs: Vec<(NodeId, f64, f64, f64, f64, f64, i32)>,
    lights: Vec<(NodeId, i32, f32, [f32; 3])>,
    matrices: Vec<(NodeId, Mat3x4)>,
    material_reflects: Vec<(ClusterId, usize, f32, u32)>,
    road_material_colors: Vec<(ClusterId, usize, i32)>,
    prev_palette4: Option<[u8; 3]>,
}

impl WeatherGraphBackup {
    /// Restores all weather nodes and material reflectivity touched during [`WeatherVisuals::apply_live`].
    pub fn restore(self, graph: &mut SceneGraph) {
        self.restore_inner(graph, None);
    }

    /// Restores all weather nodes, material reflectivity, and shared palette slot 4.
    pub fn restore_with_assets(self, graph: &mut SceneGraph, assets: &mut SceneAssetBank) {
        self.restore_inner(graph, Some(assets));
    }

    fn restore_inner(self, graph: &mut SceneGraph, assets: Option<&mut SceneAssetBank>) {
        if let (Some(a), Some(rgb)) = (assets, self.prev_palette4) {
            a.set_shared_palette_entry(4, rgb);
        }
        if !self.material_reflects.is_empty() {
            graph.restore_material_reflect(&self.material_reflects);
        }
        if !self.road_material_colors.is_empty() {
            graph.restore_material_colors(&self.road_material_colors);
        }
        for (id, slot) in self.switches {
            let _ = graph.restore_switch_slot(id, slot);
        }
        for (id, hidden) in self.hidden_flags {
            let _ = graph.set_node_hidden(id, hidden);
        }
        for (id, d56, d64, d72, d80, d88, i96) in self.env_fogs {
            if let Some(node) = graph.node_mut(id)
                && let SceneNodeKind::EnvFog {
                    d56: nd56,
                    d64: nd64,
                    d72: nd72,
                    d80: nd80,
                    d88: nd88,
                    i96: ni96,
                } = &mut node.kind
            {
                *nd56 = d56;
                *nd64 = d64;
                *nd72 = d72;
                *nd80 = d80;
                *nd88 = d88;
                *ni96 = i96;
            }
        }
        for (id, i136, alpha, extra) in self.lights {
            if let Some(node) = graph.node_mut(id)
                && let SceneNodeKind::Light {
                    i136: ni136,
                    color,
                    extra: nextra,
                    ..
                } = &mut node.kind
            {
                *ni136 = i136;
                color[3] = alpha;
                *nextra = extra;
            }
        }
        for (id, mat) in self.matrices.into_iter().rev() {
            let _ = graph.apply_matrix(id, mat, MatrixApplyMode::Overwrite, true);
        }
    }
}

/// Output frame lighting, sky, fog, and optional lightning flash produced by [`WeatherVisuals`].
#[derive(Debug, Clone)]
pub struct WeatherFrameOutput {
    pub preset: WeatherPreset,
    pub sky_clear_color: [f32; 4],
    pub sky_idx: i32,
    pub fog_scope: ScopedFogAmbient,
    pub directional_light: SceneLightDesc,
    pub lightning_flash_active: bool,
}

/// Pure-Rust weather/time-of-day visual controller driving `COMMON.B3D` weather nodes
/// (`sun_gr`, `moon_gr`, `sky_sw`, `rain_key`, `rain_node`, `ILLUM_LEVEL_00..15`),
/// shared palette index `8`, directional sun/moon lighting, and `"flash"` lightning quads.
#[derive(Debug, Clone)]
pub struct WeatherVisuals {
    pub preset: WeatherPreset,
}

impl Default for WeatherVisuals {
    fn default() -> Self {
        Self {
            preset: WeatherPreset::Day,
        }
    }
}

impl WeatherVisuals {
    #[must_use]
    pub const fn new(preset: WeatherPreset) -> Self {
        Self { preset }
    }

    pub fn cycle_preset(&mut self) -> WeatherPreset {
        self.preset = self.preset.next();
        self.preset
    }

    /// Applies the active preset to `SceneGraph` weather switches/visibility and `SceneAssetBank`'s
    /// shared palette index `8`, returning the compiled sky/fog/directional-light snapshot.
    pub fn apply(
        &self,
        graph: &mut SceneGraph,
        assets: &mut SceneAssetBank,
        time_secs: f64,
    ) -> WeatherFrameOutput {
        let storm_phase = (time_secs * 0.4).fract();
        let lightning_flash = self.preset == WeatherPreset::Storm && storm_phase < 0.08;

        let (
            sky_rgb,
            ambient,
            fog_start,
            fog_end,
            sky_idx,
            light_dir,
            light_rgb,
            raining,
            night_illum,
        ) = match self.preset {
            WeatherPreset::Day => (
                [138u8, 178u8, 224u8],
                [0.52f32, 0.54, 0.58],
                260.0f64,
                1150.0f64,
                0i32,
                Vec3::new(0.42, 0.35, -0.84).normalized(),
                [0.96f32, 0.94, 0.88],
                false,
                0usize,
            ),
            WeatherPreset::Sunset => (
                [210, 132, 92],
                [0.44, 0.32, 0.28],
                200.0,
                950.0,
                1,
                Vec3::new(0.86, 0.28, -0.42).normalized(),
                [1.0, 0.68, 0.42],
                false,
                8,
            ),
            WeatherPreset::Night => (
                [16, 22, 42],
                [0.14, 0.16, 0.24],
                120.0,
                620.0,
                2,
                Vec3::new(-0.35, 0.30, -0.88).normalized(),
                [0.24, 0.30, 0.46],
                false,
                16,
            ),
            WeatherPreset::Rain => (
                [96, 108, 122],
                [0.36, 0.38, 0.42],
                110.0,
                540.0,
                3,
                Vec3::new(0.25, 0.20, -0.94).normalized(),
                [0.52, 0.56, 0.62],
                true,
                10,
            ),
            WeatherPreset::Storm => (
                [42, 48, 64],
                [0.22, 0.24, 0.30],
                85.0,
                420.0,
                3,
                Vec3::new(-0.20, 0.25, -0.94).normalized(),
                [0.34, 0.38, 0.48],
                true,
                16,
            ),
        };

        let switch_states = core::array::from_fn(|i| i32::from(i < night_illum));
        let sky_rgb_f = [
            f32::from(sky_rgb[0]) * (1.0 / 255.0),
            f32::from(sky_rgb[1]) * (1.0 / 255.0),
            f32::from(sky_rgb[2]) * (1.0 / 255.0),
        ];
        let is_night = self.preset == WeatherPreset::Night;
        let _ = sky_idx;
        let params = WeatherLiveParams {
            fog_palette_rgb: sky_rgb,
            sky_color_rgb: sky_rgb_f,
            env_amb_rgb: ambient,
            sky_amb_rgb: ambient,
            sky_fog_d56: fog_start / 15.0,
            sky_fog_d64: fog_end / 15.0,
            fog_start,
            fog_end,
            // `SkyDomeKey` only defines region slots `1 = gr_main` (`sky_idx = 0`) and
            // `2 = gr_mount` (`sky_idx = 1`); time-of-day drives `sky_env`/`sky_lamp*`.
            sky_idx: 0,
            sun_dir: light_dir,
            sun_light_rgb: light_rgb,
            sun_light_bright: i32::from(!is_night),
            sun_light_alpha: 1.0,
            fill_light_rgb: sky_rgb_f,
            rim_light_rgb: light_rgb,
            amb_light_rgb: if is_night { light_rgb } else { [0.0; 3] },
            amb_light_bright: i32::from(is_night),
            star_dome_rot_y: 0.0,
            raining,
            is_night,
            lightning_flash,
            switch_states,
            ..WeatherLiveParams::default()
        };
        let (mut out, _) = Self::apply_live(graph, assets, &params);
        out.preset = self.preset;
        out
    }

    /// Applies live simulated weather parameters from `NativeWorldHost` to `SceneGraph` weather
    /// nodes and `SceneAssetBank` palette entry `8`, returning both the compiled frame output and
    /// a [`WeatherGraphBackup`] to restore the `SceneGraph` losslessly after rendering.
    pub fn apply_live(
        graph: &mut SceneGraph,
        assets: &mut SceneAssetBank,
        params: &WeatherLiveParams,
    ) -> (WeatherFrameOutput, WeatherGraphBackup) {
        const ILLUM_LEVEL_NAMES: [&str; 16] = [
            "ILLUM_LEVEL_00",
            "ILLUM_LEVEL_01",
            "ILLUM_LEVEL_02",
            "ILLUM_LEVEL_03",
            "ILLUM_LEVEL_04",
            "ILLUM_LEVEL_05",
            "ILLUM_LEVEL_06",
            "ILLUM_LEVEL_07",
            "ILLUM_LEVEL_08",
            "ILLUM_LEVEL_09",
            "ILLUM_LEVEL_10",
            "ILLUM_LEVEL_11",
            "ILLUM_LEVEL_12",
            "ILLUM_LEVEL_13",
            "ILLUM_LEVEL_14",
            "ILLUM_LEVEL_15",
        ];

        let clamp01 = |v: f32| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        let mut sky_rgb = params.fog_palette_rgb;
        let mut sky_clear = [
            clamp01(params.sky_color_rgb[0]),
            clamp01(params.sky_color_rgb[1]),
            clamp01(params.sky_color_rgb[2]),
            1.0,
        ];
        let mut ambient = [
            f64::from(clamp01(params.env_amb_rgb[0])),
            f64::from(clamp01(params.env_amb_rgb[1])),
            f64::from(clamp01(params.env_amb_rgb[2])),
        ];
        if params.lightning_flash {
            sky_rgb = [235, 235, 255];
            sky_clear = [235.0 / 255.0, 235.0 / 255.0, 1.0, 1.0];
            ambient = [0.9, 1.0, 1.0];
        }

        // Retail `Weather_ApplySky`: `fog_start` / `fog_end` can arrive swapped (`FogFar`/`FogNear`),
        // so normalize to `near < far` with finite floor to avoid inverted or zero-width fog.
        let raw_a = if params.fog_start.is_finite() && params.fog_start > 0.0 {
            params.fog_start
        } else {
            120.0
        };
        let raw_b = if params.fog_end.is_finite() && params.fog_end > 0.0 {
            params.fog_end
        } else {
            950.0
        };
        let fog_start = raw_a.min(raw_b).max(10.0);
        let fog_end = raw_a.max(raw_b).max(fog_start + 50.0);

        let sun_dir = if params.sun_dir.x.is_finite()
            && params.sun_dir.y.is_finite()
            && params.sun_dir.z.is_finite()
            && params.sun_dir.length() > 1e-4
        {
            params.sun_dir.normalized()
        } else {
            Vec3::new(0.42, 0.35, -0.84).normalized()
        };
        let light_rgb = [
            clamp01(params.sun_light_rgb[0]),
            clamp01(params.sun_light_rgb[1]),
            clamp01(params.sun_light_rgb[2]),
            1.0,
        ];

        let mut backup = WeatherGraphBackup::default();
        assets.set_shared_palette_entry(8, sky_rgb);
        // Retail `Weather_ApplyDaylightPresenter` (`weather.cpp:1144-1167`): darken palette slot 4
        // (`rootPaletteGrey`) and modulate `"mat_refl_road"` `f104 = stillness * 0.2` in rain.
        backup.prev_palette4 = Some(assets.shared_palette_entry(4));
        let g4 = params.root_palette_grey;
        assets.set_shared_palette_entry(4, [g4, g4, g4]);
        let road_refl = if params.reflections_enabled && !params.dynamic_reflections_active {
            (clamp01(params.stillness) * 0.2).clamp(0.0, 0.2)
        } else {
            0.0
        };
        backup.material_reflects = graph.set_material_reflect_by_name("mat_refl_road", road_refl);
        backup.road_material_colors = graph.apply_road_material_color4();

        // Retail `Observer` (`mCurrentRoom->GetSpace()`): parent of `sun_s0`, carries camera world pose
        // so camera-local `sun_s0..sun_s8` position `sun_g0`, `moon_g0`, `sky_lamp*`, and `lens0..7`
        // around the camera instead of world origin.
        if let Some(obs_mat) = params.observer_world_mat
            && let Some(obs) = graph.find_by_name("Observer")
            && let Some(prev) = graph.node_local_matrix(obs)
        {
            backup.matrices.push((obs, prev));
            let _ = graph.apply_matrix(obs, obs_mat, MatrixApplyMode::Overwrite, true);
        }

        // Retail `Sun_FlareStep` (`weather.cpp:1428-1483`): position `sun_s0..sun_s8` & `sun_g0`/`sun_g1`.
        if let Some(g0) = graph.find_by_name("sun_g0") {
            backup.hidden_flags.push((g0, graph.is_node_hidden(g0)));
            let _ = graph.set_node_hidden(g0, params.sun_flare_hide_all);
        }
        if let Some(m0) = graph.find_by_name("moon_g0") {
            backup.hidden_flags.push((m0, graph.is_node_hidden(m0)));
            let _ = graph.set_node_hidden(m0, params.sun_flare_hide_all);
        }
        if let Some(g1) = graph.find_by_name("sun_g1") {
            backup.hidden_flags.push((g1, graph.is_node_hidden(g1)));
            let _ = graph.set_node_hidden(
                g1,
                params.sun_flare_hide_all || params.sun_flare_glow1_hidden,
            );
        }
        if !params.sun_flare_hide_all
            && let Some(flare0_mat) = params.sun_flare_mat
        {
            if let Some(s0) = graph.find_by_name("sun_s0")
                && let Some(prev) = graph.node_local_matrix(s0)
            {
                backup.matrices.push((s0, prev));
                let _ = graph.apply_matrix(s0, flare0_mat, MatrixApplyMode::Overwrite, true);
            }
            if !params.sun_flare_glow1_hidden {
                const RING_NAMES: [&str; 8] = [
                    "sun_s1", "sun_s2", "sun_s3", "sun_s4", "sun_s5", "sun_s6", "sun_s7", "sun_s8",
                ];
                let count = params.sun_flare_ring_count.min(RING_NAMES.len());
                for (idx, name) in RING_NAMES.iter().enumerate().take(count) {
                    if let Some(sn) = graph.find_by_name(name)
                        && let Some(prev) = graph.node_local_matrix(sn)
                    {
                        let off = params.sun_flare_ring_offsets[idx];
                        backup.matrices.push((sn, prev));
                        let _ = graph.apply_matrix(
                            sn,
                            Mat3x4::translation(Vec3::new(off[0], off[1], off[2])),
                            MatrixApplyMode::Overwrite,
                            true,
                        );
                    }
                }
            }
        }
        if let Some(id) = graph.find_by_name("rain_key") {
            backup.switches.push((id, graph.selected_switch(id)));
            let _ = graph.select_switch(id, i32::from(params.raining));
        }
        if let Some(id) = graph.find_by_name("rain_node") {
            backup.hidden_flags.push((id, graph.is_node_hidden(id)));
            let _ = graph.set_node_hidden(id, !params.raining);
        }
        if let Some(id) = graph.find_by_name("sky_sw") {
            backup.switches.push((id, graph.selected_switch(id)));
            let _ = graph.select_switch(id, params.sky_idx.max(0));
        }
        // Retail `Copter_OnModuleLoad` (`src/truck/helicopter.cpp:4194-4200`): select `"skyMirrorKey"`
        // switch slot from `(wave * slot_count) as i32` across all alive mounted clusters (restored
        // unconditionally on frame exit for bit-exact Oracle invariance).
        // Fast O(log N) name-index guard avoids scanning 20k–40k scene nodes on retail maps that have none.
        if graph.find_by_name("skyMirrorKey").is_some() {
            let mirror_switches: Vec<(NodeId, i32, usize)> = graph
                .nodes()
                .iter()
                .filter_map(|n| {
                    if n.alive
                        && n.name.eq_ignore_ascii_case("skyMirrorKey")
                        && let SceneNodeKind::Switch { active_slot, .. } = n.kind
                        && !n.slots.is_empty()
                    {
                        Some((n.id, active_slot, n.slots.len()))
                    } else {
                        None
                    }
                })
                .collect();
            let clamped_wave = f64::from(params.wave_value.clamp(0.0, 1.0));
            for (nid, prev_slot, slot_count) in mirror_switches {
                backup.switches.push((nid, prev_slot));
                let target =
                    ((clamped_wave * slot_count as f64) as i32).clamp(0, slot_count as i32 - 1);
                let _ = graph.select_switch(nid, target);
            }
        }
        // Retail `Weather_Frame` (`src/truck/weather.cpp:1552-1618`): update `sky_env` (`EnvFog`),
        // `sun_lamp`/`sky_lamp`/`sky_lamp1`/`moon_lamp` lights, and `sky_space` star-dome rotation.
        if let Some(id) = graph.find_by_name("sky_env")
            && let Some(node) = graph.node_mut(id)
            && let SceneNodeKind::EnvFog {
                d56,
                d64,
                d72,
                d80,
                d88,
                i96,
            } = &mut node.kind
        {
            backup
                .env_fogs
                .push((id, *d56, *d64, *d72, *d80, *d88, *i96));
            let s_amb = if params.lightning_flash {
                [0.9, 1.0, 1.0]
            } else {
                [
                    f64::from(clamp01(params.sky_amb_rgb[0])),
                    f64::from(clamp01(params.sky_amb_rgb[1])),
                    f64::from(clamp01(params.sky_amb_rgb[2])),
                ]
            };
            let sf_a = if params.sky_fog_d56.is_finite() && params.sky_fog_d56 > 0.0 {
                params.sky_fog_d56
            } else {
                fog_start / 15.0
            };
            let sf_b = if params.sky_fog_d64.is_finite() && params.sky_fog_d64 > 0.0 {
                params.sky_fog_d64
            } else {
                fog_end / 15.0
            };
            *d56 = sf_a.min(sf_b);
            *d64 = sf_a.max(sf_b).max(*d56 + 5.0);
            *d72 = s_amb[0];
            *d80 = s_amb[1];
            *d88 = s_amb[2];
            *i96 = 8;
        }
        let mut apply_scene_light =
            |name: &str, rgb: [f32; 3], set_bright: bool, bright: i32, alpha: f32| {
                if let Some(id) = graph.find_by_name(name)
                    && let Some(node) = graph.node_mut(id)
                    && let SceneNodeKind::Light {
                        i136, color, extra, ..
                    } = &mut node.kind
                {
                    backup.lights.push((id, *i136, color[3], *extra));
                    color[3] = clamp01(alpha);
                    *extra = [clamp01(rgb[0]), clamp01(rgb[1]), clamp01(rgb[2])];
                    if set_bright {
                        *i136 = bright;
                    }
                }
            };
        apply_scene_light(
            "sun_lamp",
            params.sun_light_rgb,
            true,
            params.sun_light_bright,
            params.sun_light_alpha,
        );
        apply_scene_light("sky_lamp", params.fill_light_rgb, false, 0, 1.0);
        apply_scene_light("sky_lamp1", params.rim_light_rgb, false, 0, 1.0);
        apply_scene_light(
            "moon_lamp",
            params.amb_light_rgb,
            true,
            params.amb_light_bright,
            1.0,
        );
        if params.star_dome_rot_y.is_finite()
            && let Some(id) = graph.find_by_name("sky_space")
            && let Some(prev) = graph.node_local_matrix(id)
        {
            backup.matrices.push((id, prev));
            let _ = graph.apply_matrix(
                id,
                Mat3x4::rotation_y(params.star_dome_rot_y),
                MatrixApplyMode::Overwrite,
                true,
            );
        }
        // `ILLUM_LEVEL_00..15` master switches live in the global name index (referenced by
        // `refer_ILLUM_LEVEL_*` in rooms); O(log N) lookups avoid scanning 78k+ nodes per frame.
        for (level, name) in ILLUM_LEVEL_NAMES.iter().enumerate() {
            if let Some(id) = graph.find_by_name(name) {
                backup.switches.push((id, graph.selected_switch(id)));
                let _ = graph.select_switch(id, i32::from(params.switch_states[level] != 0));
            }
        }

        let preset = if params.lightning_flash {
            WeatherPreset::Storm
        } else if params.raining {
            WeatherPreset::Rain
        } else if params.is_night {
            WeatherPreset::Night
        } else {
            WeatherPreset::Day
        };
        let directional_light = SceneLightDesc {
            light_type: SceneLightType::Directional,
            diffuse: light_rgb,
            specular: light_rgb,
            ambient: [0.0, 0.0, 0.0, 1.0],
            position: Vec3::new(0.0, 0.0, 1000.0),
            direction: sun_dir,
            range: 10_000.0,
            falloff: 1.0,
            attenuation: [1.0, 0.0, 0.0],
            theta: 0.0,
            phi: 0.0,
            fader_priority: 210,
        };
        let out = WeatherFrameOutput {
            preset,
            sky_clear_color: sky_clear,
            sky_idx: params.sky_idx,
            fog_scope: ScopedFogAmbient {
                fog_start,
                fog_end,
                fog_palette_idx: 8,
                ambient,
            },
            directional_light,
            lightning_flash_active: params.lightning_flash,
        };
        (out, backup)
    }

    /// Read-only Phase 2 twin of [`Self::apply_live`]: populates per-frame [`SceneOverrides`]
    /// (`mat_refl_road`, `road_materials`, `Observer`, `sun_g0`/`moon_g0`/`sun_g1`, `sun_s0..8`,
    /// `rain_key`, `rain_node`, `sky_sw`, `skyMirrorKey`, `sky_env`, `sun_lamp`/`sky_lamp`/
    /// `sky_lamp1`/`moon_lamp`, `sky_space`, and `ILLUM_LEVEL_00..15`) strictly from `&SceneGraph`
    /// with ZERO graph mutations, updates `SceneAssetBank` shared palette slots `4` and `8`, and
    /// returns `(WeatherFrameOutput, prev_palette4)`.
    pub fn populate_overrides(
        graph: &SceneGraph,
        assets: &mut SceneAssetBank,
        params: &WeatherLiveParams,
        overrides: &mut SceneOverrides,
    ) -> (WeatherFrameOutput, [u8; 3]) {
        const ILLUM_LEVEL_NAMES: [&str; 16] = [
            "ILLUM_LEVEL_00",
            "ILLUM_LEVEL_01",
            "ILLUM_LEVEL_02",
            "ILLUM_LEVEL_03",
            "ILLUM_LEVEL_04",
            "ILLUM_LEVEL_05",
            "ILLUM_LEVEL_06",
            "ILLUM_LEVEL_07",
            "ILLUM_LEVEL_08",
            "ILLUM_LEVEL_09",
            "ILLUM_LEVEL_10",
            "ILLUM_LEVEL_11",
            "ILLUM_LEVEL_12",
            "ILLUM_LEVEL_13",
            "ILLUM_LEVEL_14",
            "ILLUM_LEVEL_15",
        ];

        let clamp01 = |v: f32| {
            if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        let mut sky_rgb = params.fog_palette_rgb;
        let mut sky_clear = [
            clamp01(params.sky_color_rgb[0]),
            clamp01(params.sky_color_rgb[1]),
            clamp01(params.sky_color_rgb[2]),
            1.0,
        ];
        let mut ambient = [
            f64::from(clamp01(params.env_amb_rgb[0])),
            f64::from(clamp01(params.env_amb_rgb[1])),
            f64::from(clamp01(params.env_amb_rgb[2])),
        ];
        if params.lightning_flash {
            sky_rgb = [235, 235, 255];
            sky_clear = [235.0 / 255.0, 235.0 / 255.0, 1.0, 1.0];
            ambient = [0.9, 1.0, 1.0];
        }

        let raw_a = if params.fog_start.is_finite() && params.fog_start > 0.0 {
            params.fog_start
        } else {
            120.0
        };
        let raw_b = if params.fog_end.is_finite() && params.fog_end > 0.0 {
            params.fog_end
        } else {
            950.0
        };
        let fog_start = raw_a.min(raw_b).max(10.0);
        let fog_end = raw_a.max(raw_b).max(fog_start + 50.0);

        let sun_dir = if params.sun_dir.x.is_finite()
            && params.sun_dir.y.is_finite()
            && params.sun_dir.z.is_finite()
            && params.sun_dir.length() > 1e-4
        {
            params.sun_dir.normalized()
        } else {
            Vec3::new(0.42, 0.35, -0.84).normalized()
        };
        let light_rgb = [
            clamp01(params.sun_light_rgb[0]),
            clamp01(params.sun_light_rgb[1]),
            clamp01(params.sun_light_rgb[2]),
            1.0,
        ];

        assets.set_shared_palette_entry(8, sky_rgb);
        let prev_palette4 = assets.shared_palette_entry(4);
        let g4 = params.root_palette_grey;
        assets.set_shared_palette_entry(4, [g4, g4, g4]);

        let road_refl = if params.reflections_enabled && !params.dynamic_reflections_active {
            (clamp01(params.stillness) * 0.2).clamp(0.0, 0.2)
        } else {
            0.0
        };
        overrides.set_material_reflect_by_name(graph, "mat_refl_road", road_refl);
        overrides.apply_road_material_color4(graph);

        if let Some(obs_mat) = params.observer_world_mat
            && let Some(obs) = graph.find_by_name("Observer")
        {
            overrides.set_matrix(graph, obs, obs_mat);
        }
        if let Some(g0) = graph.find_by_name("sun_g0") {
            overrides.set_hidden(g0, params.sun_flare_hide_all);
        }
        if let Some(m0) = graph.find_by_name("moon_g0") {
            overrides.set_hidden(m0, params.sun_flare_hide_all);
        }
        if let Some(g1) = graph.find_by_name("sun_g1") {
            overrides.set_hidden(
                g1,
                params.sun_flare_hide_all || params.sun_flare_glow1_hidden,
            );
        }
        if !params.sun_flare_hide_all
            && let Some(flare0_mat) = params.sun_flare_mat
        {
            if let Some(s0) = graph.find_by_name("sun_s0") {
                overrides.set_matrix(graph, s0, flare0_mat);
            }
            if !params.sun_flare_glow1_hidden {
                const RING_NAMES: [&str; 8] = [
                    "sun_s1", "sun_s2", "sun_s3", "sun_s4", "sun_s5", "sun_s6", "sun_s7", "sun_s8",
                ];
                let count = params.sun_flare_ring_count.min(RING_NAMES.len());
                for (idx, name) in RING_NAMES.iter().enumerate().take(count) {
                    if let Some(sn) = graph.find_by_name(name) {
                        let off = params.sun_flare_ring_offsets[idx];
                        overrides.set_matrix(
                            graph,
                            sn,
                            Mat3x4::translation(Vec3::new(off[0], off[1], off[2])),
                        );
                    }
                }
            }
        }
        if let Some(id) = graph.find_by_name("rain_key") {
            overrides.set_switch(graph, id, i32::from(params.raining));
        }
        if let Some(id) = graph.find_by_name("rain_node") {
            overrides.set_hidden(id, !params.raining);
        }
        if let Some(id) = graph.find_by_name("sky_sw") {
            overrides.set_switch(graph, id, params.sky_idx.max(0));
        }
        if graph.find_by_name("skyMirrorKey").is_some() {
            let clamped_wave = f64::from(params.wave_value.clamp(0.0, 1.0));
            for n in graph.nodes() {
                if n.alive
                    && n.name.eq_ignore_ascii_case("skyMirrorKey")
                    && matches!(n.kind, SceneNodeKind::Switch { .. })
                    && !n.slots.is_empty()
                {
                    let target = ((clamped_wave * n.slots.len() as f64) as i32)
                        .clamp(0, n.slots.len() as i32 - 1);
                    overrides.set_switch(graph, n.id, target);
                }
            }
        }
        if let Some(id) = graph.find_by_name("sky_env") {
            let s_amb = if params.lightning_flash {
                [0.9, 1.0, 1.0]
            } else {
                [
                    f64::from(clamp01(params.sky_amb_rgb[0])),
                    f64::from(clamp01(params.sky_amb_rgb[1])),
                    f64::from(clamp01(params.sky_amb_rgb[2])),
                ]
            };
            let sf_a = if params.sky_fog_d56.is_finite() && params.sky_fog_d56 > 0.0 {
                params.sky_fog_d56
            } else {
                fog_start / 15.0
            };
            let sf_b = if params.sky_fog_d64.is_finite() && params.sky_fog_d64 > 0.0 {
                params.sky_fog_d64
            } else {
                fog_end / 15.0
            };
            let d56 = sf_a.min(sf_b);
            let d64 = sf_a.max(sf_b).max(d56 + 5.0);
            overrides.set_env_fog(
                id,
                EnvFogOverride {
                    d56,
                    d64,
                    d72: s_amb[0],
                    d80: s_amb[1],
                    d88: s_amb[2],
                    i96: 8,
                },
            );
        }
        let mut set_scene_light =
            |name: &str, rgb: [f32; 3], set_bright: bool, bright: i32, alpha: f32| {
                if let Some(id) = graph.find_by_name(name) {
                    overrides.set_light_alpha(id, clamp01(alpha));
                    overrides
                        .set_light_rgb(id, [clamp01(rgb[0]), clamp01(rgb[1]), clamp01(rgb[2])]);
                    if set_bright {
                        overrides.set_light_enabled(id, bright);
                    }
                }
            };
        set_scene_light(
            "sun_lamp",
            params.sun_light_rgb,
            true,
            params.sun_light_bright,
            params.sun_light_alpha,
        );
        set_scene_light("sky_lamp", params.fill_light_rgb, false, 0, 1.0);
        set_scene_light("sky_lamp1", params.rim_light_rgb, false, 0, 1.0);
        set_scene_light(
            "moon_lamp",
            params.amb_light_rgb,
            true,
            params.amb_light_bright,
            1.0,
        );
        if params.star_dome_rot_y.is_finite()
            && let Some(id) = graph.find_by_name("sky_space")
        {
            overrides.set_matrix(graph, id, Mat3x4::rotation_y(params.star_dome_rot_y));
        }
        for (level, name) in ILLUM_LEVEL_NAMES.iter().enumerate() {
            if let Some(id) = graph.find_by_name(name) {
                overrides.set_switch(graph, id, i32::from(params.switch_states[level] != 0));
            }
        }

        let preset = if params.lightning_flash {
            WeatherPreset::Storm
        } else if params.raining {
            WeatherPreset::Rain
        } else if params.is_night {
            WeatherPreset::Night
        } else {
            WeatherPreset::Day
        };
        let directional_light = SceneLightDesc {
            light_type: SceneLightType::Directional,
            diffuse: light_rgb,
            specular: light_rgb,
            ambient: [0.0, 0.0, 0.0, 1.0],
            position: Vec3::new(0.0, 0.0, 1000.0),
            direction: sun_dir,
            range: 10_000.0,
            falloff: 1.0,
            attenuation: [1.0, 0.0, 0.0],
            theta: 0.0,
            phi: 0.0,
            fader_priority: 210,
        };
        let out = WeatherFrameOutput {
            preset,
            sky_clear_color: sky_clear,
            sky_idx: params.sky_idx,
            fog_scope: ScopedFogAmbient {
                fog_start,
                fog_end,
                fog_palette_idx: 8,
                ambient,
            },
            directional_light,
            lightning_flash_active: params.lightning_flash,
        };
        (out, prev_palette4)
    }

    /// Emits a `"flash"` lightning billboard quad (`flags |= 0x100` no-fog) when storm flash is active.
    #[allow(clippy::too_many_arguments)]
    pub fn render_lightning_quad(
        &self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        common_cluster: ClusterId,
        ctx: &WorldEmitterCamera<'_>,
        weather: &WeatherFrameOutput,
        vfs: Option<&dyn Vfs>,
    ) -> Result<bool, RenderError> {
        if !weather.lightning_flash_active {
            return Ok(false);
        }
        let root_view = PortalViewState::from_camera(ctx.camera);
        let dev_vp = root_view.to_device_viewport(&root_view, ctx.params.win_rect);
        let (view_4x4, _) = build_d3d_camera_matrices(
            &ctx.camera.view_mat,
            &ctx.camera.proj_mat,
            ctx.camera.near_z,
            None,
        );
        let pal = assets.palette_for_cluster(common_cluster);
        let fog_amb = compile_fog_ambient(&weather.fog_scope, &pal);
        let rot = Mat3x4::rotation_z(ctx.camera_yaw);
        let fwd = Vec3::new(rot.m[3], rot.m[4], 0.0).normalized();
        let right = Vec3::new(rot.m[0], rot.m[1], 0.0).normalized();
        let center = ctx.camera_world_pos + fwd * 280.0 + Vec3::new(0.0, 0.0, 20.0);
        let hw = 10.0_f32;
        let hh = 40.0_f32;
        let frame_idx = ((ctx.frame_time_secs * 14.0) as u32) % 7;
        let u0 = (frame_idx as f32) / 8.0;
        let u1 = ((frame_idx + 1) as f32) / 8.0;

        let verts = [
            Vertex3D::new(
                [
                    center.x - right.x * hw,
                    center.y - right.y * hw,
                    center.z - hh,
                ],
                [0.0, 0.0, 1.0],
                [255, 255, 255, 255],
                [u0, 1.0],
                [0.0, 0.0],
            ),
            Vertex3D::new(
                [
                    center.x + right.x * hw,
                    center.y + right.y * hw,
                    center.z - hh,
                ],
                [0.0, 0.0, 1.0],
                [255, 255, 255, 255],
                [u1, 1.0],
                [0.0, 0.0],
            ),
            Vertex3D::new(
                [
                    center.x + right.x * hw,
                    center.y + right.y * hw,
                    center.z + hh,
                ],
                [0.0, 0.0, 1.0],
                [255, 255, 255, 255],
                [u1, 0.0],
                [0.0, 0.0],
            ),
            Vertex3D::new(
                [
                    center.x - right.x * hw,
                    center.y - right.y * hw,
                    center.z + hh,
                ],
                [0.0, 0.0, 1.0],
                [255, 255, 255, 255],
                [u0, 0.0],
                [0.0, 0.0],
            ),
        ];

        let mut st = build_named_material_draw_state(
            engine,
            assets,
            graph,
            common_cluster,
            "flash",
            false,
            [0.92, 0.94, 1.0, 1.0],
            CullMode::None,
            &dev_vp,
            view_4x4,
            &fog_amb,
            &[],
            &ctx.params,
            vfs,
        );
        // Retail `SkyEffect_Construct` (`weather.cpp:1360`): sets `flags |= 0x100` (no-fog).
        st.fog_enable = false;
        st.z_write_enable = false;
        engine.draw_3d(&st, &verts, Some(&[0, 1, 2, 0, 2, 3]))?;
        Ok(true)
    }

    /// Renders a retail world-positioned animated lightning bolt sheet (`Lightning_Construct` ->
    /// `SkyEffect_Construct`, `weather.cpp:1268-1396`: `20m × 80m` vertical sheet, `"flash"`,
    /// `8×1` sprite sheet advancing frames `0..7` at `0.1 s/frame` over `0.7 s`).
    #[allow(clippy::too_many_arguments)]
    pub fn render_lightning_bolt_world(
        &self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        common_cluster: ClusterId,
        ctx: &WorldEmitterCamera<'_>,
        weather: &WeatherFrameOutput,
        bolt_pos: Vec3,
        bolt_age_secs: f32,
        vfs: Option<&dyn Vfs>,
    ) -> Result<bool, RenderError> {
        if !(0.0..0.7).contains(&bolt_age_secs) {
            return Ok(false);
        }
        let root_view = PortalViewState::from_camera(ctx.camera);
        let dev_vp = root_view.to_device_viewport(&root_view, ctx.params.win_rect);
        let (view_4x4, _) = build_d3d_camera_matrices(
            &ctx.camera.view_mat,
            &ctx.camera.proj_mat,
            ctx.camera.near_z,
            None,
        );
        let pal = assets.palette_for_cluster(common_cluster);
        let fog_amb = compile_fog_ambient(&weather.fog_scope, &pal);
        let vm = &ctx.camera.view_mat.m;
        let right_raw = Vec3::new(vm[0], vm[3], 0.0);
        let right = if right_raw.length() > 1e-4 {
            right_raw.normalized()
        } else {
            let rot = Mat3x4::rotation_z(ctx.camera_yaw);
            Vec3::new(rot.m[0], rot.m[1], 0.0).normalized()
        };
        let hw = 10.0_f32;
        let h = 80.0_f32;
        let frame_idx = ((bolt_age_secs / 0.1) as u32).min(6);
        let u0 = (frame_idx as f32) / 8.0;
        let u1 = ((frame_idx + 1) as f32) / 8.0;
        let b0 = bolt_pos - right * hw;
        let b1 = bolt_pos + right * hw;
        let t0 = b0 + Vec3::new(0.0, 0.0, h);
        let t1 = b1 + Vec3::new(0.0, 0.0, h);
        let verts = [
            Vertex3D::new(
                [b0.x, b0.y, b0.z],
                [0.0, 0.0, 1.0],
                [255, 255, 255, 255],
                [u0, 1.0],
                [0.0, 0.0],
            ),
            Vertex3D::new(
                [b1.x, b1.y, b1.z],
                [0.0, 0.0, 1.0],
                [255, 255, 255, 255],
                [u1, 1.0],
                [0.0, 0.0],
            ),
            Vertex3D::new(
                [t1.x, t1.y, t1.z],
                [0.0, 0.0, 1.0],
                [255, 255, 255, 255],
                [u1, 0.0],
                [0.0, 0.0],
            ),
            Vertex3D::new(
                [t0.x, t0.y, t0.z],
                [0.0, 0.0, 1.0],
                [255, 255, 255, 255],
                [u0, 0.0],
                [0.0, 0.0],
            ),
        ];
        let mut st = build_named_material_draw_state(
            engine,
            assets,
            graph,
            common_cluster,
            "flash",
            false,
            [0.95, 0.97, 1.0, 1.0],
            CullMode::None,
            &dev_vp,
            view_4x4,
            &fog_amb,
            &[],
            &ctx.params,
            vfs,
        );
        st.stages[0].address_u = crate::TexAddress::Clamp;
        st.stages[0].address_v = crate::TexAddress::Clamp;
        st.semantic_material.flags |= crate::SurfaceFlags::IS_SKY;
        st.fog_enable = false;
        st.z_enable = false;
        st.z_write_enable = false;
        st.alpha_blend_enable = true;
        st.src_blend = BlendFactor::SrcAlpha;
        st.dst_blend = BlendFactor::InvSrcAlpha;
        engine.draw_3d(&st, &verts, Some(&[0, 1, 2, 0, 2, 3]))?;
        Ok(true)
    }
}

/// Derives Phase 3 Z-up hemisphere ambient colors `(sky_ambient, ground_ambient)` (sRGB `[r,g,b,1]`)
/// from retail `WEATHER.INI` `sky_amb_rgb`, `env_amb_rgb`, night state, and storm lightning flash.
#[must_use]
pub fn compute_hemisphere_ambient(
    sky_amb_rgb: [f32; 3],
    env_amb_rgb: [f32; 3],
    is_night: bool,
    lightning_flash: bool,
) -> ([f32; 4], [f32; 4]) {
    let clamp01 = |v: f32| {
        if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    if lightning_flash {
        return ([0.88, 0.94, 1.0, 1.0], [0.42, 0.46, 0.54, 1.0]);
    }
    let env = [
        clamp01(env_amb_rgb[0]),
        clamp01(env_amb_rgb[1]),
        clamp01(env_amb_rgb[2]),
    ];
    let sky_tint = [
        clamp01(sky_amb_rgb[0]),
        clamp01(sky_amb_rgb[1]),
        clamp01(sky_amb_rgb[2]),
    ];
    let sky_ambient = [
        (env[0] * 0.65 + sky_tint[0] * 0.35).clamp(0.0, 1.0),
        (env[1] * 0.65 + sky_tint[1] * 0.35).clamp(0.0, 1.0),
        (env[2] * 0.65 + sky_tint[2] * 0.35).clamp(0.0, 1.0),
        1.0,
    ];
    let ground_scale = if is_night { 0.42_f32 } else { 0.52_f32 };
    let ground_ambient = [
        (env[0] * ground_scale * 1.06).clamp(0.0, 1.0),
        (env[1] * ground_scale * 0.98).clamp(0.0, 1.0),
        (env[2] * ground_scale * 0.86).clamp(0.0, 1.0),
        1.0,
    ];
    (sky_ambient, ground_ambient)
}

/// Builds a downward (`direction.z < 0`) directional storm lightning pulse [`LightDesc`]
/// when `lightning_flash` is active, illuminating both world geometry and `CABINES.B3D`.
#[must_use]
pub fn build_storm_lightning_directional_light(
    lightning_flash: bool,
    bolt_dir_hint: Option<Vec3>,
) -> Option<LightDesc> {
    if !lightning_flash {
        return None;
    }
    let raw = match bolt_dir_hint {
        Some(v)
            if v.x.is_finite()
                && v.y.is_finite()
                && v.z.is_finite()
                && (v.x * v.x + v.y * v.y) > 1e-4 =>
        {
            Vec3::new(v.x, v.y, v.z.min(-0.35))
        }
        _ => Vec3::new(0.18, 0.22, -0.96),
    };
    let dir = raw.normalized();
    Some(LightDesc {
        kind: LightType::Directional,
        position: [0.0, 0.0, 1000.0],
        direction: [dir.x, dir.y, dir.z],
        diffuse: [1.35, 1.42, 1.60, 1.0],
        ambient: [0.0, 0.0, 0.0, 1.0],
        attenuation: [1.0, 0.0, 0.0],
        range: 0.0,
        falloff: 1.0,
        theta: 0.0,
        phi: 0.0,
        grazing_lift: 0.0,
        shadow_slot: -1,
        shadow_strength: 0.0,
    })
}
