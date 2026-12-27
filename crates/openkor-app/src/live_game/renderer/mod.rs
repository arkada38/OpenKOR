use openkor_math::{Mat3x4, Vec3};
use openkor_render::{
    CabDashboardParts, Cabin3dBank, ChasePanelParts, ClearFlags, ClusteredViewDesc,
    CsmCascadeCache, CsmShadowUniforms, CubeMapCabinBank, CubeMapFace, EffectsQualityTable,
    EnvProbeCache, ForwardHemiViewDesc, FrameRenderParams, LightDesc, LightType,
    MAX_PROFILED_PASSES, MarineRenderer, PixelViewport, PrecipitationLiveInput,
    PrecipitationVisuals, ReflectionQuality, RenderEngine, RenderError, SceneAssetBank,
    SceneSubmitStats, SceneSubmitter, ScissorRect, ShadowQuality, SpotShadowAtlasCache,
    SpotShadowKey, SpotShadowUniforms, SubmitPassMask, TERRAIN_GRID_BOUNDS, TerrainRenderer,
    UiRenderer, Vehicle3dBank, VehicleCarParts, VehicleLampGeometry, VehicleVisuals, Vertex3D,
    WeatherFrameOutput as RenderWeatherFrameOutput, WeatherLiveParams, WeatherPreset,
    WeatherVisuals, WindParticlesVisuals, WorldEmitterCamera, WorldVehicleRenderDesc,
    build_mirror_camera, build_perspective_proj, build_storm_lightning_directional_light,
    compute_csm_strength_for_light, compute_hemisphere_ambient, map_scene_light,
    resolve_chase_panel_parts, room_geometry_bounds,
};
use openkor_scene::{
    BoundingSphere, ClusterId, CompiledSceneFrame, DrawCompileOptions, FrustumClipFlags,
    LayeredOverrides, LodConfig, NodeId, PortalViewState, SceneOverrides, VehGlowTable,
    VisibilityCamera, VisibilityFrame, build_d3d_camera_matrices,
    collect_cluster_lights_in_frustum, collect_visible_interpolated_with_overrides,
    compile_fog_ambient, compile_procedural_tree_batch, compile_scene_draws_with_overrides,
    compute_backdrop_strips, compute_conservative_room_caster_sphere, view_sphere_clip,
};
use openkor_ui::{
    DevClusterLightStats, DevLightInspectRow, DevRenderOverrides, PassTimingEntry,
    SideMirrorOverlay, UiRect,
};
use openkor_world::decals::{DecalVertex, SurfaceRecord, build_object_decal};
use openkor_world::ids::TruckCarId;
use openkor_world::native_host::{NativeWorldHost, SkidFxVisualEvent};
use openkor_world::native_scene::NativeSceneAdapter;
use openkor_world::sparks::{SparkLineSegment, SparksPool};
use openkor_world::weather::{
    SunFlareInput, WeatherFrameOutput as SimWeatherFrameOutput, sun_flare_pre_apply,
};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::profiler::RenderCpuPhase;

use super::config::{
    CabLookLimits, CameraFeelState, FreeCamState, active_sea_cluster, cab_safe_look_bounds,
    discrete_cab_look_yaw, extract_camera_yaw, wrap_angle_pi,
};
use super::interp::InterpPoseCache;
use super::photo_mode::PresentationEnvOverride;
use super::windscreen::WindscreenRainState;
use fx::{
    BulletDustFx, BurningDebrisFx, DebrisChunkFx, FireFlashLightFx, GasPumpBurstFx,
    GasPumpFireColumnFx, HoodBlowFountainFx, LightningBoltFx, MineExplosionFx, SkidmarkQuadFx,
    SprayDropFx, TrailWheelState, VehicleParticle,
};

pub(super) mod fx;
pub(super) mod passes;
#[cfg(test)]
pub(super) use passes::{
    CabinMirrorShell, aabb_intersects_clip_frustum, build_retail_3d_side_mirror_quad,
    build_retail_cabin_window_map, cabin_has_truck_donor, inspect_retail_cylinder_cabin,
    physical_side_mirror_distance, remap_retail_mirror_ray, remapped_retail_mirror_pitch,
    resolve_modern_side_mirror_quad, sanitize_neck_angle_deg, side_mirror_angular_half_extents_deg,
    side_mirror_rtt_size,
};
use passes::{MirrorPassCtx, MirrorSubviewSpec, RenderFrameCtx};

enum RenderPassMode<'a> {
    Live {
        free_cam: Option<&'a FreeCamState>,
        env_override: Option<PresentationEnvOverride>,
        alpha: f32,
    },
    Warmup,
}

/// Captures per-vehicle render data ahead of mutating/restoring `SceneGraph` visibility flags.
struct VehicleRenderItem {
    owner_key: u64,
    vehicle_room: openkor_world::host::HostNodeHandle,
    body_node: NodeId,
    model_idx: Option<usize>,
    car_type: i32,
    sub_model: i32,
    is_player: bool,
    is_player_trailer: bool,
    inst_node: Option<NodeId>,
    physics_world_mat: Mat3x4,
    visual_world_mat: Mat3x4,
    wheel_mats: [Mat3x4; 8],
    wheel_count: usize,
    rock_x: f32,
    rock_y: f32,
    headlights_on: bool,
    brakes_on: bool,
    taillights_on: bool,
    reversing: bool,
    siren_on: bool,
    siren_phase: f32,
    beacon_angle: f32,
    is_copter: bool,
    hidden_in_retail_cam: bool,
    lamps: Option<VehicleLampGeometry>,
    stop_lamp_locals: [Option<Vec3>; 2],
    rev_lamp_locals: [Option<Vec3>; 2],
    shadow_ground_plane: Option<(Vec3, Vec3)>,
    shadow_mesh_verts: Vec<Vertex3D>,
    rear_siren_lamps: Vec<(Vec3, Vec3, f32, bool)>,
    switch_overrides: Vec<(NodeId, i32)>,
    hidden_overrides: Vec<(NodeId, bool)>,
    matrix_overrides: Vec<(NodeId, Mat3x4)>,
    /// Active modular vehicle ID when rendered via [`Vehicle3dBank`] (None for vanilla B3D).
    mod_vehicle_id: Option<String>,
    /// Front/rear/left/right damage levels (`0..=2`) for optional `*_dmg1`/`*_dmg2` meshes.
    damage_steps: [i32; 4],
}

/// Captured per-vehicle physics vs visual OBB record for `F11` `3D-боксы` overlay.
#[derive(Debug, Clone)]
pub(in crate::live_game) struct DevVehicleBoxRecord {
    pub physics_mat: Mat3x4,
    pub visual_mat: Mat3x4,
    pub bbox_min: [f32; 3],
    pub bbox_max: [f32; 3],
    pub is_player: bool,
    pub dist_m: f32,
}

/// Immutable per-frame presentation overrides populated ahead of read-only `SceneGraph` passes.
pub(super) struct PreparedRenderFrame {
    pub(super) base_overrides: SceneOverrides,
    pub(super) weather_out: RenderWeatherFrameOutput,
    pub(super) prev_palette4: [u8; 3],
    pub(super) observer_node_and_mat: Option<(NodeId, Mat3x4)>,
}

#[derive(Debug, Clone, Copy)]
struct TreeSpringState {
    pos: [f32; 2],
    vel: [f32; 2],
}

/// Presentation-only weather-driven surface wetness inertia (Deviation DEV-037).
///
/// Tracks road dampness (`0..=1`) and raindrop ripple intensity (`0..=1`) strictly from
/// `render_frame_time` deltas so pausing freezes wetness, rain ramps smoothly (~14 s), roads dry
/// gradually after rain (~35 s), and teleports / world loads / dev-weather jumps snap cleanly.
/// Never persisted in `.pl1` and never mutates simulation state.
#[derive(Debug, Clone, Copy, Default)]
pub(in crate::live_game) struct SurfaceWetnessState {
    pub wetness: f32,
    pub rain_intensity: f32,
    pub last_game_time: Option<f64>,
    pub last_cam_pos: Option<Vec3>,
    pub last_raining: bool,
    pub last_stillness: f32,
    pub pending_weather_snap: bool,
}

impl SurfaceWetnessState {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    /// Arms a deferred weather snap that fires once the simulation reflects the new weather
    /// (either `raining`/`stillness` changes or `game_time` advances past the queued tick).
    pub fn snap_next(&mut self) {
        self.pending_weather_snap = true;
    }

    /// Advances wetness/rain inertia and returns `(wetness, rain_intensity, snapped_for_weather)`.
    pub fn update(
        &mut self,
        game_time: f64,
        cam_pos: Vec3,
        raining: bool,
        stillness: f32,
    ) -> (f32, f32, bool) {
        let still = if stillness.is_finite() {
            stillness.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let raw_rain = if raining { still.max(0.25) } else { 0.0 };
        let target_wet = if raining {
            (0.45 + 0.55 * still).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let teleported = self
            .last_cam_pos
            .is_some_and(|p| (cam_pos - p).length() > 25.0);
        let weather_changed =
            raining != self.last_raining || (still - self.last_stillness).abs() > 1e-3;
        let sim_ticked = self
            .last_game_time
            .is_none_or(|prev| (game_time - prev).abs() > 1e-9);
        let deferred_snap = self.pending_weather_snap && (weather_changed || sim_ticked);
        let snap = deferred_snap
            || match self.last_game_time {
                None => true,
                Some(prev) => game_time < prev || (game_time - prev) > 10.0 || teleported,
            };
        if deferred_snap {
            self.pending_weather_snap = false;
        }
        if snap {
            self.wetness = target_wet;
            self.rain_intensity = raw_rain;
        } else if let Some(prev) = self.last_game_time {
            let dt = (game_time - prev).clamp(0.0, 0.25) as f32;
            if dt > 0.0 {
                if target_wet > self.wetness {
                    self.wetness = (self.wetness + dt / 14.0).min(target_wet);
                } else {
                    self.wetness = (self.wetness - dt / 35.0).max(target_wet);
                }
                if raw_rain > self.rain_intensity {
                    self.rain_intensity = (self.rain_intensity + dt / 2.5).min(raw_rain);
                } else {
                    self.rain_intensity = (self.rain_intensity - dt / 3.0).max(raw_rain);
                }
            }
        }
        self.last_game_time = Some(game_time);
        self.last_cam_pos = Some(cam_pos);
        self.last_raining = raining;
        self.last_stillness = still;
        (self.wetness, self.rain_intensity, deferred_snap)
    }
}

/// Pure-Rust live world renderer synchronizing `NativeWorldHost` clusters, sky, weather,
/// terrain, marine sea, streamed map rooms, animated live vehicles, and rear-view mirror
/// into [`RenderEngine`] without perturbing simulation state.
pub struct LiveWorldRenderer {
    pub assets: SceneAssetBank,
    /// True when `GraphicsPreset::Classic` is active (bypasses loose `.png` albedo overrides,
    /// 3D RTT side mirrors, and modular 3D `.glb` cabins).
    pub classic_mode: bool,
    /// Active OpenKOR graphics preset driving adaptive side-mirror RTT resolution (Deviation DEV-047).
    pub graphics_preset: openkor_ui::GraphicsPreset,
    /// GPU-resident modular 3D `.glb` cabin bank (`vehicles/<id>/cabin.glb` or `cabins/<Prefix>/cabin.glb`, Deviation DEV-047).
    pub(in crate::live_game) cabin_3d: Cabin3dBank,
    /// GPU-resident native CubeMap retail cabin bank (`COMMON/cabs/<Prefix>/`, Deviation DEV-051).
    pub(in crate::live_game) cubemap_cabin: CubeMapCabinBank,
    /// GPU-resident modular 3D `.glb` exterior vehicle bank (`vehicles/<id>/exterior.glb`, Deviation DEV-048).
    pub(in crate::live_game) vehicle_3d: Vehicle3dBank,
    /// Active `Cam_*` interior camera preset index for the loaded 3D cabin.
    pub(in crate::live_game) active_cabin_cam_idx: usize,
    /// Previous `Cam_*` preset index remembered for lean-out toggle (`Ctrl+Shift+F6`).
    pub(in crate::live_game) prev_cabin_cam_idx: usize,
    /// Last cabin prefix for which camera preset state was initialized (detects truck swaps).
    active_cabin_cam_prefix: Option<String>,
    registered_clusters: BTreeSet<ClusterId>,
    last_synced_cluster_sig: Option<(usize, u64)>,
    submitter: SceneSubmitter,
    pub(in crate::live_game) terrain: Option<TerrainRenderer>,
    terrain_loaded_subdir: Option<String>,
    pub(in crate::live_game) marine: MarineRenderer,
    precipitation: PrecipitationVisuals,
    wind_particles: WindParticlesVisuals,
    last_precip_time: Option<f64>,
    vehicles: VehicleVisuals,
    car_parts_cache: BTreeMap<i32, VehicleCarParts>,
    pub(in crate::live_game) cab_dash_cache: BTreeMap<NodeId, CabDashboardParts>,
    pub(in crate::live_game) cab_hybrid_roots_cache: BTreeMap<NodeId, (Vec<NodeId>, Vec<NodeId>)>,
    /// Deviation DEV-050: read-only per-`cab_root` retail cylinder arc & curved `32×8` rain-glass cache.
    pub(in crate::live_game) retail_cylinder_cache:
        BTreeMap<NodeId, passes::CachedRetailCylinderInfo>,
    pub(in crate::live_game) chase_panel_parts: Option<ChasePanelParts>,
    pub(in crate::live_game) cab_look_yaw: f32,
    /// Presentation-only 900-deg steering wheel, mouse look, look-to-apex, and cab inertia (DEV-043).
    pub cam_feel: CameraFeelState,
    pub(in crate::live_game) interp: InterpPoseCache,
    pub(in crate::live_game) sky_root: Option<NodeId>,
    sky_space: Option<NodeId>,
    sky_key: Option<NodeId>,
    pub(in crate::live_game) foreground_root: Option<NodeId>,
    pub wireframe: bool,
    pub fog_disabled: bool,
    pub show_mirror: bool,
    pub top_hud: openkor_ui::TopHudConfig,
    pub show_world_emitters: bool,
    /// Retail `TRUCK.INI` `dtl` (`0..=100`) driving `far_z` (`600..2200 m`) and LOD detail.
    pub detail_level: i16,
    /// Retail `TRUCK.INI` `grf` (`0..=100`) gating vehicle shadows (`>= 30`) and extra glares (`>= 50`).
    pub quality_level: i16,
    /// Deviation DEV-032: when `true`, forces highest LOD detail in main & mirror views.
    pub no_lod: bool,
    /// Deviation DEV-032: draw-distance & fog multiplier (`1.0..=2.0`, default `1.0`).
    pub draw_distance_scale: f32,
    /// Deviation DEV-034: when `true`, renders main world, mirrors, and cab via Clustered Forward+.
    pub clustered_lighting: bool,
    /// Deviation DEV-035: Sun/Moon Cascaded Shadow Maps quality tier (`Off` disables CSM passes).
    pub shadow_quality: ShadowQuality,
    /// Deviation DEV-037: Dynamic env cubemap, wet-road puddles, and GGX night specular quality tier.
    pub reflection_quality: ReflectionQuality,
    /// Staggered far-cascade CSM matrix & split cache (invalidated on world load, teleport, or quality change).
    pub(in crate::live_game) csm_cache: CsmCascadeCache,
    /// Deviation DEV-036: shared spotlight shadow atlas scheduler & static-cone cache.
    pub(in crate::live_game) spot_cache: SpotShadowAtlasCache,
    pub(in crate::live_game) spot_atlas_needs_invalidate: bool,
    last_spot_time: Option<f64>,
    /// Deviation DEV-037: amortized dynamic environment cubemap face scheduler.
    pub(in crate::live_game) env_probe_cache: EnvProbeCache,
    /// Deviation DEV-038: deferred SSR temporal history invalidation on teleports/resets/weather snaps.
    pub(in crate::live_game) ssr_history_needs_invalidate: bool,
    /// Presentation-only previous-tick sun/moon light direction for smooth high-refresh shadow
    /// interpolation across 60 Hz simulation ticks (cleared on reset / teleports / jumps).
    prev_sun_dir: Option<Vec3>,
    /// Deviation DEV-037: presentation-only weather-driven road wetness inertia.
    pub(in crate::live_game) surface_wetness: SurfaceWetnessState,
    /// Deviation DEV-040: opt-in per-pixel atmospheric height/horizon fog & outdoor streetlamp cones.
    pub atmospheric_fog_enabled: bool,
    /// Deviation DEV-040: opt-in dry-asphalt wheel-slip tire smoke emission.
    pub tire_smoke_enabled: bool,
    /// Deviation DEV-040: opt-in unified `Home`/`End` zoom (`1.00..=2.40`) across cab and chase views.
    pub unified_zoom: bool,
    /// Deviation DEV-040: continuous unified zoom `xpyramid` (`1.00..=2.40`, persisted in `openkor.ini`).
    pub zoom_xpyramid: f32,
    /// Retail Cab-view `xpyramid` FOV scale (`1.2..=2.0`, adjusted with `Home`/`End`).
    pub cab_xpyramid: f32,
    /// Exact column-major 4×4 `(view_4x4, proj_4x4)` from the last main 3D render pass
    /// (identical to WGSL `u.proj * (u.view * vec4(p, 1.0))`) for `dev_menu` 3D world labels.
    pub(in crate::live_game) last_main_view_proj: Option<([f32; 16], [f32; 16])>,
    /// Active top and side mirror bezel rects from the most recent `render()` call.
    pub(in crate::live_game) last_top_mirror_rect: Option<UiRect>,
    pub(in crate::live_game) last_side_mirrors: Vec<SideMirrorOverlay>,
    pub(in crate::live_game) last_draw_calls: u32,
    pub(in crate::live_game) last_active_lights_count: u32,
    pub(in crate::live_game) last_lights: Vec<DevLightInspectRow>,
    pub(in crate::live_game) last_cluster_stats: Option<DevClusterLightStats>,
    pub(in crate::live_game) last_csm_boxes: Vec<[[f32; 3]; 8]>,
    pub(in crate::live_game) last_vehicle_boxes: Vec<DevVehicleBoxRecord>,
    pub(in crate::live_game) want_cluster_stats: bool,
    pub(in crate::live_game) want_light_rows: bool,
    pub(in crate::live_game) want_vehicle_boxes: bool,
    pub(in crate::live_game) last_pass_timings: Vec<PassTimingEntry>,
    pub(in crate::live_game) dev_render_overrides: DevRenderOverrides,
    pub(in crate::live_game) last_cpu_phase_spans: Vec<(RenderCpuPhase, Instant, Duration)>,
    pub(in crate::live_game) last_scene_submit_stats: SceneSubmitStats,
    material_overrides_loaded: bool,
    /// Single-frame retail antiradar signal captured in `sync_audio_after_step` before clearing
    /// `v.sync.player_dist_20952` (`Vehicle_Sounds`, `vehicle.cpp:3430, 3724`).
    pub(in crate::live_game) last_radar_signal: f32,
    /// Synchronized `RD_LampKey` switch slot (`0..=3`) computed by `RadarDetectorState`.
    pub(in crate::live_game) last_radar_lamp_slot: i32,
    /// Visual-only spark pool for bullet & scrape impacts (keeps simulation `host.world.sparks` RNG untouched).
    bullet_sparks: SparksPool,
    bullet_fx_rng: u32,
    pub(in crate::live_game) bullet_dust: Vec<BulletDustFx>,
    /// Active 3x3 color-key road mine explosions (`mineExplose`, `Mine_ExplodeVisual`).
    pub(in crate::live_game) mine_explosions: Vec<MineExplosionFx>,
    /// Brief orange point-light flashes from hood-blow (`Lamp_Flash`) and mine explosions.
    pub(in crate::live_game) fx_flash_lights: Vec<FireFlashLightFx>,
    /// Active gas-station pump explosion bursts (`mnBlow3`) and lingering flame columns (`mnFire`).
    pub(in crate::live_game) gas_pump_bursts: Vec<GasPumpBurstFx>,
    pub(in crate::live_game) gas_pump_fires: Vec<GasPumpFireColumnFx>,
    /// Ballistic burning debris embers (`Effect59f070`/`Effect59bb90`) from pump/tanker blasts.
    pub(in crate::live_game) burning_debris: Vec<BurningDebrisFx>,
    /// Active `0.3 s` `Blow_Construct` hood ignition fire fountains.
    pub(in crate::live_game) hood_blow_fountains: Vec<HoodBlowFountainFx>,
    /// Vehicles that have already triggered their one-shot hood-blow flash (`blowkapot3Sound`).
    pub(in crate::live_game) active_fire_flash_cars: BTreeSet<TruckCarId>,
    /// Class-3 tanker vehicles that have already started their `BlowProcessTank` chain burst.
    tanker_explosion_started: BTreeSet<TruckCarId>,
    /// World-space engine positions for `"blowkapot3Sound"` triggers queued by `step_vehicle_particles`.
    pub(in crate::live_game) pending_blow_sounds: Vec<Vec3>,
    /// Retail `TRUCK.INI` sky-dome Z-parallax parameters (`skyzb = 0.0`, `skyfun = 0.997`).
    pub sky_zb: f32,
    pub sky_fun: f32,
    /// Cached `"Faza8Key"` switch node IDs + `(node_len, cluster_len, alive_cluster_sig)` key
    /// so we avoid scanning tens of thousands of scene nodes every render frame.
    faza8_cached_nodes: Vec<NodeId>,
    faza8_cache_sig: (usize, usize, u64),
    /// Cached conservative world-space shadow caster bounds per mounted room (rebuilt only when
    /// `faza8_cache_sig` changes so distant rooms reject in O(1) across every CSM cascade).
    pub(in crate::live_game) room_caster_spheres: BTreeMap<NodeId, BoundingSphere>,
    /// Last `frame_time` when `$$WeldingSparkles` emitted sparks (prevents flood while paused).
    last_welding_spark_time: f64,
    /// B3D Kind 25 ambient sound sources (`wa_fallSound`, `applauseSound`) collected in the
    /// latest main-camera visibility traversal for `WorldAudioPresenter`.
    pub last_visible_sound_sources: Vec<openkor_scene::VisibleSoundSource>,
    /// Bounded ring buffer of retail tire skidmark quads (`trace0` / `trace1`).
    pub(in crate::live_game) skidmark_quads: VecDeque<SkidmarkQuadFx>,
    /// Previous wheel sample per slot for `Trail_Follow` strip continuity.
    pub(in crate::live_game) last_trail_wheel: BTreeMap<usize, TrailWheelState>,
    /// Presentation-only scenery/vehicle impact debris chunks (`Fx_DebrisBurst`).
    pub(in crate::live_game) debris_chunks: VecDeque<DebrisChunkFx>,
    /// Presentation-only ice/sand/dirt wheel spray droplets (`Gauge_Create`).
    pub(in crate::live_game) spray_drops: VecDeque<SprayDropFx>,
    /// Active world-positioned animated lightning bolt sheets (`SkyEffect`, `0.7 s`).
    pub(in crate::live_game) lightning_bolts: Vec<LightningBoltFx>,
    last_lightning_spawn_time: f64,
    /// Set to `true` when a new storm lightning bolt spawns (drained by audio for `Thunder`).
    pub(in crate::live_game) pending_thunder_sfx: bool,
    /// Presentation-only vehicle exhaust smoke (`msmoke00..03`), wet-road/wading wheel spray
    /// (`mvapor00..03`), gravel wheel dust (`dust00..03`), and engine fire/smoke (`burn01..03`).
    pub(in crate::live_game) vehicle_particles: VecDeque<VehicleParticle>,
    particle_tick: u32,
    scratch_spark_segs: Vec<SparkLineSegment>,
    scratch_fx_lines: Vec<Vertex3D>,
    scratch_dust_quads: Vec<Vertex3D>,
    scratch_parked_shadows: Vec<Vertex3D>,
    scratch_tree_shadows_0: Vec<Vertex3D>,
    scratch_tree_shadows_1: Vec<Vertex3D>,
    tree_shadow_ground_cache: BTreeMap<NodeId, (Vec3, Vec3)>,
    /// Presentation-only 6-plane volumetric lamp cone table (`VehGlowManager`, Layer 3).
    veh_glow_table: VehGlowTable,
    scratch_stop_beams: Vec<Vertex3D>,
    scratch_rvrs_beams: Vec<Vertex3D>,
    /// Presentation-only `Sign_Swing` spring sway states & current crown offsets per tree node.
    tree_springs: BTreeMap<NodeId, TreeSpringState>,
    pub(in crate::live_game) tree_sway_offsets: BTreeMap<NodeId, [f32; 2]>,
    scratch_particle_buckets: [Vec<Vertex3D>; 15],
}

impl Default for LiveWorldRenderer {
    fn default() -> Self {
        Self::new(true)
    }
}

impl LiveWorldRenderer {
    #[must_use]
    pub fn new(show_mirror: bool) -> Self {
        Self {
            assets: SceneAssetBank::new(),
            classic_mode: false,
            graphics_preset: openkor_ui::GraphicsPreset::High,
            cabin_3d: Cabin3dBank::new(),
            cubemap_cabin: CubeMapCabinBank::new(),
            vehicle_3d: Vehicle3dBank::new(),
            active_cabin_cam_idx: 0,
            prev_cabin_cam_idx: 0,
            active_cabin_cam_prefix: None,
            registered_clusters: BTreeSet::new(),
            last_synced_cluster_sig: None,
            submitter: SceneSubmitter::new(),
            terrain: None,
            terrain_loaded_subdir: None,
            marine: MarineRenderer::new(),
            precipitation: PrecipitationVisuals::new(),
            wind_particles: WindParticlesVisuals::default(),
            last_precip_time: None,
            vehicles: VehicleVisuals::default(),
            car_parts_cache: BTreeMap::new(),
            cab_dash_cache: BTreeMap::new(),
            cab_hybrid_roots_cache: BTreeMap::new(),
            retail_cylinder_cache: BTreeMap::new(),
            chase_panel_parts: None,
            cab_look_yaw: 0.0,
            cam_feel: CameraFeelState::default(),
            interp: InterpPoseCache::default(),
            sky_root: None,
            sky_space: None,
            sky_key: None,
            foreground_root: None,
            wireframe: false,
            fog_disabled: false,
            show_mirror,
            top_hud: openkor_ui::TopHudConfig::default(),
            show_world_emitters: true,
            detail_level: 100,
            quality_level: 100,
            no_lod: false,
            draw_distance_scale: 1.0,
            clustered_lighting: false,
            shadow_quality: ShadowQuality::Off,
            reflection_quality: ReflectionQuality::Off,
            csm_cache: CsmCascadeCache::default(),
            spot_cache: SpotShadowAtlasCache::default(),
            spot_atlas_needs_invalidate: false,
            last_spot_time: None,
            env_probe_cache: EnvProbeCache::default(),
            ssr_history_needs_invalidate: false,
            prev_sun_dir: None,
            surface_wetness: SurfaceWetnessState::default(),
            atmospheric_fog_enabled: false,
            tire_smoke_enabled: false,
            unified_zoom: false,
            zoom_xpyramid: 1.60,
            cab_xpyramid: 2.0,
            last_main_view_proj: None,
            last_top_mirror_rect: None,
            last_side_mirrors: Vec::new(),
            last_draw_calls: 0,
            last_active_lights_count: 0,
            last_lights: Vec::new(),
            last_cluster_stats: None,
            last_csm_boxes: Vec::new(),
            last_vehicle_boxes: Vec::new(),
            want_cluster_stats: false,
            want_light_rows: false,
            want_vehicle_boxes: false,
            last_pass_timings: Vec::new(),
            dev_render_overrides: DevRenderOverrides::default(),
            last_cpu_phase_spans: Vec::with_capacity(12),
            last_scene_submit_stats: SceneSubmitStats::default(),
            material_overrides_loaded: false,
            last_radar_signal: 0.0,
            last_radar_lamp_slot: 0,
            bullet_sparks: SparksPool::default(),
            bullet_fx_rng: 0x1234_5678,
            bullet_dust: Vec::new(),
            mine_explosions: Vec::new(),
            fx_flash_lights: Vec::new(),
            gas_pump_bursts: Vec::new(),
            gas_pump_fires: Vec::new(),
            burning_debris: Vec::new(),
            hood_blow_fountains: Vec::new(),
            active_fire_flash_cars: BTreeSet::new(),
            tanker_explosion_started: BTreeSet::new(),
            pending_blow_sounds: Vec::new(),
            sky_zb: 0.0,
            sky_fun: 0.997,
            faza8_cached_nodes: Vec::new(),
            faza8_cache_sig: (0, 0, 0),
            room_caster_spheres: BTreeMap::new(),
            last_welding_spark_time: -1.0,
            last_visible_sound_sources: Vec::new(),
            skidmark_quads: VecDeque::new(),
            last_trail_wheel: BTreeMap::new(),
            debris_chunks: VecDeque::new(),
            spray_drops: VecDeque::new(),
            lightning_bolts: Vec::new(),
            last_lightning_spawn_time: -100.0,
            pending_thunder_sfx: false,
            vehicle_particles: VecDeque::new(),
            particle_tick: 0,
            scratch_spark_segs: Vec::new(),
            scratch_fx_lines: Vec::new(),
            scratch_dust_quads: Vec::new(),
            scratch_parked_shadows: Vec::new(),
            scratch_tree_shadows_0: Vec::new(),
            scratch_tree_shadows_1: Vec::new(),
            tree_shadow_ground_cache: BTreeMap::new(),
            veh_glow_table: VehGlowTable::new(),
            scratch_stop_beams: Vec::new(),
            scratch_rvrs_beams: Vec::new(),
            tree_springs: BTreeMap::new(),
            tree_sway_offsets: BTreeMap::new(),
            scratch_particle_buckets: std::array::from_fn(|_| Vec::new()),
        }
    }

    /// Clears transient per-world FX, camera projection, and antiradar presentation state.
    pub fn reset_transient_fx(&mut self) {
        self.bullet_sparks = SparksPool::default();
        self.bullet_dust.clear();
        self.mine_explosions.clear();
        self.fx_flash_lights.clear();
        self.gas_pump_bursts.clear();
        self.gas_pump_fires.clear();
        self.burning_debris.clear();
        self.hood_blow_fountains.clear();
        self.active_fire_flash_cars.clear();
        self.tanker_explosion_started.clear();
        self.pending_blow_sounds.clear();
        self.faza8_cached_nodes.clear();
        self.faza8_cache_sig = (0, 0, 0);
        self.room_caster_spheres.clear();
        self.tree_shadow_ground_cache.clear();
        self.veh_glow_table.clear();
        self.tree_springs.clear();
        self.tree_sway_offsets.clear();
        self.last_welding_spark_time = -1.0;
        self.last_visible_sound_sources.clear();
        self.skidmark_quads.clear();
        self.last_trail_wheel.clear();
        self.debris_chunks.clear();
        self.spray_drops.clear();
        self.lightning_bolts.clear();
        self.last_lightning_spawn_time = -100.0;
        self.pending_thunder_sfx = false;
        self.vehicle_particles.clear();
        self.last_radar_signal = 0.0;
        self.last_radar_lamp_slot = 0;
        self.last_main_view_proj = None;
        self.last_top_mirror_rect = None;
        self.last_side_mirrors.clear();
        self.cab_dash_cache.clear();
        self.cab_hybrid_roots_cache.clear();
        self.retail_cylinder_cache.clear();
        self.chase_panel_parts = None;
        self.marine.reset();
        self.precipitation.reset();
        self.wind_particles.reset();
        self.last_precip_time = None;
        self.last_spot_time = None;
        self.prev_sun_dir = None;
        self.surface_wetness.reset();
        self.invalidate_shadow_caches();
        self.invalidate_env_probe_cache();
        self.interp.clear();
    }

    /// Invalidates both CSM cascade and spotlight shadow atlas caches (call on world load, reset,
    /// teleport, room-stream change, or `ShadowQuality` change).
    pub(in crate::live_game) fn invalidate_shadow_caches(&mut self) {
        self.csm_cache.invalidate();
        self.spot_cache.invalidate();
        self.spot_atlas_needs_invalidate = true;
        self.ssr_history_needs_invalidate = true;
    }

    /// Invalidates the dynamic environment cubemap cache so all 6 faces rebuild synchronously
    /// on the next frame (call on world load, reset, room-stream change, or quality switch).
    pub(in crate::live_game) fn invalidate_env_probe_cache(&mut self) {
        self.env_probe_cache.invalidate();
        self.ssr_history_needs_invalidate = true;
    }

    /// Snaps presentation-only surface wetness & rebuilds the environment cubemap on the next
    /// frame (called after abrupt `dev_menu` weather jumps).
    pub(in crate::live_game) fn snap_surface_wetness(&mut self) {
        self.surface_wetness.snap_next();
        self.env_probe_cache.invalidate();
        self.ssr_history_needs_invalidate = true;
    }

    /// Captures start-of-tick `prev` render poses right before `host.step_frame()` runs.
    pub fn capture_prev_poses(&mut self, host: &NativeWorldHost, wiper_rot_y: f32) {
        self.interp.capture_from_host(host, wiper_rot_y);
        self.prev_sun_dir = host.env.last_weather.as_ref().map(|w| {
            let p = build_live_weather_params(
                w,
                host.world.core.weather.active_hour(),
                0.0,
                host.env.lightning_flags,
                host.env.clock.main_view_time,
            );
            p.sun_dir
        });
    }

    /// Clears cached `prev` poses so the next render snaps cleanly to live `host` state.
    pub fn clear_interp_poses(&mut self) {
        self.interp.clear();
        self.prev_sun_dir = None;
        for p in &mut self.vehicle_particles {
            p.prev_pos = p.pos;
            p.prev_age = p.age;
            p.prev_swirl_rad = p.swirl_rad;
        }
        for sp in &mut self.spray_drops {
            sp.prev_pos = sp.pos;
        }
        for d in &mut self.debris_chunks {
            d.prev_pos = d.pos;
            d.prev_spin_angle = d.spin_angle;
        }
    }

    /// Releases all GPU-cached cluster textures/masks/backdrops/static slabs and terrain slabs cleanly.
    pub fn clear_gpu_assets(&mut self, engine: &mut RenderEngine) {
        self.assets.unload_all(engine);
        self.cabin_3d.unload_all(engine);
        self.cubemap_cabin.unload_all(engine);
        self.vehicle_3d.unload_all(engine);
        engine.clear_side_mirror_targets();
        self.active_cabin_cam_idx = 0;
        self.prev_cabin_cam_idx = 0;
        self.active_cabin_cam_prefix = None;
        self.cam_feel.set_custom_cab_limits(None);
        if let Some(terrain) = self.terrain.as_mut() {
            terrain.clear_gpu_assets(engine);
        }
        self.registered_clusters.clear();
        self.last_synced_cluster_sig = None;
        self.material_overrides_loaded = false;
        self.vehicles = VehicleVisuals::default();
        self.car_parts_cache.clear();
        self.cab_dash_cache.clear();
        self.cab_hybrid_roots_cache.clear();
        self.retail_cylinder_cache.clear();
        self.chase_panel_parts = None;
        self.cab_look_yaw = 0.0;
        self.sky_root = None;
        self.sky_space = None;
        self.sky_key = None;
        self.foreground_root = None;
        self.reset_transient_fx();
    }

    /// Synchronizes `SceneAssetBank`, sky handles, vehicle templates, and `TerrainRenderer`
    /// with the currently mounted clusters in `host.env.scene`.
    /// Returns stale GPU cluster IDs whose scene clusters have been unmounted.
    #[must_use]
    pub fn stale_gpu_clusters(&self, host: &NativeWorldHost) -> Vec<ClusterId> {
        let mounted_ids: BTreeSet<ClusterId> = host
            .env
            .scene
            .mounted_cluster_res_paths()
            .into_iter()
            .map(|(cid, _, _)| cid)
            .collect();
        self.registered_clusters
            .difference(&mounted_ids)
            .copied()
            .collect()
    }

    /// Returns the mounted heightfield terrain cluster (`"aa"` in SP or `"tr"` in MP Trial)
    /// and its owning room name (`"room_aa_000"` / `"room_tr_000"`).
    fn active_terrain_target(host: &NativeWorldHost) -> Option<(ClusterId, &'static str)> {
        if let Some(cid) = host.env.scene.map_cluster_id("aa") {
            Some((cid, "room_aa_000"))
        } else {
            host.env
                .scene
                .map_cluster_id("tr")
                .map(|cid| (cid, "room_tr_000"))
        }
    }

    /// Returns `true` if `TerrainRenderer` currently holds a stale GPU slab or tiles from a
    /// different `scene_subdir` (`ENV/` vs `MTR/`).
    #[must_use]
    pub fn needs_terrain_unload(&self, host: &NativeWorldHost) -> bool {
        let subdir_mismatch = self
            .terrain_loaded_subdir
            .as_deref()
            .is_some_and(|dir| !dir.eq_ignore_ascii_case(&host.env.scene.scene_subdir));
        if subdir_mismatch {
            return true;
        }
        Self::active_terrain_target(host).is_none()
            && self
                .terrain
                .as_ref()
                .is_some_and(TerrainRenderer::has_gpu_slab)
    }

    /// Unloads GPU assets for any unmounted map cluster so room streaming never leaks VRAM.
    pub fn unload_stale_clusters(&mut self, engine: &mut RenderEngine, host: &NativeWorldHost) {
        let stale = self.stale_gpu_clusters(host);
        if !stale.is_empty() {
            self.last_synced_cluster_sig = None;
        }
        for cid in stale {
            self.assets.unload_cluster(engine, cid);
            self.registered_clusters.remove(&cid);
        }
        let subdir_mismatch = self
            .terrain_loaded_subdir
            .as_deref()
            .is_some_and(|dir| !dir.eq_ignore_ascii_case(&host.env.scene.scene_subdir));
        if (subdir_mismatch || Self::active_terrain_target(host).is_none())
            && let Some(terrain) = self.terrain.as_mut()
            && terrain.has_gpu_slab()
        {
            terrain.clear_gpu_assets(engine);
        }
        if subdir_mismatch {
            self.terrain = None;
            self.terrain_loaded_subdir = None;
        }
    }

    /// Returns mounted clusters not yet registered in `SceneAssetBank`, strictly ordered with
    /// base clusters (`is_base == true`, e.g. `COMMON.RES`) before non-base packs so palette
    /// inheritance stays intact.
    #[must_use]
    pub fn unregistered_mounted_clusters(
        &self,
        host: &NativeWorldHost,
    ) -> Vec<(ClusterId, String, bool)> {
        let mounted = host.env.scene.mounted_cluster_res_paths();
        let mut out = Vec::new();
        for &(cid, res_path, is_base) in mounted.iter().filter(|&&(_, _, base)| base) {
            if !self.registered_clusters.contains(&cid) {
                out.push((cid, res_path.to_owned(), is_base));
            }
        }
        for &(cid, res_path, is_base) in mounted.iter().filter(|&&(_, _, base)| !base) {
            if !self.registered_clusters.contains(&cid) {
                out.push((cid, res_path.to_owned(), is_base));
            }
        }
        out
    }

    /// Registers a single mounted cluster `.res` pack into `SceneAssetBank` (idempotent).
    pub fn register_single_cluster(
        &mut self,
        host: &NativeWorldHost,
        cid: ClusterId,
        res_path: &str,
        is_base: bool,
    ) {
        if self.registered_clusters.insert(cid) {
            self.last_synced_cluster_sig = None;
            if let Err(err) =
                self.assets
                    .register_cluster_from_vfs(cid, host.env.vfs.as_ref(), res_path, is_base)
            {
                log::warn!(
                    "live_game: failed to register {}cluster {res_path}: {err}",
                    if is_base { "base " } else { "" }
                );
            }
        }
    }

    /// Returns `true` if `COMMON/TRUCKS.B3D` vehicle templates, `COMMON.B3D` sky roots, or
    /// `materials.ini` semantic overrides still need one-time discovery.
    #[must_use]
    pub fn needs_visuals_or_sky_discovery(&self, host: &NativeWorldHost) -> bool {
        !self.material_overrides_loaded
            || (self.vehicles.trucks_cluster.is_none()
                && host.env.scene.common_cluster_id("trucks").is_some())
            || (self.sky_root.is_none() && host.env.scene.common_cluster_id("common").is_some())
    }

    /// Discovers `COMMON/TRUCKS.B3D` vehicle templates, `COMMON.B3D` sky dome, and optional
    /// `materials.ini` semantic material overrides once mounted.
    pub fn discover_visuals_and_sky(&mut self, host: &NativeWorldHost) {
        if !self.material_overrides_loaded {
            self.assets
                .load_material_overrides_from_vfs(host.env.vfs.as_ref(), "materials.ini");
            self.material_overrides_loaded = true;
        }
        if self.vehicles.trucks_cluster.is_none()
            && let Some(trucks_cid) = host.env.scene.common_cluster_id("trucks")
        {
            self.vehicles = VehicleVisuals::discover(&host.env.scene.graph, trucks_cid);
            self.car_parts_cache.clear();
        }
        if self.sky_root.is_none()
            && let Some(common_cid) = host.env.scene.common_cluster_id("common")
        {
            self.sky_space = host.env.scene.graph.find_by_name("SkyDomeSpace");
            self.sky_key = host.env.scene.graph.find_by_name("SkyDomeKey");
            self.foreground_root = host.env.scene.graph.find_by_name("Foreground_object");
            self.sky_root = host
                .env
                .scene
                .graph
                .find_by_name("sky_env")
                .or_else(|| host.env.scene.graph.find_by_name("Background_object"))
                .or_else(|| self.sky_key.map(|id| host.env.scene.graph.node_root(id)))
                .or_else(|| {
                    host.env.scene.graph.rooms().iter().copied().find(|&rid| {
                        host.env
                            .scene
                            .graph
                            .node(rid)
                            .is_some_and(|n| n.cluster == common_cid)
                    })
                });
        }
    }

    /// Returns `true` if `TerrainRenderer` should be initialized now (`"aa"` or `"tr"` mounted
    /// and tiles for the active `scene_subdir` not yet loaded).
    #[must_use]
    pub fn needs_terrain_renderer_init(&self, host: &NativeWorldHost) -> bool {
        Self::active_terrain_target(host).is_some()
            && !self
                .terrain_loaded_subdir
                .as_deref()
                .is_some_and(|dir| dir.eq_ignore_ascii_case(&host.env.scene.scene_subdir))
    }

    /// Lazily loads `TerrainRenderer` when `"aa"` or `"tr"` is mounted (idempotent per subdir).
    pub fn init_terrain_renderer_if_needed(&mut self, host: &NativeWorldHost) {
        if self.needs_terrain_renderer_init(host) {
            self.terrain_loaded_subdir = Some(host.env.scene.scene_subdir.clone());
            match TerrainRenderer::load_from_vfs(
                host.env.vfs.as_ref(),
                &host.env.scene.scene_subdir,
            ) {
                Ok(t) => self.terrain = Some(t),
                Err(err) => {
                    self.terrain = None;
                    log::warn!("live_game: terrain emitter unavailable: {err}");
                }
            }
        }
    }

    #[inline]
    fn alive_cluster_sig(graph: &openkor_scene::SceneGraph) -> u64 {
        graph
            .clusters()
            .iter()
            .filter(|c| c.alive)
            .fold(0u64, |acc, c| {
                acc.wrapping_mul(131).wrapping_add(u64::from(c.id.0) + 1)
            })
    }

    pub fn sync_with_host(&mut self, engine: &mut RenderEngine, host: &NativeWorldHost) {
        let cluster_sig = (
            host.env.scene.graph.clusters().len(),
            Self::alive_cluster_sig(&host.env.scene.graph),
        );
        if self.last_synced_cluster_sig == Some(cluster_sig)
            && !self.needs_visuals_or_sky_discovery(host)
            && !self.needs_terrain_unload(host)
            && !self.needs_terrain_renderer_init(host)
        {
            return;
        }
        self.unload_stale_clusters(engine, host);
        for (cid, res_path, is_base) in self.unregistered_mounted_clusters(host) {
            self.register_single_cluster(host, cid, &res_path, is_base);
        }
        self.discover_visuals_and_sky(host);
        self.init_terrain_renderer_if_needed(host);
        self.last_synced_cluster_sig = Some(cluster_sig);
    }

    /// Copies the latest bounded [`PassProfiler`] timing samples from [`RenderEngine`] into
    /// `self.last_pass_timings` for the `F11` Dev Menu Tab 5 Pass Timings table.
    pub fn sync_pass_timings(&mut self, engine: &RenderEngine) {
        self.last_pass_timings = engine
            .last_pass_timings()
            .iter()
            .take(MAX_PROFILED_PASSES)
            .map(|s| PassTimingEntry {
                label: s.label.clone(),
                cpu_ms: s.cpu_ms,
                gpu_ms: s.gpu_ms,
            })
            .collect();
    }

    /// Renders one complete mirror sub-viewport (sky dome + marine sea + B3D rooms +
    /// Almazny heightfield terrain + live vehicles + precipitation & particle FX) strictly
    /// clipped to `mirror_rect`, traversing `host.env.scene.graph` read-only via [`SceneOverrides`].
    fn render_mirror_subview(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        mirror_ctx: &MirrorPassCtx<'_>,
        spec: MirrorSubviewSpec,
    ) -> Result<usize, RenderError> {
        let MirrorSubviewSpec {
            mirror_forward_world,
            mirror_rect,
            unclipped_glass,
            unclipped_fov_w,
            hide_player,
            use_forward_hemi,
        } = spec;
        if mirror_rect.width == 0 || mirror_rect.height == 0 {
            return Ok(0);
        }
        let vfs = ctx.vfs;
        let sky_clear_color = ctx.weather_out.sky_clear_color;
        let fog_scope = ctx.weather_out.fog_scope;
        let sky_idx = ctx.weather_out.sky_idx;
        let frame_time = ctx.frame_time;
        let eff_alpha = ctx.eff_alpha;
        let common_cluster = ctx.common_cluster;
        let mirror_root = mirror_ctx.mirror_root;
        let extra_lights = mirror_ctx.extra_lights;
        let precip_in = mirror_ctx.frame_precip_in;
        let all_seen_rooms = mirror_ctx.all_seen_rooms;
        let vehicle_items = mirror_ctx.vehicle_items;
        // Raw scene-graph vehicle instances are already hidden in `ctx.base_overrides` so
        // mirrored world passes never double-draw static instances alongside live animated vehicles.
        // Offscreen `ForwardHemi` RTT targets already clear color+depth via `begin_side_mirror_pass`.
        if !use_forward_hemi {
            engine.clear(
                ClearFlags::COLOR_AND_DEPTH,
                sky_clear_color,
                1.0,
                Some(mirror_rect),
            );
        }

        let mirror_forward_view = mirror_forward_world.inverse();
        let mirror_cam_pos = Vec3::new(
            mirror_forward_world.m[9],
            mirror_forward_world.m[10],
            mirror_forward_world.m[11],
        );
        let mirror_back_fwd = Vec3::new(
            -mirror_forward_world.m[3],
            -mirror_forward_world.m[4],
            -mirror_forward_world.m[5],
        );
        let mirror_cam_yaw = extract_camera_yaw(mirror_back_fwd);
        let mirror_far_z = fog_scope.fog_end.max(450.0);
        // Use `near_z = 0.20` (instead of `1.0`) so the player's own cab door/fender sitting
        // `0.2..1.0 m` behind `point(0)` is never near-plane sliced, and preserve the unclipped
        // mirror aspect `unclipped_fov_w` (`g_mvH / g_mvW`) when a side mirror touches a screen edge.
        let mut mirror_cam = build_mirror_camera(
            &mirror_forward_view,
            mirror_rect,
            0.20,
            mirror_far_z,
            fog_scope,
        );
        mirror_cam.lod_config.no_lod = self.no_lod;
        mirror_cam.lod_config.hidpi_drawable_height = Some(ctx.native_h);
        mirror_cam.proj_mat = build_perspective_proj(1.0, unclipped_fov_w.max(0.1), true, None);
        if let Some(unclipped) = unclipped_glass {
            apply_mirror_subrect_proj(&mut mirror_cam.proj_mat, unclipped, mirror_rect);
        }
        let mirror_params = FrameRenderParams {
            win_rect: [
                mirror_rect.x as i32,
                mirror_rect.y as i32,
                (mirror_rect.x + mirror_rect.width) as i32,
                (mirror_rect.y + mirror_rect.height) as i32,
            ],
            logical_size: (mirror_rect.width, mirror_rect.height),
            wireframe: self.wireframe,
            fog_override_disabled: self.fog_disabled,
            is_sky_pass: false,
            disable_shadows: use_forward_hemi,
            emissive_gain_override: None,
        };
        let mirror_compile_opts = DrawCompileOptions {
            frame_time,
            camera_world_pos: mirror_cam_pos,
            camera_yaw: mirror_cam_yaw,
            lit_procedural_trees: use_forward_hemi || self.clustered_lighting,
            ..DrawCompileOptions::default()
        };
        let mirror_emit_ctx = WorldEmitterCamera {
            camera: &mirror_cam,
            camera_world_pos: mirror_cam_pos,
            camera_yaw: mirror_cam_yaw,
            fog_scope,
            global_lights: extra_lights,
            frame_time_secs: frame_time,
            params: mirror_params,
        };

        let mut batches = 0usize;

        // 1. Mirrored sky dome: layer `Observer`'s translation (preserving its rotation) at
        //    `mirror_cam_pos` via `SceneOverrides` so `sun_g0`, `moon_g0`, and `sky_lamp*`
        //    stay centered on the mirror camera without ~10 deg parallax shift or graph mutation.
        if let Some(sky_root) = self.sky_root {
            let mut mirror_sky_ov = SceneOverrides::default();
            if let Some((obs_id, mut obs_mat)) = ctx.observer_node_and_mat {
                obs_mat.m[9] = mirror_cam_pos.x;
                obs_mat.m[10] = mirror_cam_pos.y;
                obs_mat.m[11] = mirror_cam_pos.z;
                mirror_sky_ov.set_matrix(&host.env.scene.graph, obs_id, obs_mat);
            }
            let stats = self.submitter.render_sky_pass_with_overrides(
                engine,
                &mut self.assets,
                &host.env.scene.graph,
                LayeredOverrides::layered(ctx.base_overrides, &mirror_sky_ov),
                sky_root,
                self.sky_space,
                self.sky_key,
                &mirror_cam,
                mirror_cam_pos,
                sky_idx,
                None,
                self.sky_zb,
                self.sky_fun,
                &mirror_compile_opts,
                &mirror_params,
                Some(vfs),
            )?;
            batches += stats.batches_submitted;
        }
        // 1b. Mirrored storm lightning bolts strictly in the sky layer (before terrain, rooms,
        //     trees, and vehicles so `flash`'s `noz` sheet never draws in front of world geometry).
        if self.show_world_emitters
            && let Some(common_clu) = common_cluster
        {
            let wv = WeatherVisuals::default();
            let mirror_weather = RenderWeatherFrameOutput {
                preset: WeatherPreset::Storm,
                sky_clear_color,
                sky_idx,
                fog_scope,
                directional_light: ctx.weather_out.directional_light,
                lightning_flash_active: !self.lightning_bolts.is_empty(),
            };
            for bolt in &self.lightning_bolts {
                if wv.render_lightning_bolt_world(
                    engine,
                    &mut self.assets,
                    &host.env.scene.graph,
                    common_clu,
                    &mirror_emit_ctx,
                    &mirror_weather,
                    bolt.pos,
                    bolt.age,
                    Some(vfs),
                )? {
                    batches += 1;
                }
            }
        }

        // 2. Begin per-mirror lighting strictly AFTER mirrored sky dome:
        //    - Offscreen Pass 1.5 side-mirror RTTs ALWAYS use `ForwardHemi` (never `Clustered`
        //      compute dispatch or main-pass split, Deviation DEV-047).
        //    - Inline Classic / Top mirrors use `Clustered` when enabled (Deviation DEV-034).
        let base_layered = LayeredOverrides::single(ctx.base_overrides);
        let mut mirror_hemi_active = false;
        let mirror_clustered_active = if use_forward_hemi {
            let (sky_amb, gnd_amb, dir_lights, local_lights) = if let Some(cl) =
                mirror_ctx.clustered
            {
                let mut candidates: Vec<(f64, usize, LightDesc)> = Vec::new();
                for (i, &l) in cl.dynamic_lights.iter().enumerate() {
                    if l.range <= 0.0 {
                        continue;
                    }
                    let d = Vec3::new(
                        l.position[0] - mirror_cam_pos.x,
                        l.position[1] - mirror_cam_pos.y,
                        l.position[2] - mirror_cam_pos.z,
                    );
                    let max_d = f64::from(l.range) + 180.0;
                    let dist_sq = d.length_sq();
                    if dist_sq <= max_d * max_d {
                        candidates.push((dist_sq, i, l));
                    }
                }
                candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                let top_locals: Vec<LightDesc> = candidates
                    .into_iter()
                    .take(16)
                    .map(|(_, _, mut l)| {
                        l.shadow_slot = -1;
                        l.shadow_strength = 0.0;
                        l
                    })
                    .collect();
                (
                    cl.sky_ambient,
                    cl.ground_ambient,
                    cl.directional_lights.clone(),
                    top_locals,
                )
            } else {
                let (sa, ga) = compute_hemisphere_ambient(
                    ctx.live_weather.sky_amb_rgb,
                    ctx.live_weather.env_amb_rgb,
                    ctx.live_weather.is_night,
                    ctx.live_weather.lightning_flash,
                );
                let mut dirs = Vec::with_capacity(2);
                dirs.push(map_scene_light(&ctx.weather_out.directional_light));
                if let Some(ll) =
                    build_storm_lightning_directional_light(ctx.live_weather.lightning_flash, None)
                {
                    dirs.push(ll);
                }
                (sa, ga, dirs, Vec::new())
            };
            engine.begin_forward_hemi_view(&ForwardHemiViewDesc {
                sky_ambient: sky_amb,
                ground_ambient: gnd_amb,
                hemi_up: [0.0, 0.0, 1.0],
                directional_lights: &dir_lights,
                local_lights: &local_lights,
            });
            mirror_hemi_active = true;
            false
        } else if let Some(cl) = mirror_ctx.clustered {
            let mirror_scene_lamps = collect_cluster_lights_in_frustum(
                &host.env.scene.graph,
                base_layered,
                &cl.exclude_clusters,
                &mirror_cam,
                mirror_cam.far_z as f32,
                eff_alpha,
            );
            let mut mirror_local_lights: Vec<LightDesc> =
                Vec::with_capacity(cl.dynamic_lights.len() + mirror_scene_lamps.len());
            for &l in &cl.dynamic_lights {
                let lp = Vec3::new(l.position[0], l.position[1], l.position[2]);
                let reach = mirror_far_z + f64::from(l.range.max(0.0));
                if (lp - mirror_cam_pos).length() <= reach {
                    mirror_local_lights.push(l);
                }
            }
            for lamp in &mirror_scene_lamps {
                let mut mapped = map_scene_light(lamp);
                if mapped.kind == LightType::Spot {
                    let key = SpotShadowKey::static_spot(mapped.position, mapped.direction);
                    if let Some(&(slot, strength)) = cl.spot_assignments.get(&key) {
                        mapped.shadow_slot = slot;
                        mapped.shadow_strength = strength;
                    }
                }
                mirror_local_lights.push(mapped);
            }
            prioritize_clustered_local_lights(&mut mirror_local_lights, mirror_cam_pos);
            let mirror_root_view = PortalViewState::from_camera(&mirror_cam);
            let mirror_dev_vp =
                mirror_root_view.to_device_viewport(&mirror_root_view, mirror_params.win_rect);
            let (mirror_view_4x4, _) = build_d3d_camera_matrices(
                &mirror_root_view.cam_view_mat,
                &mirror_root_view.proj_mat,
                mirror_root_view.near_z,
                None,
            );
            engine.begin_clustered_view(&ClusteredViewDesc {
                view_matrix: mirror_view_4x4,
                proj_matrix: mirror_dev_vp.proj_4x4,
                pixel_viewport: PixelViewport {
                    x: mirror_dev_vp.rect[0],
                    y: mirror_dev_vp.rect[1],
                    width: mirror_dev_vp.rect[2],
                    height: mirror_dev_vp.rect[3],
                    min_depth: 0.0,
                    max_depth: 1.0,
                },
                near_z: mirror_cam.near_z as f32,
                far_z: mirror_cam.far_z as f32,
                sky_ambient: cl.sky_ambient,
                ground_ambient: cl.ground_ambient,
                hemi_up: [0.0, 0.0, 1.0],
                directional_lights: &cl.directional_lights,
                local_lights: &mirror_local_lights,
            });
            true
        } else {
            false
        };

        let mirror_world_res = (|| -> Result<usize, RenderError> {
            let mut world_batches = 0usize;
            // Collect mirrored B3D visibility first so we know whether `room_aa_000` is visited,
            // then render Almazny heightfield terrain BEFORE rooms so translucent `mat_water` lakes
            // blend cleanly over the terrain lakebed in mirrors as well.
            let vis = collect_visible_interpolated_with_overrides(
                &host.env.scene.graph,
                base_layered,
                mirror_root,
                &mirror_cam,
                eff_alpha,
            );
            let mut mirror_seen_rooms: BTreeSet<NodeId> =
                vis.visited_rooms.iter().copied().collect();
            for pkt in &vis.packets {
                mirror_seen_rooms.insert(host.env.scene.graph.node_root(pkt.node));
            }

            // 3b. Mirrored heightfield terrain (`aa` in SP or `tr` in MP Trial / `terrain0..2.raw`;
            //     `TerrainRenderer` already flips culling on `mirror_parity`).
            if self.show_world_emitters
                && let Some((terrain_clu, terrain_room)) = Self::active_terrain_target(host)
                && let Some(terrain) = self.terrain.as_mut()
            {
                let terrain_visible =
                    host.env
                        .scene
                        .graph
                        .find_by_name(terrain_room)
                        .is_none_or(|rid| {
                            mirror_seen_rooms.contains(&rid) || all_seen_rooms.contains(&rid)
                        });
                if terrain_visible {
                    let tris = terrain.render_terrain_and_foliage(
                        engine,
                        &mut self.assets,
                        &host.env.scene.graph,
                        terrain_clu,
                        &mirror_emit_ctx,
                        true,
                        false,
                        Some(vfs),
                    )?;
                    if tris > 0 {
                        world_batches += 1;
                    }
                }
            }

            // 4. Mirrored B3D rooms.
            if !vis.packets.is_empty() {
                let compiled = compile_scene_draws_with_overrides(
                    &host.env.scene.graph,
                    base_layered,
                    &vis,
                    None,
                    &[],
                    &[],
                    extra_lights,
                    None,
                    &mirror_compile_opts,
                    |c| self.assets.palette_for_cluster(c),
                    |c, idx| self.assets.tex_meta(c, idx),
                    |c, idx| self.assets.mask_dims(c, idx),
                );
                let stats = self.submitter.submit_compiled_frame(
                    engine,
                    &mut self.assets,
                    &host.env.scene.graph,
                    &vis,
                    &compiled,
                    &mirror_params,
                    Some(vfs),
                )?;
                world_batches += stats.batches_submitted;
            }

            // 4b. Mirrored coastal sea (`Gf_Sea`: `bd`/`be`/`bf`/`bg`, drawn AFTER rooms to match
            //     retail `View_RenderFrame` foreground `MarineNode` depth-test order).
            if self.show_world_emitters
                && let Some(sea_clu) = active_sea_cluster(host, false, mirror_cam_pos)
            {
                let (tris, _) = self.marine.render(
                    engine,
                    &mut self.assets,
                    &host.env.scene.graph,
                    sea_clu,
                    common_cluster,
                    &mirror_emit_ctx,
                    Some(vfs),
                )?;
                if tris > 0 {
                    world_batches += 1;
                }
            }

            // 5. Mirrored live vehicles (keeping player tractor + hitched semitrailer when `!hide_player`).
            let mirror_mvp = mirror_cam.view_mat.mul_mat(&mirror_cam.proj_mat);
            let mirror_root_view = PortalViewState::from_camera(&mirror_cam);
            let mirror_dev_vp =
                mirror_root_view.to_device_viewport(&mirror_root_view, mirror_params.win_rect);
            let (mirror_view_4x4, _) = build_d3d_camera_matrices(
                &mirror_root_view.cam_view_mat,
                &mirror_root_view.proj_mat,
                mirror_root_view.near_z,
                None,
            );
            for item in vehicle_items {
                let is_own_rig = item.is_player || item.is_player_trailer;
                if is_own_rig && hide_player {
                    continue;
                }
                if !is_own_rig && item.hidden_in_retail_cam {
                    continue;
                }
                let car_pos = Vec3::new(
                    item.visual_world_mat.m[9],
                    item.visual_world_mat.m[10],
                    item.visual_world_mat.m[11],
                );
                if !is_own_rig
                    && view_sphere_clip(
                        &mirror_mvp,
                        mirror_cam.near_z,
                        mirror_cam.far_z,
                        true,
                        BoundingSphere::new(car_pos, 18.0),
                    ) == FrustumClipFlags::OUTSIDE
                {
                    continue;
                }
                if let Some((mod_id, entry)) = self.ready_mod_vehicle(host, item) {
                    let st = self.build_vehicle_3d_draw_state(
                        host,
                        item,
                        entry,
                        mirror_view_4x4,
                        mirror_dev_vp.proj_4x4,
                        PixelViewport {
                            x: mirror_dev_vp.rect[0],
                            y: mirror_dev_vp.rect[1],
                            width: mirror_dev_vp.rect[2],
                            height: mirror_dev_vp.rect[3],
                            min_depth: 0.0,
                            max_depth: 1.0,
                        },
                        openkor_render::LogicalViewport::new(
                            0.0,
                            0.0,
                            mirror_params.logical_size.0 as f32,
                            mirror_params.logical_size.1 as f32,
                        ),
                        None,
                        true,
                        true,
                        extra_lights,
                        ctx.live_weather.env_amb_rgb,
                    );
                    world_batches += self.vehicle_3d.render_opaque(engine, mod_id, &st)?;
                    world_batches += self.vehicle_3d.render_translucent(engine, mod_id, &st)?;
                    continue;
                }
                let parts = self.car_parts_cache.get(&item.car_type);
                let wheel_nodes = parts.map_or(&[][..], |p| p.wheel_nodes.as_slice());
                let cab_node = parts.and_then(|p| p.cab_node);
                let desc = WorldVehicleRenderDesc {
                    body_node: item.body_node,
                    model_idx: item.model_idx,
                    sub_model: item.sub_model,
                    visual_world_mat: item.visual_world_mat,
                    wheel_nodes,
                    wheel_mats: &item.wheel_mats,
                    wheel_count: item.wheel_count,
                    cab_node,
                    rock_x: item.rock_x,
                    rock_y: item.rock_y,
                    headlights_on: item.headlights_on,
                    brakes_on: item.brakes_on,
                    is_copter: item.is_copter,
                    draw_shadow: false,
                    shadow_z_local: None,
                    shadow_ground_plane: None,
                    switch_overrides: &item.switch_overrides,
                    hidden_overrides: &item.hidden_overrides,
                    matrix_overrides: &item.matrix_overrides,
                    shadow_mesh_verts: None,
                };
                let vstats = self.vehicles.render_world_vehicle_with_overrides(
                    &mut self.submitter,
                    engine,
                    &mut self.assets,
                    &host.env.scene.graph,
                    ctx.base_overrides,
                    &desc,
                    &mirror_cam,
                    extra_lights,
                    &[],
                    &mirror_compile_opts,
                    &mirror_params,
                    Some(vfs),
                )?;
                world_batches += vstats.batches_submitted;
                if item.siren_on
                    && let Some(parts) = self.car_parts_cache.get(&item.car_type)
                {
                    world_batches += self.vehicles.render_police_siren_glows(
                        &mut self.submitter,
                        engine,
                        &mut self.assets,
                        &host.env.scene.graph,
                        parts,
                        &item.visual_world_mat,
                        mirror_cam_pos,
                        item.siren_phase,
                        &mirror_cam,
                        &mirror_compile_opts,
                        &mirror_params,
                        Some(vfs),
                    )?;
                }
            }

            // 6. Mirrored rain/snow streaks, road splashes, sparks, tracers, exhaust, rain spray,
            //    braking tire smoke, and dirt-road dust clouds.
            if let Some(common_clu) = common_cluster {
                if self.show_world_emitters
                    && let Some(pin) = precip_in
                {
                    let tris = self.precipitation.render_only(
                        engine,
                        &mut self.assets,
                        &host.env.scene.graph,
                        common_clu,
                        &mirror_emit_ctx,
                        pin,
                        Some(vfs),
                    )?;
                    if tris > 0 {
                        world_batches += 1;
                    }
                }
                if self.show_world_emitters {
                    let mirror_bright =
                        (((fog_scope.ambient[0] + fog_scope.ambient[1] + fog_scope.ambient[2])
                            / 3.0) as f32)
                            .clamp(0.15, 1.0);
                    let wtris = self.wind_particles.render_only(
                        engine,
                        &mut self.assets,
                        &host.env.scene.graph,
                        common_clu,
                        &mirror_emit_ctx,
                        mirror_bright,
                        Some(vfs),
                    )?;
                    if wtris > 0 {
                        world_batches += 1;
                    }
                }
                world_batches += self.render_fx_overlay(
                    engine,
                    host,
                    common_clu,
                    &mirror_emit_ctx,
                    vfs,
                    false,
                    eff_alpha,
                )?;
            }
            Ok(world_batches)
        })();
        if mirror_hemi_active {
            engine.end_forward_hemi_view();
        }
        if mirror_clustered_active {
            engine.end_clustered_view();
        }
        batches += mirror_world_res?;
        Ok(batches)
    }

    /// Combined interior cab look yaw (`cab_look_yaw` + mouse look + look-to-apex, Deviations DEV-043/DEV-050).
    #[inline]
    #[must_use]
    pub fn effective_cab_look_yaw(&self) -> f32 {
        self.cam_feel.effective_cab_yaw(self.cab_look_yaw)
    }

    /// Single source of truth for top rear-view mirror visibility across 2D HUD bezel,
    /// SSR trailing pass, and TBDR pass so bezel and 3D mirror never desync during mouse look.
    #[inline]
    #[must_use]
    pub fn should_show_top_mirror(&self, in_cab_view: bool) -> bool {
        in_cab_view
            && self.show_mirror
            && wrap_angle_pi(self.effective_cab_look_yaw()).abs() < 0.25
            && self.cam_feel.cab_mouse_pitch.abs() < 0.16
    }

    /// Resolves the live presentation camera-to-world matrix (including interior mouse-look/inertia
    /// or exterior chase mouse orbit/zoom) without mutating simulation state.
    #[must_use]
    pub fn resolve_live_camera_world(&self, host: &NativeWorldHost, eff_alpha: f32) -> Mat3x4 {
        let in_cab_view = host.world.core.player_view.camera_mode_1400 == 0;
        let base_cam = self.interp.interpolate_camera(host, eff_alpha);
        if in_cab_view {
            let retail_target_yaw =
                discrete_cab_look_yaw(host.world.core.player_view.look_dir_1396);
            if let Some(local_head) = self
                .cam_feel
                .cab_local_head_matrix_for(self.cab_look_yaw, retail_target_yaw)
            {
                return local_head.mul_mat(&base_cam);
            }
            return base_cam;
        }
        if self.cam_feel.has_chase_offset()
            && let Some(pp) = host
                .world
                .core
                .player_view
                .validated_player_car(&host.world.core.vehicles)
                .and_then(|pcar| {
                    let v = host.world.core.vehicles.get(pcar)?;
                    let b = host.world.core.fleet.get(v.body)?;
                    let curr = b.item.mat692.mul_mat(&b.item.mat500);
                    Some(self.interp.interpolate_vehicle_pos(pcar, curr, eff_alpha))
                })
        {
            return self.cam_feel.apply_chase_orbit(&base_cam, pp);
        }
        base_cam
    }

    /// Hot-reloads stacked `materials.ini` rules via `vfs`, reclassifies mounted clusters, and
    /// evicts cached PBR sidecar GPU textures so modified PNG maps reload on the next frame
    /// (Deviation DEV-045). Returns `(override_rule_count, evicted_pbr_sets)`.
    pub fn reload_materials_and_pbr(
        &mut self,
        engine: &mut RenderEngine,
        vfs: &dyn openkor_vfs::Vfs,
        host: &NativeWorldHost,
    ) -> (usize, usize) {
        let res = self
            .assets
            .reload_materials_and_pbr(engine, vfs, "materials.ini");
        self.retail_cylinder_cache.clear();
        self.material_overrides_loaded = true;
        if self.classic_mode {
            self.cabin_3d.unload_all(engine);
            self.cabin_3d.invalidate_missing_cache();
            self.cubemap_cabin.unload_all(engine);
            self.cubemap_cabin.invalidate_missing_cache();
            self.active_cabin_cam_idx = 0;
            self.prev_cabin_cam_idx = 0;
            self.active_cabin_cam_prefix = None;
        } else {
            let _ = self.cabin_3d.reload_active(engine, vfs);
            let cab_prefix = Self::resolve_player_cab_prefix(host);
            if !self.cabin_3d.has_active_cabin()
                && let Some(ref prefix) = cab_prefix
            {
                let player_mod_cabin = host
                    .world
                    .core
                    .player_view
                    .validated_player_car(&host.world.core.vehicles)
                    .and_then(|pcar| host.world.core.vehicles.get(pcar))
                    .and_then(|v| host.mod_vehicles.get_by_car_type(v.car_type))
                    .map(|e| {
                        (
                            e.id.clone(),
                            e.manifest.cabin_model.clone(),
                            e.manifest.cabin_ini.clone(),
                        )
                    });
                let player_mod_id = player_mod_cabin.as_ref().map(|(id, _, _)| id.as_str());
                let player_cabin_model =
                    player_mod_cabin.as_ref().and_then(|(_, m, _)| m.as_deref());
                let player_cabin_ini = player_mod_cabin.as_ref().and_then(|(_, _, i)| i.as_deref());
                let _ = self.cabin_3d.ensure_loaded_for_vehicle_with_overrides(
                    engine,
                    vfs,
                    player_mod_id,
                    player_cabin_model,
                    player_cabin_ini,
                    prefix,
                );
            }
            if self.cabin_3d.has_active_cabin() {
                self.cubemap_cabin.unload_all(engine);
                self.cubemap_cabin.invalidate_missing_cache();
            } else {
                let _ = self.cubemap_cabin.reload_active(engine, vfs);
                if !self.cubemap_cabin.has_active_cabin()
                    && let Some(ref prefix) = cab_prefix
                {
                    let _ = self
                        .cubemap_cabin
                        .ensure_loaded_for_prefix(engine, vfs, prefix);
                }
            }
            let cam_count = self.cabin_3d.active_cameras().len();
            if cam_count == 0 {
                self.active_cabin_cam_idx = 0;
                self.prev_cabin_cam_idx = 0;
            } else {
                self.active_cabin_cam_idx = self.active_cabin_cam_idx.min(cam_count - 1);
                self.prev_cabin_cam_idx = self.prev_cabin_cam_idx.min(cam_count - 1);
            }
        }
        self.vehicle_3d.reload_all(engine);
        self.invalidate_env_probe_cache();
        self.invalidate_shadow_caches();
        res
    }

    /// Cycles to the next named `Cam_*` interior camera preset in the active 3D cabin (`Ctrl+F6`).
    pub(in crate::live_game) fn cycle_cabin_camera(&mut self) -> Option<String> {
        let cams = self.cabin_3d.active_cameras();
        if cams.is_empty() {
            return None;
        }
        self.active_cabin_cam_idx = (self.active_cabin_cam_idx + 1) % cams.len();
        self.cam_feel.reset_look();
        Some(cams[self.active_cabin_cam_idx].name.clone())
    }

    /// Toggles between the lean-out camera preset (`Cam_LeanOutL` / `Cam_LeanOutR`) and the
    /// previous interior preset (`Ctrl+Shift+F6`).
    pub(in crate::live_game) fn toggle_cabin_lean_out(&mut self) -> Option<String> {
        let cams = self.cabin_3d.active_cameras();
        let lean_idx = cams.iter().position(|c| {
            let l = c.name.to_ascii_lowercase();
            l.starts_with("leanout") || l.starts_with("lean_out") || l.starts_with("leanleft")
        })?;
        if self.active_cabin_cam_idx == lean_idx {
            self.active_cabin_cam_idx = self.prev_cabin_cam_idx.min(cams.len() - 1);
        } else {
            self.prev_cabin_cam_idx = self.active_cabin_cam_idx;
            self.active_cabin_cam_idx = lean_idx;
        }
        self.cam_feel.reset_look();
        Some(cams[self.active_cabin_cam_idx].name.clone())
    }

    /// Resets active 3D cabin camera preset to `Cam_Driver` (index 0) and recenters look (`Ctrl+Home`).
    pub(in crate::live_game) fn reset_cabin_camera(&mut self) -> Option<String> {
        self.active_cabin_cam_idx = 0;
        self.prev_cabin_cam_idx = 0;
        self.cam_feel.reset_camera_view();
        self.cabin_3d
            .active_cameras()
            .first()
            .map(|c| c.name.clone())
            .or_else(|| {
                self.cabin_3d
                    .has_active_cabin()
                    .then(|| "Driver".to_owned())
            })
    }

    /// Renders one complete frame of the live world into `engine` while unconditionally restoring
    /// every temporary `SceneGraph` mutation before returning (strict Oracle invariance).
    pub fn render(
        &mut self,
        engine: &mut RenderEngine,
        host: &mut NativeWorldHost,
        free_cam: Option<&FreeCamState>,
        alpha: f32,
        windscreen: Option<&mut WindscreenRainState>,
        ui_renderer: Option<&mut UiRenderer>,
    ) -> Result<usize, RenderError> {
        self.render_with_env(engine, host, free_cam, None, alpha, windscreen, ui_renderer)
    }

    /// Renders one live world frame with an optional presentation-only environment override
    /// (`Photo Mode` / `Cutscenes`, Deviations DEV-044 / DEV-045) without mutating simulation state.
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_env(
        &mut self,
        engine: &mut RenderEngine,
        host: &mut NativeWorldHost,
        free_cam: Option<&FreeCamState>,
        env_override: Option<PresentationEnvOverride>,
        alpha: f32,
        windscreen: Option<&mut WindscreenRainState>,
        ui_renderer: Option<&mut UiRenderer>,
    ) -> Result<usize, RenderError> {
        self.render_inner(
            engine,
            host,
            RenderPassMode::Live {
                free_cam,
                env_override,
                alpha,
            },
            windscreen,
            ui_renderer,
        )
    }

    /// Executes a hidden pre-`InGame` GPU warmup pass while `UiScreen::Loading` still covers the
    /// viewport, uploading visible textures/buffers/cab-glass assets while skipping terrain tree
    /// collider injection (`sync_terrain_solid_trees`) so tick-0 Oracle state stays strictly invariant.
    pub fn render_warmup(
        &mut self,
        engine: &mut RenderEngine,
        host: &mut NativeWorldHost,
        windscreen: Option<&mut WindscreenRainState>,
        ui_renderer: Option<&mut UiRenderer>,
    ) -> Result<usize, RenderError> {
        self.render_inner(
            engine,
            host,
            RenderPassMode::Warmup,
            windscreen,
            ui_renderer,
        )
    }

    fn render_inner(
        &mut self,
        engine: &mut RenderEngine,
        host: &mut NativeWorldHost,
        mode: RenderPassMode<'_>,
        mut windscreen: Option<&mut WindscreenRainState>,
        mut ui_renderer: Option<&mut UiRenderer>,
    ) -> Result<usize, RenderError> {
        let (free_cam, env_override, alpha, skip_terrain_solid_trees) = match mode {
            RenderPassMode::Live {
                free_cam,
                env_override,
                alpha,
            } => (free_cam, env_override, alpha, false),
            RenderPassMode::Warmup => (None, None, 1.0, true),
        };
        self.last_cpu_phase_spans.clear();
        let render_cull_start = Instant::now();
        self.assets
            .set_allow_loose_albedo(engine, !self.classic_mode, Some(host.env.vfs.as_ref()));
        if self.classic_mode {
            self.cabin_3d.unload_all(engine);
            self.cubemap_cabin.unload_all(engine);
            engine.clear_side_mirror_targets();
            self.active_cabin_cam_idx = 0;
            self.prev_cabin_cam_idx = 0;
            self.active_cabin_cam_prefix = None;
            self.cam_feel.set_custom_cab_limits(None);
        }
        self.sync_with_host(engine, host);
        let (prewarm_max, prewarm_budget) = if skip_terrain_solid_trees {
            (16usize, std::time::Duration::from_millis(4))
        } else {
            (2usize, std::time::Duration::from_micros(800))
        };
        let _ = self.assets.prewarm_textures_budgeted(
            engine,
            Some(host.env.vfs.as_ref()),
            prewarm_max,
            prewarm_budget,
        );

        let (native_w, native_h) = engine.scene_size();
        let (w, h) = engine.hdr_size();
        if native_w == 0 || native_h == 0 || w == 0 || h == 0 {
            return Ok(0);
        }
        let eff_alpha = alpha.clamp(0.0, 1.0);
        let aspect = (native_w as f32) / (native_h as f32);
        let in_free_cam = free_cam.is_some_and(|fc| fc.active);
        let dt_f32 = (host.env.clock.main_view_dt as f32).max(1.0 / 60.0);

        // Read-only interior cab head transform (`cab_look_yaw` + mouse look + apex + inertia,
        // all stepped strictly in `step_sim` at real render `dt`; Deviation DEV-043).
        let in_cab_view = !in_free_cam && host.world.core.player_view.camera_mode_1400 == 0;
        let cab_xpyr = if self.unified_zoom {
            self.zoom_xpyramid
        } else {
            self.cab_xpyramid
        };
        // Discover/load optional modular 3D `.glb` cabin BEFORE `cab_local_head` so `[CAMERA]`
        // 360° look limits, `eye_offset`, `Cam_*` presets, and 3rd-person `ExteriorInterior` LOD1
        // are ready immediately on frame 0 (Deviation DEV-047). Precedence: `.glb` -> CubeMap
        // (`DEV-051`) -> retail cylinder (`DEV-050`).
        if !self.classic_mode
            && let Some(cab_prefix) = Self::resolve_player_cab_prefix(host)
        {
            let player_mod_cabin = host
                .world
                .core
                .player_view
                .validated_player_car(&host.world.core.vehicles)
                .and_then(|pcar| host.world.core.vehicles.get(pcar))
                .and_then(|v| host.mod_vehicles.get_by_car_type(v.car_type))
                .map(|e| {
                    (
                        e.id.clone(),
                        e.manifest.cabin_model.clone(),
                        e.manifest.cabin_ini.clone(),
                    )
                });
            let player_mod_id = player_mod_cabin.as_ref().map(|(id, _, _)| id.as_str());
            let player_cabin_model = player_mod_cabin.as_ref().and_then(|(_, m, _)| m.as_deref());
            let player_cabin_ini = player_mod_cabin.as_ref().and_then(|(_, _, i)| i.as_deref());
            let cam_key = format!("{}:{cab_prefix}", player_mod_id.unwrap_or(""));
            if self.cabin_3d.ensure_loaded_for_vehicle_with_overrides(
                engine,
                host.env.vfs.as_ref(),
                player_mod_id,
                player_cabin_model,
                player_cabin_ini,
                &cab_prefix,
            ) && let Some(manifest) = self.cabin_3d.active_manifest()
            {
                self.cubemap_cabin.unload_all(engine);
                let swapped = self.active_cabin_cam_prefix.as_deref() != Some(cam_key.as_str());
                if swapped {
                    self.active_cabin_cam_prefix = Some(cam_key);
                    self.active_cabin_cam_idx = 0;
                    self.prev_cabin_cam_idx = 0;
                }
                let cam_count = self.cabin_3d.active_cameras().len();
                if cam_count > 0 {
                    self.active_cabin_cam_idx = self.active_cabin_cam_idx.min(cam_count - 1);
                    self.prev_cabin_cam_idx = self.prev_cabin_cam_idx.min(cam_count - 1);
                } else {
                    self.active_cabin_cam_idx = 0;
                    self.prev_cabin_cam_idx = 0;
                }
                if in_cab_view {
                    self.cam_feel.set_custom_cab_limits(Some(CabLookLimits {
                        max_yaw_rad: manifest.max_yaw_deg.to_radians(),
                        max_pitch_up_rad: manifest.max_pitch_up_deg.to_radians(),
                        max_pitch_down_rad: manifest.max_pitch_down_deg.to_radians(),
                        wrap_yaw: manifest.max_yaw_deg >= 179.5,
                        eye_offset: Vec3::new(
                            manifest.eye_offset[0],
                            manifest.eye_offset[1],
                            manifest.eye_offset[2],
                        ),
                    }));
                    let cam_origin = host.world.core.player_view.camera_origin_604();
                    if let Some((off, yaw, pitch)) = self
                        .cabin_3d
                        .camera_preset_pose(self.active_cabin_cam_idx, cam_origin)
                    {
                        self.cam_feel.set_cab_camera_preset(
                            Vec3::new(off[0], off[1], off[2]),
                            yaw,
                            pitch,
                            swapped,
                        );
                    } else {
                        self.cam_feel.clear_cab_camera_preset();
                    }
                } else {
                    self.cam_feel.set_custom_cab_limits(None);
                }
            } else {
                self.active_cabin_cam_prefix = None;
                self.cubemap_cabin.ensure_loaded_for_prefix(
                    engine,
                    host.env.vfs.as_ref(),
                    &cab_prefix,
                );
                if in_cab_view && self.cubemap_cabin.allows_360() {
                    let (_, _, retail_min_pitch, retail_max_pitch) =
                        cab_safe_look_bounds(cab_xpyr, aspect);
                    let max_pitch_up_rad = if self.cubemap_cabin.has_face(CubeMapFace::Top) {
                        60.0_f32.to_radians()
                    } else {
                        retail_max_pitch.max(0.0)
                    };
                    let max_pitch_down_rad = if self.cubemap_cabin.has_face(CubeMapFace::Bottom) {
                        60.0_f32.to_radians()
                    } else {
                        (-retail_min_pitch).max(0.0)
                    };
                    self.cam_feel.set_custom_cab_limits(Some(CabLookLimits {
                        max_yaw_rad: core::f32::consts::PI,
                        max_pitch_up_rad,
                        max_pitch_down_rad,
                        wrap_yaw: true,
                        eye_offset: Vec3::ZERO,
                    }));
                } else {
                    self.cam_feel.set_custom_cab_limits(None);
                }
            }
        } else {
            self.cubemap_cabin.unload_all(engine);
            self.active_cabin_cam_prefix = None;
            self.cam_feel.set_custom_cab_limits(None);
        }
        // Deviation DEV-050: sync live cab projection geometry + per-cabin retail cylinder
        // widescreen look clamp before camera build (covers frame 0, offscreen, and paused views).
        self.cam_feel.sync_cab_view_geometry(cab_xpyr, aspect);
        let clamp_retail_ws = in_cab_view
            && !self.classic_mode
            && !self.cabin_3d.has_active_cabin()
            && !self.cubemap_cabin.allows_360();
        let retail_walls = if clamp_retail_ws {
            self.resolve_active_retail_cab_walls(host)
        } else {
            None
        };
        self.cam_feel
            .set_retail_cab_widescreen_clamp(clamp_retail_ws, retail_walls);

        let cab_local_head = if in_cab_view {
            let retail_target_yaw =
                discrete_cab_look_yaw(host.world.core.player_view.look_dir_1396);
            self.cam_feel
                .cab_local_head_matrix_for(self.cab_look_yaw, retail_target_yaw)
        } else {
            None
        };

        // 1. Resolve active camera pose (`cam_inv_1472 = cam_world.inverse()` or Free Cam),
        //    interpolated smoothly across fixed simulation ticks via `InterpPoseCache`.
        let (cam_pos, cam_yaw, cam_world, view_mat) =
            if let Some(fc) = free_cam.filter(|fc| fc.active) {
                let vm = fc.view_matrix();
                (fc.pos, fc.yaw, vm.inverse(), vm)
            } else {
                let cw = self.resolve_live_camera_world(host, eff_alpha);
                let pos = Vec3::new(cw.m[9], cw.m[10], cw.m[11]);
                let fwd = Vec3::new(cw.m[3], cw.m[4], cw.m[5]);
                let yaw = extract_camera_yaw(fwd);
                (pos, yaw, cw, cw.inverse())
            };

        let sim_game_time = host.env.clock.game_time;
        let render_frame_time = self.interp.interpolate_game_time(sim_game_time, eff_alpha);

        // 2. Build live weather parameters from `NativeHostEnv::last_weather` or a strictly
        //    presentation-only cloned `WeatherRuntime` preview (Photo Mode / Cutscenes, DEV-044/045).
        let preview_weather = env_override
            .filter(|ov| ov.hour.is_some() || ov.weather_level.is_some())
            .map(|ov| {
                host.world.core.weather.preview_presentation_weather(
                    ov.hour,
                    ov.weather_level,
                    host.env.clock.main_view_time,
                )
            });
        let (active_w_out, weather_hour, weather_wave): (Option<&SimWeatherFrameOutput>, f64, f32) =
            if let Some((ref w_out, eff_hour, wave)) = preview_weather {
                (Some(w_out), eff_hour, wave)
            } else {
                (
                    host.env.last_weather.as_ref(),
                    host.world.core.weather.active_hour(),
                    host.world.core.weather.state.wave_value(0.0) as f32,
                )
            };
        let under_roof = !in_free_cam
            && (host.env.roof_cover_active
                || active_w_out.is_some_and(|w| w.sky.clear_windscreen_rain));
        let rain_wind_y = active_w_out.map_or(0.0, |w| w.advance.lamp_level);
        let mut live_weather = if let Some(w_out) = active_w_out {
            build_live_weather_params(
                w_out,
                weather_hour,
                weather_wave,
                if preview_weather.is_some() {
                    0
                } else {
                    host.env.lightning_flags
                },
                render_frame_time,
            )
        } else {
            WeatherLiveParams::default()
        };
        if eff_alpha < 1.0
            && let Some(prev_sun) = self.prev_sun_dir
        {
            let curr_sun = live_weather.sun_dir;
            let dot = prev_sun.x * curr_sun.x + prev_sun.y * curr_sun.y + prev_sun.z * curr_sun.z;
            if dot > 0.995 {
                let blended = prev_sun * (1.0 - eff_alpha) + curr_sun * eff_alpha;
                if blended.length() > 1e-4 {
                    live_weather.sun_dir = blended.normalized();
                }
            }
        }
        let fx_q = EffectsQualityTable::from_settings(self.quality_level, self.detail_level);
        live_weather.wave_value = weather_wave;
        live_weather.reflections_enabled = fx_q.reflections;
        // Deviation DEV-037: suppress retail's flat static `mat_refl_road` planar sky-stretch when
        // Phase 5 dynamic cubemap/wet-road reflections are active so wet roads do not double-reflect.
        live_weather.dynamic_reflections_active = self.reflection_quality.is_enabled();
        // Deviation DEV-035: compute effective Sun/Moon CSM strength right after live weather params
        // so live/parked `effect_Shadow` decals and Pass 5.1c tree blobs attenuate smoothly (`blobShadows=auto`).
        let csm_strength = if self.shadow_quality != ShadowQuality::Off
            && !self.dev_render_overrides.disable_shadow_csm
        {
            compute_csm_strength_for_light(
                live_weather.sun_dir,
                live_weather.is_night,
                live_weather.stillness,
                live_weather.sun_light_rgb,
            )
        } else {
            0.0
        };
        // Mountain sky dome switch (`SkyDomeKey = 1` `gr_mount`): combine `weather.state.fog_flag`
        // (`skyIdx76`), active room `.ovl` backdrop override, and mountain altitude (`z >= 350 m`).
        let fog_flag = host.world.core.weather.state.fog_flag;
        let room_mount_sky = NativeSceneAdapter::decode_node(host.env.scene.camera_room)
            .and_then(|rid| host.env.scene.graph.room_backdrop_image(rid))
            .is_some_and(|img| img.to_ascii_lowercase().contains("mount"));
        if fog_flag < 0 {
            live_weather.sky_idx = fog_flag;
        } else if fog_flag > 0 || room_mount_sky || cam_pos.z >= 350.0 {
            live_weather.sky_idx = 1;
        }
        // Retail `Pyramid_SetSize` (`world_objects.cpp:401-414` + `TRUCK.INI` `xpyramid`):
        // Deviation DEV-040: when `unified_zoom` is enabled, apply `zoom_xpyramid` (`1.00..=2.40`)
        // to both cab (`0`) and exterior chase/bumper (`1`) views; otherwise preserve exact retail
        // cab-only `cab_xpyramid` (`1.2..=2.0`) and chase `2.0`.
        let cam_mode = host.world.core.player_view.camera_mode_1400;
        let xpyr = if let Some(fc_fov) = free_cam
            .filter(|fc| fc.active)
            .and_then(|fc| fc.fov_xpyramid)
        {
            fc_fov.clamp(0.85, 2.4)
        } else if !in_free_cam && self.unified_zoom && (cam_mode == 0 || cam_mode == 1) {
            self.zoom_xpyramid.clamp(1.0, 2.4)
        } else if !in_free_cam && cam_mode == 0 {
            self.cab_xpyramid.clamp(1.2, 2.0)
        } else {
            2.0
        };
        let proj_mat = build_perspective_proj(xpyr, xpyr * 0.75, false, Some(aspect));

        // Always anchor `Observer` to `cam_world` (even on frame 0 before `last_weather` exists)
        // so `sky_lamp*` never stay stuck at `COMMON.B3D`'s baked world coordinates.
        live_weather.observer_world_mat = Some(cam_world);

        // Retail `Sun_FlareStep` (`TaskLightOnGlass::Process`): always update `sun_s0` day & night
        // so `sun_g0`, `moon_g0`, and `sky_lamp*` track the sun/moon ephemeris around the camera;
        // `sun_obj_hide_128` (`kFlagInvertGate`) gates ONLY `sun_g1`.
        if let Some(w_out) = active_w_out {
            let fwd = Vec3::new(cam_world.m[3], cam_world.m[4], cam_world.m[5]);
            let cam_pitch = f64::from(fwd.z.clamp(-1.0, 1.0)).asin();
            let flare_flags = if w_out.sky.sun_obj_hide_128 {
                8 | 128
            } else {
                8
            };
            let flare_out = sun_flare_pre_apply(&SunFlareInput {
                azimuth: w_out.sky.sun_obj_azimuth,
                elevation: w_out.sky.sun_obj_elevation,
                cam_yaw: f64::from(cam_yaw),
                cam_pitch,
                viewer_world: cam_world,
                fov_h: 2.0 / proj_mat.m[0].abs().max(1e-4),
                fov_w: 2.0 / proj_mat.m[8].abs().max(1e-4),
                flags: flare_flags,
                ring_count: 8,
                game_time: render_frame_time,
            });
            live_weather.sun_flare_hide_all = false;
            live_weather.sun_flare_mat = Some(flare_out.flare0_mat);
            live_weather.sun_flare_glow1_hidden = flare_out.glow1_hidden;
            live_weather.sun_flare_ring_offsets = flare_out.ring_offsets;
            live_weather.sun_flare_ring_count = flare_out.ring_offset_count;
        }

        // 3. Snapshot all active `TruckCarId` vehicles and player cab/gauge state.
        let veh_snap = self.snapshot_live_vehicles(
            host,
            dt_f32,
            eff_alpha,
            cam_pos,
            &live_weather,
            fx_q,
            csm_strength,
        );
        let curr_wiper_rot_y = windscreen.as_deref().map_or(0.0, |ws| ws.wiper_rot_y());
        let cab_snap = self.snapshot_player_cab(
            host,
            &veh_snap,
            curr_wiper_rot_y,
            eff_alpha,
            in_cab_view,
            cab_local_head,
        );
        let player_car = veh_snap.player_car;
        let player_interp_world = veh_snap.player_interp_world;
        let vehicle_items = veh_snap.items;
        self.ensure_mod_vehicles_loaded(engine, host, &vehicle_items);
        let player_mod_has_ext_int = player_car
            .and_then(|pc| host.world.core.vehicles.get(pc))
            .and_then(|v| self.active_mod_vehicle_entry(host, v.car_type))
            .is_some_and(|e| self.vehicle_3d.has_exterior_interior(&e.id));
        let interp_player_gauges = cab_snap.interp_gauges;
        let cab_render_info = cab_snap.cab_info;

        // 4. Build immutable `PreparedRenderFrame` (`SceneOverrides` for weather, road materials,
        //    hidden exterior vehicle instances, and `Faza8Key` switches) so every 3D pass below
        //    reads `&host.env.scene.graph` with zero save/restore graph mutations.
        let mut base_overrides = SceneOverrides::default();
        let (weather_out, prev_palette4) = WeatherVisuals::populate_overrides(
            &host.env.scene.graph,
            &mut self.assets,
            &live_weather,
            &mut base_overrides,
        );
        for item in &vehicle_items {
            if let Some(inst_id) = item.inst_node {
                base_overrides.set_hidden(inst_id, true);
            }
        }
        // Presentation-only `SwitchAnimator("Faza8Key", 8, 1.0)` (`Wob5a3e00`, `effects.rs:1149`):
        // 8 frames per 1.0 s cycle (8 Hz) over cached `"Faza8Key"` switch nodes without mutating sim RNG.
        let faza_phase = faza8_phase_for_time(render_frame_time);
        let alive_cluster_sig = Self::alive_cluster_sig(&host.env.scene.graph);
        let faza_sig = (
            host.env.scene.graph.nodes().len(),
            host.env.scene.graph.clusters().len(),
            alive_cluster_sig,
        );
        if self.faza8_cache_sig != faza_sig {
            let (prev_nodes_len, prev_clusters_len, _) = self.faza8_cache_sig;
            let incremental_stream = prev_clusters_len > 0
                && faza_sig.0 >= prev_nodes_len
                && faza_sig.1 >= prev_clusters_len;
            self.faza8_cache_sig = faza_sig;
            let graph = &host.env.scene.graph;
            if incremental_stream {
                // Routine cluster stream-in / stream-out: keep surviving node caches intact and
                // compute caster spheres only for newly mounted rooms to avoid multi-ms hitches.
                let had_rooms = !self.room_caster_spheres.is_empty();
                self.tree_shadow_ground_cache
                    .retain(|&nid, _| graph.node(nid).is_some_and(|n| n.alive));
                self.tree_springs
                    .retain(|&nid, _| graph.node(nid).is_some_and(|n| n.alive));
                self.tree_sway_offsets
                    .retain(|&nid, _| graph.node(nid).is_some_and(|n| n.alive));
                self.faza8_cached_nodes
                    .retain(|&nid| graph.node(nid).is_some_and(|n| n.alive));
                self.faza8_cached_nodes
                    .extend(graph.nodes()[prev_nodes_len..].iter().filter_map(|n| {
                        (n.alive
                            && matches!(n.kind, openkor_scene::SceneNodeKind::Switch { .. })
                            && n.name.eq_ignore_ascii_case("Faza8Key"))
                        .then_some(n.id)
                    }));
                self.room_caster_spheres
                    .retain(|&rid, _| graph.node(rid).is_some_and(|n| n.alive));
                let any_room_survived = !self.room_caster_spheres.is_empty();
                for &rid in graph.rooms() {
                    if graph.node(rid).is_some_and(|n| n.alive) {
                        self.room_caster_spheres
                            .entry(rid)
                            .or_insert_with(|| compute_conservative_room_caster_sphere(graph, rid));
                    }
                }
                self.spot_cache.invalidate_tiles();
                if had_rooms && !any_room_survived {
                    // 100% of previously cached rooms were replaced (e.g. `slmap` teleport).
                    self.spot_atlas_needs_invalidate = true;
                    self.env_probe_cache.invalidate();
                } else {
                    self.env_probe_cache.mark_stale_amortized();
                }
            } else {
                self.tree_shadow_ground_cache.clear();
                self.tree_springs.clear();
                self.tree_sway_offsets.clear();
                self.faza8_cached_nodes.clear();
                self.faza8_cached_nodes
                    .extend(graph.nodes().iter().filter_map(|n| {
                        (n.alive
                            && matches!(n.kind, openkor_scene::SceneNodeKind::Switch { .. })
                            && n.name.eq_ignore_ascii_case("Faza8Key"))
                        .then_some(n.id)
                    }));
                self.room_caster_spheres.clear();
                for &rid in graph.rooms() {
                    if graph.node(rid).is_some_and(|n| n.alive) {
                        let sph = compute_conservative_room_caster_sphere(graph, rid);
                        self.room_caster_spheres.insert(rid, sph);
                    }
                }
                self.spot_cache.invalidate_tiles();
                self.spot_atlas_needs_invalidate = true;
                self.env_probe_cache.invalidate();
            }
        }
        for &nid in &self.faza8_cached_nodes {
            base_overrides.set_switch(&host.env.scene.graph, nid, faza_phase);
        }
        let observer_node_and_mat = host
            .env
            .scene
            .graph
            .find_by_name("Observer")
            .and_then(|id| {
                base_overrides
                    .effective_local_matrix(&host.env.scene.graph, id)
                    .map(|m| (id, m))
            });
        let prepared = PreparedRenderFrame {
            base_overrides,
            weather_out,
            prev_palette4,
            observer_node_and_mat,
        };
        let weather_out = &prepared.weather_out;

        let vfs_arc = Arc::clone(&host.env.vfs);
        let render_result = (|| -> Result<usize, RenderError> {
            let vfs = vfs_arc.as_ref();
            let frame_time = render_frame_time;
            let common_cluster = host.env.scene.common_cluster_id("common");

            let dtl_frac = f64::from(self.detail_level.clamp(0, 100)) / 100.0;
            let dd_scale = if self.draw_distance_scale.is_finite() {
                f64::from(self.draw_distance_scale.clamp(1.0, 2.0))
            } else {
                1.0
            };
            let main_far_z = (600.0 + dtl_frac * 1600.0) * dd_scale;
            let scaled_fog_scope = if dd_scale > 1.0 {
                let mut fs = weather_out.fog_scope;
                fs.fog_start *= dd_scale;
                fs.fog_end *= dd_scale;
                fs
            } else {
                weather_out.fog_scope
            };
            let main_cam = VisibilityCamera {
                view_mat,
                proj_mat,
                viewport_width: w as i32,
                viewport_height: h as i32,
                near_z: 1.0,
                far_z: main_far_z,
                has_d3d_device: true,
                lod_config: LodConfig {
                    hidpi_drawable_height: Some(native_h),
                    no_lod: self.no_lod,
                    ..LodConfig::default()
                },
                fog_start: scaled_fog_scope.fog_start,
                fog_end: scaled_fog_scope.fog_end,
                fog_palette_idx: scaled_fog_scope.fog_palette_idx,
                ambient: scaled_fog_scope.ambient,
                ..VisibilityCamera::default()
            };
            let params = FrameRenderParams {
                win_rect: [0, 0, w as i32, h as i32],
                logical_size: (w, h),
                wireframe: self.wireframe,
                fog_override_disabled: self.fog_disabled,
                is_sky_pass: false,
                disable_shadows: false,
                emissive_gain_override: None,
            };
            let compile_opts = DrawCompileOptions {
                frame_time,
                camera_world_pos: cam_pos,
                camera_yaw: cam_yaw,
                sky_rgb: Some(live_weather.sky_color_rgb),
                tree_wind_sway: (1.0 + rain_wind_y.abs() * 0.25).clamp(0.5, 3.5),
                lit_procedural_trees: self.clustered_lighting,
                ..DrawCompileOptions::default()
            };

            let mut total_batches = 0usize;
            let frame_ctx = RenderFrameCtx {
                w,
                h,
                native_w,
                native_h,
                xpyr,
                eff_alpha,
                in_free_cam,
                cam_pos,
                cam_yaw,
                proj_mat,
                frame_time,
                common_cluster,
                fx_q,
                weather_wave,
                under_roof,
                rain_wind_y,
                csm_strength,
                live_weather: &live_weather,
                weather_out,
                base_overrides: &prepared.base_overrides,
                observer_node_and_mat: prepared.observer_node_and_mat,
                main_cam: &main_cam,
                params,
                compile_opts: &compile_opts,
                vfs,
            };

            let base_layered = LayeredOverrides::single(&prepared.base_overrides);
            let main_mvp = main_cam.view_mat.mul_mat(&main_cam.proj_mat);
            let main_root_view = PortalViewState::from_camera(&main_cam);
            let main_dev_vp = main_root_view.to_device_viewport(&main_root_view, params.win_rect);
            let (main_view_4x4, _) = build_d3d_camera_matrices(
                &main_root_view.cam_view_mat,
                &main_root_view.proj_mat,
                main_root_view.near_z,
                None,
            );
            self.last_main_view_proj = Some((main_view_4x4, main_dev_vp.proj_4x4));
            engine.set_primary_camera_matrices(&main_view_4x4, &main_dev_vp.proj_4x4);

            // Pass 4a (CPU-only, strictly before `engine.clear()` and CSM passes):
            // Collect visible room graphs across active roots so `all_seen_rooms` and
            // `main_visible_trees` are available for both CSM phantom-tree suppression and
            // once-per-frame terrain foliage preparation without splitting the main `ScenePass`.
            // Use multi-room visibility whenever Free Cam / Photo Mode / Cutscene OR exterior
            // chase orbit/zoom shifts the camera away from retail's `camera_room`, preventing
            // portal back-side culling from slicing adjacent rooms along a room seam.
            let active_roots = select_live_roots(
                host,
                cam_pos,
                in_free_cam || self.cam_feel.has_chase_offset(),
                &main_mvp,
                main_cam.near_z,
                main_cam.far_z,
            );
            let mut visited_full_rooms: BTreeSet<NodeId> = BTreeSet::new();
            let mut all_seen_rooms: BTreeSet<NodeId> = BTreeSet::new();
            let mut main_visible_trees: BTreeSet<NodeId> = BTreeSet::new();
            let mut seen_sound_nodes: BTreeSet<NodeId> = BTreeSet::new();
            self.last_visible_sound_sources.clear();
            let welding_tick = sim_game_time > self.last_welding_spark_time;
            let mut collected_vis: Vec<VisibilityFrame> = Vec::with_capacity(active_roots.len());
            for &root in &active_roots {
                if !visited_full_rooms.insert(root) {
                    continue;
                }
                all_seen_rooms.insert(root);
                let vis = collect_visible_interpolated_with_overrides(
                    &host.env.scene.graph,
                    base_layered,
                    root,
                    &main_cam,
                    eff_alpha,
                );
                for &rid in &vis.visited_rooms {
                    all_seen_rooms.insert(rid);
                }
                for ss in &vis.sound_sources {
                    if seen_sound_nodes.insert(ss.node) {
                        self.last_visible_sound_sources.push(ss.clone());
                    }
                }
                // Retail `$$WeldingSparkles` (`Fx_ScrapeSpark`): 40% burst on advancing sim frames.
                if welding_tick {
                    for w in &vis.welding_emitters {
                        if Self::next_fx_unit(&mut self.bullet_fx_rng) > 0.6 {
                            let scale =
                                16.0 * (0.2 + Self::next_fx_unit(&mut self.bullet_fx_rng) * 0.4);
                            self.push_skid_sparks(
                                SkidFxVisualEvent {
                                    point: w.world_pos,
                                    vel: w.dir * scale,
                                },
                                frame_time,
                            );
                        }
                    }
                }
                for pkt in &vis.packets {
                    if pkt.kind == openkor_scene::DrawPacketKind::ProceduralTree {
                        main_visible_trees.insert(pkt.node);
                    }
                    let r = host.env.scene.graph.node_root(pkt.node);
                    all_seen_rooms.insert(r);
                    if pkt.view_idx == 0 {
                        visited_full_rooms.insert(r);
                    }
                }
                if !vis.packets.is_empty() {
                    collected_vis.push(vis);
                }
            }
            if welding_tick {
                self.last_welding_spark_time = sim_game_time;
            }

            // Prepare `TerrainRenderer` GPU slab and main-camera foliage strictly once per frame
            // before CSM passes run (honoring `skip_terrain_solid_trees` during warmup).
            let mut terrain_active_cluster: Option<ClusterId> = None;
            let mut terrain_solid_trees_sync: Option<Vec<[f32; 6]>> = None;
            if self.show_world_emitters
                && let Some((terrain_clu, terrain_room)) = Self::active_terrain_target(host)
                && let Some(terrain) = self.terrain.as_mut()
            {
                let terrain_room_visible = host
                    .env
                    .scene
                    .graph
                    .find_by_name(terrain_room)
                    .is_none_or(|rid| all_seen_rooms.contains(&rid));
                let near_plateau = in_free_cam
                    && cam_pos.x >= TERRAIN_GRID_BOUNDS.origin_x - 500.0
                    && cam_pos.x <= TERRAIN_GRID_BOUNDS.max_x + 500.0
                    && cam_pos.y >= TERRAIN_GRID_BOUNDS.origin_y - 500.0
                    && cam_pos.y <= TERRAIN_GRID_BOUNDS.max_y + 500.0;
                if terrain_room_visible || near_plateau {
                    terrain.foliage_detail =
                        (f32::from(self.detail_level) / 100.0).clamp(0.25, 1.0);
                    terrain.ensure_gpu_slab(engine)?;
                    terrain.update_main_camera_foliage(
                        cam_pos,
                        cam_yaw,
                        scaled_fog_scope.ambient,
                        !skip_terrain_solid_trees,
                    );
                    terrain_solid_trees_sync = Some(terrain.last_solid_trees.clone());
                    terrain_active_cluster = Some(terrain_clu);
                }
            }
            if !skip_terrain_solid_trees && let Some(ref trees) = terrain_solid_trees_sync {
                host.env.scene.sync_terrain_solid_trees(trees);
            }

            // Deviation DEV-035 + DEV-036: hoist pure-CPU light gathering BEFORE `engine.clear()`
            // so both Sun/Moon CSM (`ShadowCSM`) and the shared Headlight & Spotlight Shadow Atlas
            // (`ShadowSpot`) execute strictly before `engine.clear()` and Pass 0.5/1/3, keeping
            // the main HDR `ScenePass` one unbroken render pass with TBDR `StoreOp::Discard`.
            let mut hoisted_clustered: Option<(passes::ClusteredFrameLights, Vec<LightDesc>)> =
                if self.clustered_lighting {
                    let clustered =
                        self.gather_clustered_frame_lights(host, &frame_ctx, &vehicle_items);
                    let scene_lamps: Vec<LightDesc> = collect_cluster_lights_in_frustum(
                        &host.env.scene.graph,
                        base_layered,
                        &clustered.exclude_clusters,
                        &main_cam,
                        main_cam.far_z as f32,
                        eff_alpha,
                    )
                    .iter()
                    .map(map_scene_light)
                    .collect();
                    Some((clustered, scene_lamps))
                } else {
                    None
                };

            self.last_cpu_phase_spans.push((
                RenderCpuPhase::CullCompile,
                render_cull_start,
                render_cull_start.elapsed(),
            ));

            let shadows_start = Instant::now();
            if self.dev_render_overrides.disable_shadow_csm {
                self.last_csm_boxes.clear();
                engine.set_csm_shadow_uniforms(&CsmShadowUniforms::default());
            } else if !self.dev_render_overrides.freeze_csm {
                self.render_csm_shadow_passes(
                    engine,
                    host,
                    &frame_ctx,
                    &main_dev_vp.proj_4x4,
                    &main_mvp,
                    &main_visible_trees,
                    terrain_active_cluster,
                    &vehicle_items,
                )?;
            }

            if let Some((ref mut clustered, ref mut scene_lamps)) = hoisted_clustered {
                if self.dev_render_overrides.disable_shadow_spot {
                    engine.set_spot_shadow_uniforms(&SpotShadowUniforms::default());
                    clustered.spot_assignments.clear();
                } else {
                    let assignments = self.render_spot_shadow_atlas_passes(
                        engine,
                        host,
                        &frame_ctx,
                        &main_mvp,
                        &main_visible_trees,
                        terrain_active_cluster,
                        &vehicle_items,
                        clustered,
                        scene_lamps,
                    )?;
                    for (l, key_opt) in clustered
                        .dynamic_lights
                        .iter_mut()
                        .zip(clustered.dynamic_shadow_keys.iter())
                    {
                        if let Some(key) = key_opt
                            && let Some(&(slot, strength)) = assignments.get(key)
                        {
                            l.shadow_slot = slot;
                            l.shadow_strength = strength;
                        }
                    }
                    for l in scene_lamps.iter_mut() {
                        if l.kind == LightType::Spot {
                            let key = SpotShadowKey::static_spot(l.position, l.direction);
                            if let Some(&(slot, strength)) = assignments.get(&key) {
                                l.shadow_slot = slot;
                                l.shadow_strength = strength;
                            }
                        }
                    }
                    clustered.spot_assignments = assignments;
                }
            } else {
                engine.set_spot_shadow_uniforms(&SpotShadowUniforms::default());
            }
            self.last_cpu_phase_spans.push((
                RenderCpuPhase::Shadows,
                shadows_start,
                shadows_start.elapsed(),
            ));

            // Deviation DEV-037: advance presentation-only surface wetness inertia from
            // `render_frame_time` (pause-safe) and update the dynamic `EnvProbe` cubemap strictly
            // BEFORE `engine.clear()` so main HDR rendering stays one unbroken TBDR pass.
            let (wetness, rain_intensity, snapped_for_weather) = self.surface_wetness.update(
                frame_time,
                cam_pos,
                live_weather.raining,
                live_weather.stillness,
            );
            if snapped_for_weather {
                if !self.dev_render_overrides.freeze_env_probe {
                    self.env_probe_cache.invalidate();
                }
                self.ssr_history_needs_invalidate = true;
            }
            if self.ssr_history_needs_invalidate {
                self.ssr_history_needs_invalidate = false;
                engine.invalidate_ssr_history();
            }
            engine.set_surface_wetness(
                wetness,
                rain_intensity,
                frame_time.rem_euclid(3600.0) as f32,
            );
            if !self.dev_render_overrides.disable_env_probe
                && !self.dev_render_overrides.freeze_env_probe
            {
                let env_start = Instant::now();
                self.render_env_probe_passes(
                    engine,
                    host,
                    &frame_ctx,
                    active_roots.first().copied(),
                    hoisted_clustered.as_ref(),
                    terrain_active_cluster,
                    &vehicle_items,
                )?;
                self.last_cpu_phase_spans.push((
                    RenderCpuPhase::EnvProbe,
                    env_start,
                    env_start.elapsed(),
                ));
            }

            // Collect read-only vehicle physics vs visual OBBs strictly when `3D-боксы` is on.
            self.last_vehicle_boxes.clear();
            if self.want_vehicle_boxes {
                for item in &vehicle_items {
                    if item.is_copter {
                        continue;
                    }
                    let phys_pos = Vec3::new(
                        item.physics_world_mat.m[9],
                        item.physics_world_mat.m[10],
                        item.physics_world_mat.m[11],
                    );
                    let dist_m = (phys_pos - cam_pos).length() as f32;
                    if dist_m > 320.0 {
                        continue;
                    }
                    let (bbox_min, bbox_max) = host
                        .world
                        .core
                        .catalog
                        .types
                        .get(item.car_type as usize)
                        .map_or(([-1.2, -3.0, 0.0], [1.2, 3.0, 2.8]), |rec| {
                            (rec.bbox_min, rec.bbox_max)
                        });
                    self.last_vehicle_boxes.push(DevVehicleBoxRecord {
                        physics_mat: item.physics_world_mat,
                        visual_mat: item.visual_world_mat,
                        bbox_min,
                        bbox_max,
                        is_player: item.is_player,
                        dist_m,
                    });
                }
                self.last_vehicle_boxes
                    .sort_by(|a, b| a.dist_m.total_cmp(&b.dist_m));
                self.last_vehicle_boxes.truncate(32);
            }

            // Deviation DEV-038: hoist Classic 8-light gathering & Clustered light preparation
            // before Pass 3 Prepass so single-compiled room/tree/vehicle batches carry identical
            // lighting in both Clustered Forward+ and Classic + High/Ultra SSR configurations.
            let (extra_lights, clustered_frame, main_scene_lamps, main_local_lights) =
                if let Some((clustered, scene_lamps)) = hoisted_clustered {
                    let mut local_lights =
                        Vec::with_capacity(clustered.dynamic_lights.len() + scene_lamps.len());
                    let mut local_origins: Vec<&'static str> =
                        Vec::with_capacity(clustered.dynamic_lights.len() + scene_lamps.len());
                    local_lights.extend_from_slice(&clustered.dynamic_lights);
                    local_origins.extend_from_slice(&clustered.dynamic_origins);
                    local_lights.extend_from_slice(&scene_lamps);
                    local_origins.resize(local_lights.len(), "Лампа");

                    let dropped_locals = prioritize_clustered_local_lights_with_origins(
                        &mut local_lights,
                        &mut local_origins,
                        cam_pos,
                    );
                    self.last_active_lights_count =
                        (clustered.directional_lights.len() + local_lights.len()) as u32;

                    let cluster_stats_opt = if self.want_cluster_stats {
                        let cs = openkor_render::compute_cluster_light_stats(
                            &main_view_4x4,
                            &main_dev_vp.proj_4x4,
                            [1.0, 1.0, 0.0, 0.0],
                            main_cam.near_z as f32,
                            main_cam.far_z as f32,
                            &local_lights,
                        );
                        self.last_cluster_stats = Some(DevClusterLightStats {
                            active_clusters: cs.active_clusters,
                            total_assignments: cs.total_assignments,
                            peak_lights_per_cluster: cs.peak_lights_per_cluster,
                            overflow_clusters: cs.overflow_clusters,
                            dropped_assignments: cs.dropped_assignments,
                        });
                        Some(cs)
                    } else {
                        self.last_cluster_stats = None;
                        None
                    };

                    if self.want_light_rows {
                        let mut rows = Vec::with_capacity(
                            (clustered.directional_lights.len()
                                + local_lights.len()
                                + dropped_locals.len())
                            .min(64),
                        );
                        for (di, l) in clustered.directional_lights.iter().enumerate() {
                            rows.push(DevLightInspectRow {
                                slot: rows.len(),
                                kind: "DIR",
                                origin: if di == 0 {
                                    "Солнце"
                                } else {
                                    "Молния"
                                },
                                fate: "Dir",
                                dropped: false,
                                diffuse_rgb: [l.diffuse[0], l.diffuse[1], l.diffuse[2]],
                                range: l.range,
                                dist_m: 0.0,
                                pos_or_dir: l.direction,
                                direction: l.direction,
                                inner_cone_rad: 0.0,
                                outer_cone_rad: 0.0,
                                cluster_hits: 0,
                            });
                        }
                        let active_cap = 64usize.saturating_sub(dropped_locals.len());
                        for (li, (l, &origin)) in
                            local_lights.iter().zip(local_origins.iter()).enumerate()
                        {
                            if rows.len() >= active_cap {
                                break;
                            }
                            let hits = cluster_stats_opt
                                .as_ref()
                                .and_then(|cs| cs.light_cluster_hits.get(li).copied())
                                .unwrap_or(0);
                            let dist_m = (Vec3::new(l.position[0], l.position[1], l.position[2])
                                - cam_pos)
                                .length() as f32;
                            rows.push(DevLightInspectRow {
                                slot: rows.len(),
                                kind: match l.kind {
                                    LightType::Directional => "DIR",
                                    LightType::Spot => "SPOT",
                                    LightType::Point => "PNT",
                                },
                                origin,
                                fate: "Кластер",
                                dropped: false,
                                diffuse_rgb: [l.diffuse[0], l.diffuse[1], l.diffuse[2]],
                                range: l.range,
                                dist_m,
                                pos_or_dir: l.position,
                                direction: l.direction,
                                inner_cone_rad: l.theta,
                                outer_cone_rad: l.phi,
                                cluster_hits: hits,
                            });
                        }
                        for (l, origin) in dropped_locals {
                            if rows.len() >= 64 {
                                break;
                            }
                            let dist_m = (Vec3::new(l.position[0], l.position[1], l.position[2])
                                - cam_pos)
                                .length() as f32;
                            rows.push(DevLightInspectRow {
                                slot: rows.len(),
                                kind: match l.kind {
                                    LightType::Directional => "DIR",
                                    LightType::Spot => "SPOT",
                                    LightType::Point => "PNT",
                                },
                                origin,
                                fate: "Отброш.",
                                dropped: true,
                                diffuse_rgb: [l.diffuse[0], l.diffuse[1], l.diffuse[2]],
                                range: l.range,
                                dist_m,
                                pos_or_dir: l.position,
                                direction: l.direction,
                                inner_cone_rad: l.theta,
                                outer_cone_rad: l.phi,
                                cluster_hits: 0,
                            });
                        }
                        self.last_lights = rows;
                    }
                    (Vec::new(), Some(clustered), scene_lamps, local_lights)
                } else {
                    self.last_cluster_stats = None;
                    let classic_lights = self.gather_frame_lights(host, &frame_ctx, &vehicle_items);
                    self.last_active_lights_count = classic_lights.len() as u32;
                    if self.want_light_rows {
                        self.last_lights = classic_lights
                            .iter()
                            .enumerate()
                            .take(16)
                            .map(|(slot, l)| {
                                let dropped = slot >= 8;
                                let kind = match l.light_type {
                                    openkor_scene::SceneLightType::Directional => "DIR",
                                    openkor_scene::SceneLightType::Spot => "SPOT",
                                    openkor_scene::SceneLightType::Point => "PNT",
                                };
                                let dist_m = if kind == "DIR" {
                                    0.0
                                } else {
                                    (l.position - cam_pos).length() as f32
                                };
                                DevLightInspectRow {
                                    slot,
                                    kind,
                                    origin: if kind == "DIR" {
                                        "Солнце"
                                    } else {
                                        "Сцена"
                                    },
                                    fate: if dropped { "Отброш." } else { "Classic" },
                                    dropped,
                                    diffuse_rgb: [l.diffuse[0], l.diffuse[1], l.diffuse[2]],
                                    range: l.range,
                                    dist_m,
                                    pos_or_dir: if kind == "DIR" {
                                        [l.direction.x, l.direction.y, l.direction.z]
                                    } else {
                                        [l.position.x, l.position.y, l.position.z]
                                    },
                                    direction: [l.direction.x, l.direction.y, l.direction.z],
                                    inner_cone_rad: l.theta,
                                    outer_cone_rad: l.phi,
                                    cluster_hits: 0,
                                }
                            })
                            .collect();
                    }
                    (classic_lights, None, Vec::new(), Vec::new())
                };

            let prepass_active = engine.effective_prepass_frame_active();
            let ssr_active = engine.effective_ssr_frame_active();
            let emit_ctx = WorldEmitterCamera {
                camera: &main_cam,
                camera_world_pos: cam_pos,
                camera_yaw: cam_yaw,
                fog_scope: scaled_fog_scope,
                global_lights: &extra_lights,
                frame_time_secs: frame_time,
                params,
            };
            let sea_active =
                active_sea_cluster(host, free_cam.is_some_and(|fc| fc.active), cam_pos);

            let player_mirror_geom =
                Self::compute_player_mirror_geom(host, &frame_ctx, player_car, player_interp_world);
            // Always reset per-frame mirror overlay rects and scene-submit counters.
            self.last_top_mirror_rect = None;
            self.last_side_mirrors.clear();
            self.last_scene_submit_stats = SceneSubmitStats::default();

            // Pass 1.5 (Deviation DEV-047): Frustum-culled offscreen `ForwardHemi` 3D RTT side
            // mirrors rendered strictly BEFORE both `prepass_active` and TBDR main branches so the
            // main MSAA/HDR pass stays completely unbroken and `MirrorGlassL`/`MirrorGlassR` +
            // fixed-meter 3D retail mirror quads sample live perspective-correct reflections.
            let side_mirror_rendered = if !self.classic_mode
                && !self.dev_render_overrides.disable_side_mirrors
                && let Some(&mirror_root) = active_roots.first()
                && let Some(ref cab) = cab_render_info
                && let Some(ref pm) = player_mirror_geom
            {
                let mir_start = Instant::now();
                let rtt_mirror_ctx = MirrorPassCtx {
                    mirror_root,
                    extra_lights: &extra_lights,
                    clustered: clustered_frame.as_ref(),
                    frame_precip_in: None,
                    all_seen_rooms: &all_seen_rooms,
                    vehicle_items: &vehicle_items,
                    player_mirror: Some(pm),
                };
                let (rtt_batches, rendered_flags) = self.render_side_mirror_rtt_passes(
                    engine,
                    host,
                    &frame_ctx,
                    &rtt_mirror_ctx,
                    cab,
                )?;
                total_batches += rtt_batches;
                self.last_cpu_phase_spans.push((
                    RenderCpuPhase::Mirrors,
                    mir_start,
                    mir_start.elapsed(),
                ));
                rendered_flags
            } else {
                [false, false]
            };
            let looking_forward_for_rain = wrap_angle_pi(self.effective_cab_look_yaw()).abs()
                <= 0.75
                && self.cam_feel.cab_mouse_pitch.abs() <= 0.45;
            let main_phase_start = Instant::now();

            if prepass_active {
                // Deviation DEV-038 / DEV-039: Optional Desktop Depth + Compact Normal/Roughness
                // Prepass (Pass 3) -> Depth Resolve (Pass 3.5) -> Optional Pass 4 GTAO -> Pass 5
                // MSAA Depth-Equal Opaque -> Optional Pass 6 Wet-Road SSR + Bilateral Composite ->
                // Pass 7 PostSsr1x (1x transparents + side mirrors & 2D bezels) -> Pass 8
                // CabMsaa/CabComposite -> trailing top mirror.
                let tree_sway_arg =
                    (!self.tree_sway_offsets.is_empty()).then_some(&self.tree_sway_offsets);
                let compiled_rooms: Vec<CompiledSceneFrame> = collected_vis
                    .iter()
                    .map(|vis| {
                        compile_scene_draws_with_overrides(
                            &host.env.scene.graph,
                            base_layered,
                            vis,
                            None,
                            &[],
                            &[],
                            &extra_lights,
                            tree_sway_arg,
                            &compile_opts,
                            |c| self.assets.palette_for_cluster(c),
                            |c, idx| self.assets.tex_meta(c, idx),
                            |c, idx| self.assets.mask_dims(c, idx),
                        )
                    })
                    .collect();
                let compiled_falling_trees = self.compile_falling_trees_frame(
                    host,
                    &frame_ctx,
                    &scaled_fog_scope,
                    &extra_lights,
                );
                let compiled_vehicles = self.compile_live_vehicles_for_ssr(
                    host,
                    &frame_ctx,
                    &vehicle_items,
                    &main_mvp,
                    &extra_lights,
                );

                let world_frames: Vec<(&VisibilityFrame, &CompiledSceneFrame)> =
                    collected_vis.iter().zip(compiled_rooms.iter()).collect();
                let mut world_and_tree_frames = world_frames.clone();
                if let Some((ref tree_vis, ref tree_frame)) = compiled_falling_trees {
                    world_and_tree_frames.push((tree_vis, tree_frame));
                }

                // Pass 3 (+ Pass 3.5 DepthResolve on msaa > 1): strictly non-blended Z-writers.
                if engine.begin_prepass() {
                    let prepass_res = (|| -> Result<(), RenderError> {
                        if let Some(terrain_clu) = terrain_active_cluster
                            && let Some(terrain) = self.terrain.as_mut()
                        {
                            let _ = terrain.render_terrain_opaque_only(
                                engine,
                                &mut self.assets,
                                &host.env.scene.graph,
                                terrain_clu,
                                &emit_ctx,
                                Some(vfs),
                            )?;
                        }
                        let pre_stats = self.submitter.submit_compiled_frames_masked(
                            engine,
                            &mut self.assets,
                            &host.env.scene.graph,
                            &world_and_tree_frames,
                            &params,
                            Some(vfs),
                            SubmitPassMask::PrepassOpaque,
                        )?;
                        self.last_scene_submit_stats.add_assign(pre_stats);
                        let _ = self.submit_compiled_live_vehicles_masked(
                            engine,
                            host,
                            &frame_ctx,
                            &compiled_vehicles,
                            SubmitPassMask::PrepassOpaque,
                        )?;
                        let _ = self.render_mod_vehicles_opaque(
                            engine,
                            host,
                            &frame_ctx,
                            &main_view_4x4,
                            &main_dev_vp,
                            &vehicle_items,
                            &main_mvp,
                            &extra_lights,
                            !in_cab_view,
                        )?;
                        if !in_cab_view && !player_mod_has_ext_int {
                            let _ = self.render_player_exterior_lod_interior_opaque(
                                engine,
                                host,
                                &frame_ctx,
                                &main_view_4x4,
                                &main_dev_vp,
                                &vehicle_items,
                                player_car,
                            )?;
                        }
                        Ok(())
                    })();
                    engine.end_prepass();
                    prepass_res?;
                }

                // Pass 5: Color-only clear (preserving Prepass depth) + depth-disabled backdrop/sky
                // + depth-equal opaque shading (`SSR_ACTIVE` on wet roads).
                engine.clear(ClearFlags::COLOR, weather_out.sky_clear_color, 1.0, None);
                total_batches += self.render_backdrop_and_sky_pass(
                    engine,
                    host,
                    &frame_ctx,
                    base_layered,
                    &cam_world,
                    aspect,
                    true,
                )?;
                // Storm lightning bolts belong in the sky layer (matching retail `SkyEffect` /
                // `flash tex 29 noz`): drawn right after sky and strictly BEFORE Pass 5 opaque
                // terrain/buildings/cutout trees and Pass 7 foliage so geometry occludes them
                // cleanly and Pass 6 SSR reflects sky bolts in wet puddles.
                if self.show_world_emitters
                    && let Some(common_clu) = common_cluster
                {
                    let wv = WeatherVisuals::default();
                    for bolt in &self.lightning_bolts {
                        if wv.render_lightning_bolt_world(
                            engine,
                            &mut self.assets,
                            &host.env.scene.graph,
                            common_clu,
                            &emit_ctx,
                            weather_out,
                            bolt.pos,
                            bolt.age,
                            Some(vfs),
                        )? {
                            total_batches += 1;
                        }
                    }
                }

                // Keep main ClusteredView open across Pass 5 -> Pass 6 -> Pass 7 world transparents,
                // closing strictly before Pass 5.26 lens flares & Pass 5.25b side mirrors.
                if let Some(ref clustered) = clustered_frame {
                    Self::begin_main_clustered_view(
                        engine,
                        clustered,
                        &main_local_lights,
                        &main_view_4x4,
                        &main_dev_vp,
                        &main_cam,
                    );
                }

                let mut post_ssr_open = false;
                let mut clustered_open = clustered_frame.is_some();
                let ssr_world_res = (|| -> Result<Option<PrecipitationLiveInput>, RenderError> {
                    if let Some(terrain_clu) = terrain_active_cluster
                        && let Some(terrain) = self.terrain.as_mut()
                    {
                        let tris = terrain.render_terrain_opaque_only(
                            engine,
                            &mut self.assets,
                            &host.env.scene.graph,
                            terrain_clu,
                            &emit_ctx,
                            Some(vfs),
                        )?;
                        if tris > 0 {
                            total_batches += 1;
                        }
                    }
                    let opaque_stats = self.submitter.submit_compiled_frames_masked(
                        engine,
                        &mut self.assets,
                        &host.env.scene.graph,
                        &world_and_tree_frames,
                        &params,
                        Some(vfs),
                        SubmitPassMask::MainOpaque,
                    )?;
                    total_batches += opaque_stats.batches_submitted;
                    self.last_scene_submit_stats.add_assign(opaque_stats);
                    total_batches += self.submit_compiled_live_vehicles_masked(
                        engine,
                        host,
                        &frame_ctx,
                        &compiled_vehicles,
                        SubmitPassMask::MainOpaque,
                    )?;
                    total_batches += self.render_mod_vehicles_opaque(
                        engine,
                        host,
                        &frame_ctx,
                        &main_view_4x4,
                        &main_dev_vp,
                        &vehicle_items,
                        &main_mvp,
                        &extra_lights,
                        !in_cab_view,
                    )?;
                    if !in_cab_view && !player_mod_has_ext_int {
                        total_batches += self.render_player_exterior_lod_interior_opaque(
                            engine,
                            host,
                            &frame_ctx,
                            &main_view_4x4,
                            &main_dev_vp,
                            &vehicle_items,
                            player_car,
                        )?;
                    }
                    // Pass 5b: Z-tested emissive lamp/marker glares (`common_SizeLight`, `mat_lg_*`,
                    // streetlamp glows, police beacons) rendered strictly after opaque geometry and
                    // before Pass 6 SSR so wet-road puddles reflect truck marker lights and lamps.
                    let emissive_stats = self.submitter.submit_compiled_frames_masked(
                        engine,
                        &mut self.assets,
                        &host.env.scene.graph,
                        &world_frames,
                        &params,
                        Some(vfs),
                        SubmitPassMask::PreSsrEmissive,
                    )?;
                    total_batches += emissive_stats.batches_submitted;
                    self.last_scene_submit_stats.add_assign(emissive_stats);
                    total_batches += self.submit_compiled_live_vehicles_pre_ssr_emissive(
                        engine,
                        host,
                        &frame_ctx,
                        &vehicle_items,
                        &compiled_vehicles,
                    )?;

                    // Pass 6: When `ssr_active` (wet frame or Normals/SSRConfidence debug view),
                    // run Pass 6 Hi-Z + SSR raymarch + fused bilateral composite and open Pass 7
                    // `PostSsr1x`. When `!ssr_active` (dry frame with AO on, or standalone Desktop
                    // GTAO), clear prepass/AO readiness without closing the unbroken MSAA
                    // `ScenePass` so Pass 7 transparents, mirrors, and 3D cab stay single-pass
                    // without `PostSsr1x` or `CabMsaa`/`cab_1x` composite overhead (DEV-041).
                    if ssr_active {
                        engine.execute_ssr_pass();
                        // Pass 7: PostSsr1x (1x scene_hdr + 1x scene_depth_1x / scene_depth).
                        // BlendedZWriters + Argb4444 terrain foliage ALWAYS run here (both 1x and 4x
                        // MSAA) strictly after SSR so wet-road normals behind bushes/fences/people
                        // never bleed puddle reflections onto them.
                        engine.begin_post_ssr_scene_pass();
                        post_ssr_open = true;
                    } else {
                        engine.finish_prepass_frame_without_ssr();
                    }

                    if let Some(terrain_clu) = terrain_active_cluster
                        && let Some(terrain) = self.terrain.as_mut()
                    {
                        let tris = terrain.render_foliage_only(
                            engine,
                            &mut self.assets,
                            &host.env.scene.graph,
                            terrain_clu,
                            &emit_ctx,
                            true,
                            Some(vfs),
                        )?;
                        if tris > 0 {
                            total_batches += 1;
                        }
                    }
                    let bzw_stats = self.submitter.submit_compiled_frames_masked(
                        engine,
                        &mut self.assets,
                        &host.env.scene.graph,
                        &world_and_tree_frames,
                        &params,
                        Some(vfs),
                        SubmitPassMask::BlendedZWriters,
                    )?;
                    total_batches += bzw_stats.batches_submitted;
                    self.last_scene_submit_stats.add_assign(bzw_stats);
                    total_batches += self.submit_compiled_live_vehicles_masked(
                        engine,
                        host,
                        &frame_ctx,
                        &compiled_vehicles,
                        SubmitPassMask::BlendedZWriters,
                    )?;

                    let soft_stats = self.submitter.submit_compiled_frames_masked(
                        engine,
                        &mut self.assets,
                        &host.env.scene.graph,
                        &world_frames,
                        &params,
                        Some(vfs),
                        SubmitPassMask::SoftTransparent,
                    )?;
                    total_batches += soft_stats.batches_submitted;
                    self.last_scene_submit_stats.add_assign(soft_stats);

                    if self.show_world_emitters
                        && let Some(sea_clu) = sea_active
                    {
                        let (tris, _) = self.marine.render(
                            engine,
                            &mut self.assets,
                            &host.env.scene.graph,
                            sea_clu,
                            common_cluster,
                            &emit_ctx,
                            Some(vfs),
                        )?;
                        if tris > 0 {
                            total_batches += 1;
                        }
                    }

                    if let Some((ref tree_vis, ref tree_frame)) = compiled_falling_trees {
                        let stats = self.submitter.submit_compiled_frame_masked(
                            engine,
                            &mut self.assets,
                            &host.env.scene.graph,
                            tree_vis,
                            tree_frame,
                            &params,
                            Some(vfs),
                            SubmitPassMask::SoftTransparent,
                        )?;
                        total_batches += stats.batches_submitted;
                        self.last_scene_submit_stats.add_assign(stats);
                    }

                    total_batches += self.submit_compiled_live_vehicles_post_ssr(
                        engine,
                        host,
                        &frame_ctx,
                        &compiled_vehicles,
                    )?;
                    if !in_cab_view && !player_mod_has_ext_int {
                        total_batches += self.render_player_exterior_lod_interior_translucent(
                            engine,
                            host,
                            &frame_ctx,
                            &main_view_4x4,
                            &main_dev_vp,
                            &vehicle_items,
                            player_car,
                        )?;
                    }
                    total_batches += self.render_mod_vehicles_translucent(
                        engine,
                        host,
                        &frame_ctx,
                        &main_view_4x4,
                        &main_dev_vp,
                        &vehicle_items,
                        &main_mvp,
                        &extra_lights,
                        !in_cab_view,
                    )?;

                    let (fx_batches, frame_precip_in) = self.render_post_vehicle_world_fx(
                        engine,
                        host,
                        &frame_ctx,
                        &emit_ctx,
                        &vehicle_items,
                        &main_scene_lamps,
                        &collected_vis,
                        terrain_solid_trees_sync.as_deref(),
                        player_car,
                        sea_active.is_some(),
                    )?;
                    total_batches += fx_batches;

                    if clustered_open {
                        engine.end_clustered_view();
                        clustered_open = false;
                    }

                    // Pass 5.26: Foreground sun/lens flare rings inside PostSsr1x.
                    total_batches +=
                        self.render_foreground_lens_flare_pass(engine, host, &frame_ctx)?;

                    // Pass 5.25b: Cab side mirrors + 2D bezels inside PostSsr1x (before Pass 8 cab
                    // so cab A-pillars still occlude side mirrors cleanly).
                    let mirror_ctx = active_roots.first().map(|&mirror_root| MirrorPassCtx {
                        mirror_root,
                        extra_lights: &extra_lights,
                        clustered: clustered_frame.as_ref(),
                        frame_precip_in: frame_precip_in.as_ref(),
                        all_seen_rooms: &all_seen_rooms,
                        vehicle_items: &vehicle_items,
                        player_mirror: player_mirror_geom.as_ref(),
                    });
                    self.last_cpu_phase_spans.push((
                        RenderCpuPhase::MainPrepass,
                        main_phase_start,
                        main_phase_start.elapsed(),
                    ));
                    if !self.dev_render_overrides.disable_side_mirrors
                        && let Some(ref mirror_ctx) = mirror_ctx
                        && let Some(ref cab) = cab_render_info
                    {
                        let mir_start = Instant::now();
                        total_batches += self.render_cab_side_mirrors_pass(
                            engine,
                            host,
                            &frame_ctx,
                            mirror_ctx,
                            cab,
                            side_mirror_rendered,
                            &mut ui_renderer,
                        )?;
                        self.last_cpu_phase_spans.push((
                            RenderCpuPhase::Mirrors,
                            mir_start,
                            mir_start.elapsed(),
                        ));
                    }

                    Ok(frame_precip_in)
                })();
                if clustered_open {
                    engine.end_clustered_view();
                }
                if post_ssr_open {
                    engine.end_post_ssr_scene_pass();
                }
                let frame_precip_in = ssr_world_res?;

                // Seed initial windscreen raindrop refraction (and upload mask) strictly BEFORE
                // opening `CabMsaa` so `capture_glass_refraction` never splits `CabMsaa`.
                if let Some(ref cab) = cab_render_info
                    && let Some(ws) = windscreen.as_deref_mut()
                    && let Some(cab_node) = host.env.scene.graph.node(cab.cab_root)
                {
                    let _ = ws.upload_textures_guarded(
                        engine,
                        &mut self.assets,
                        cab_node.cluster,
                        looking_forward_for_rain,
                    );
                }

                // Pass 8: MSAA-preserving 3D cab interior (Pass 5.5) or chase mini-panel (Pass 5.6);
                // skipped entirely when neither draws (e.g. Free Cam).
                let will_draw_chase_panel = if !in_free_cam
                    && host.world.core.player_view.camera_mode_1400 != 0
                    && player_car.is_some()
                {
                    if self.chase_panel_parts.is_none() {
                        self.chase_panel_parts = resolve_chase_panel_parts(&host.env.scene.graph);
                    }
                    self.chase_panel_parts.is_some()
                } else {
                    false
                };
                let will_draw_cab =
                    cab_render_info.is_some() && !self.dev_render_overrides.disable_cab_3d;
                if will_draw_cab || will_draw_chase_panel {
                    let cab_start = Instant::now();
                    let in_cab_msaa = if ssr_active {
                        engine.begin_cab_msaa_pass()
                    } else {
                        false
                    };
                    if ssr_active && !in_cab_msaa {
                        engine.begin_post_ssr_scene_pass();
                    }
                    let cab_res = (|| -> Result<(), RenderError> {
                        if will_draw_cab && let Some(ref cab) = cab_render_info {
                            total_batches += self.render_cab_interior_pass(
                                engine,
                                host,
                                &frame_ctx,
                                cab,
                                windscreen.as_deref(),
                                clustered_frame
                                    .as_ref()
                                    .map(|cl| (cl, main_scene_lamps.as_slice())),
                                side_mirror_rendered,
                            )?;
                        }
                        if will_draw_chase_panel {
                            total_batches += self.render_chase_panel_pass(
                                engine,
                                host,
                                &frame_ctx,
                                player_car,
                                interp_player_gauges,
                            )?;
                        }
                        Ok(())
                    })();
                    if in_cab_msaa {
                        engine.end_cab_msaa_pass();
                    } else if ssr_active {
                        engine.end_post_ssr_scene_pass();
                    }
                    cab_res?;
                    self.last_cpu_phase_spans.push((
                        RenderCpuPhase::Cab,
                        cab_start,
                        cab_start.elapsed(),
                    ));
                }

                // Trailing Pass 6: Top center rear-view mirror over the 3D cab roof
                // (`PostSsr1x` with fused CabComposite when `ssr_active`, or unbroken MSAA
                // `ScenePass` during standalone Desktop GTAO).
                let want_top_mirror = !self.dev_render_overrides.disable_top_mirror
                    && !active_roots.is_empty()
                    && self.should_show_top_mirror(
                        !in_free_cam && host.world.core.player_view.camera_mode_1400 == 0,
                    )
                    && native_w >= 160
                    && native_h >= 120;
                if want_top_mirror && let Some(&mirror_root) = active_roots.first() {
                    let mir_start = Instant::now();
                    let mirror_ctx = MirrorPassCtx {
                        mirror_root,
                        extra_lights: &extra_lights,
                        clustered: clustered_frame.as_ref(),
                        frame_precip_in: frame_precip_in.as_ref(),
                        all_seen_rooms: &all_seen_rooms,
                        vehicle_items: &vehicle_items,
                        player_mirror: player_mirror_geom.as_ref(),
                    };
                    if ssr_active {
                        engine.begin_post_ssr_scene_pass();
                    }
                    let top_res =
                        self.render_top_mirror_pass(engine, host, &frame_ctx, &mirror_ctx);
                    if ssr_active {
                        engine.end_post_ssr_scene_pass();
                    }
                    total_batches += top_res?;
                    self.last_cpu_phase_spans.push((
                        RenderCpuPhase::Mirrors,
                        mir_start,
                        mir_start.elapsed(),
                    ));
                }
            } else {
                // Single-pass TBDR path (Android, Off/Low/Medium, and Classic preset).
                engine.clear(
                    ClearFlags::COLOR_AND_DEPTH,
                    weather_out.sky_clear_color,
                    1.0,
                    None,
                );
                total_batches += self.render_backdrop_and_sky_pass(
                    engine,
                    host,
                    &frame_ctx,
                    base_layered,
                    &cam_world,
                    aspect,
                    false,
                )?;

                if let Some(ref clustered) = clustered_frame {
                    Self::begin_main_clustered_view(
                        engine,
                        clustered,
                        &main_local_lights,
                        &main_view_4x4,
                        &main_dev_vp,
                        &main_cam,
                    );
                }

                let main_world_res = (|| -> Result<Option<PrecipitationLiveInput>, RenderError> {
                    if self.show_world_emitters
                        && let Some(common_clu) = common_cluster
                    {
                        let wv = WeatherVisuals::default();
                        for bolt in &self.lightning_bolts {
                            if wv.render_lightning_bolt_world(
                                engine,
                                &mut self.assets,
                                &host.env.scene.graph,
                                common_clu,
                                &emit_ctx,
                                weather_out,
                                bolt.pos,
                                bolt.age,
                                Some(vfs),
                            )? {
                                total_batches += 1;
                            }
                        }
                    }

                    if let Some(terrain_clu) = terrain_active_cluster
                        && let Some(terrain) = self.terrain.as_mut()
                    {
                        let tris = terrain.render_terrain_and_foliage(
                            engine,
                            &mut self.assets,
                            &host.env.scene.graph,
                            terrain_clu,
                            &emit_ctx,
                            true,
                            true,
                            Some(vfs),
                        )?;
                        if tris > 0 {
                            total_batches += 1;
                        }
                    }

                    let tree_sway_arg =
                        (!self.tree_sway_offsets.is_empty()).then_some(&self.tree_sway_offsets);
                    let compiled_rooms: Vec<CompiledSceneFrame> = collected_vis
                        .iter()
                        .map(|vis| {
                            compile_scene_draws_with_overrides(
                                &host.env.scene.graph,
                                base_layered,
                                vis,
                                None,
                                &[],
                                &[],
                                &extra_lights,
                                tree_sway_arg,
                                &compile_opts,
                                |c| self.assets.palette_for_cluster(c),
                                |c, idx| self.assets.tex_meta(c, idx),
                                |c, idx| self.assets.mask_dims(c, idx),
                            )
                        })
                        .collect();
                    let compiled_falling_trees = self.compile_falling_trees_frame(
                        host,
                        &frame_ctx,
                        &scaled_fog_scope,
                        &extra_lights,
                    );
                    let mut world_frames: Vec<(&VisibilityFrame, &CompiledSceneFrame)> =
                        collected_vis.iter().zip(compiled_rooms.iter()).collect();
                    if let Some((ref tree_vis, ref tree_frame)) = compiled_falling_trees {
                        world_frames.push((tree_vis, tree_frame));
                    }
                    let stats = self.submitter.submit_compiled_frames_masked(
                        engine,
                        &mut self.assets,
                        &host.env.scene.graph,
                        &world_frames,
                        &params,
                        Some(vfs),
                        SubmitPassMask::All,
                    )?;
                    total_batches += stats.batches_submitted;
                    self.last_scene_submit_stats.add_assign(stats);

                    if self.show_world_emitters
                        && let Some(sea_clu) = sea_active
                    {
                        let (tris, _) = self.marine.render(
                            engine,
                            &mut self.assets,
                            &host.env.scene.graph,
                            sea_clu,
                            common_cluster,
                            &emit_ctx,
                            Some(vfs),
                        )?;
                        if tris > 0 {
                            total_batches += 1;
                        }
                    }

                    total_batches += self.render_live_vehicles_pass(
                        engine,
                        host,
                        &frame_ctx,
                        &vehicle_items,
                        &main_mvp,
                        &extra_lights,
                    )?;
                    total_batches += self.render_mod_vehicles_opaque(
                        engine,
                        host,
                        &frame_ctx,
                        &main_view_4x4,
                        &main_dev_vp,
                        &vehicle_items,
                        &main_mvp,
                        &extra_lights,
                        !in_cab_view,
                    )?;
                    if !in_cab_view && !player_mod_has_ext_int {
                        total_batches += self.render_player_exterior_lod_interior_opaque(
                            engine,
                            host,
                            &frame_ctx,
                            &main_view_4x4,
                            &main_dev_vp,
                            &vehicle_items,
                            player_car,
                        )?;
                        total_batches += self.render_player_exterior_lod_interior_translucent(
                            engine,
                            host,
                            &frame_ctx,
                            &main_view_4x4,
                            &main_dev_vp,
                            &vehicle_items,
                            player_car,
                        )?;
                    }
                    total_batches += self.render_mod_vehicles_translucent(
                        engine,
                        host,
                        &frame_ctx,
                        &main_view_4x4,
                        &main_dev_vp,
                        &vehicle_items,
                        &main_mvp,
                        &extra_lights,
                        !in_cab_view,
                    )?;
                    let (fx_batches, frame_precip_in) = self.render_post_vehicle_world_fx(
                        engine,
                        host,
                        &frame_ctx,
                        &emit_ctx,
                        &vehicle_items,
                        &main_scene_lamps,
                        &collected_vis,
                        terrain_solid_trees_sync.as_deref(),
                        player_car,
                        sea_active.is_some(),
                    )?;
                    total_batches += fx_batches;

                    Ok(frame_precip_in)
                })();
                if clustered_frame.is_some() {
                    engine.end_clustered_view();
                }
                let frame_precip_in = main_world_res?;
                self.last_cpu_phase_spans.push((
                    RenderCpuPhase::MainPrepass,
                    main_phase_start,
                    main_phase_start.elapsed(),
                ));

                total_batches +=
                    self.render_foreground_lens_flare_pass(engine, host, &frame_ctx)?;

                let mirror_ctx = active_roots.first().map(|&mirror_root| MirrorPassCtx {
                    mirror_root,
                    extra_lights: &extra_lights,
                    clustered: clustered_frame.as_ref(),
                    frame_precip_in: frame_precip_in.as_ref(),
                    all_seen_rooms: &all_seen_rooms,
                    vehicle_items: &vehicle_items,
                    player_mirror: player_mirror_geom.as_ref(),
                });

                if !self.dev_render_overrides.disable_side_mirrors
                    && let Some(ref mirror_ctx) = mirror_ctx
                    && let Some(ref cab) = cab_render_info
                {
                    let mir_start = Instant::now();
                    total_batches += self.render_cab_side_mirrors_pass(
                        engine,
                        host,
                        &frame_ctx,
                        mirror_ctx,
                        cab,
                        side_mirror_rendered,
                        &mut ui_renderer,
                    )?;
                    self.last_cpu_phase_spans.push((
                        RenderCpuPhase::Mirrors,
                        mir_start,
                        mir_start.elapsed(),
                    ));
                }

                if !self.dev_render_overrides.disable_cab_3d
                    && let Some(ref cab) = cab_render_info
                {
                    let cab_start = Instant::now();
                    if let Some(ws) = windscreen.as_deref_mut()
                        && let Some(cab_node) = host.env.scene.graph.node(cab.cab_root)
                    {
                        let _ = ws.upload_textures_guarded(
                            engine,
                            &mut self.assets,
                            cab_node.cluster,
                            looking_forward_for_rain,
                        );
                    }
                    total_batches += self.render_cab_interior_pass(
                        engine,
                        host,
                        &frame_ctx,
                        cab,
                        windscreen.as_deref(),
                        clustered_frame
                            .as_ref()
                            .map(|cl| (cl, main_scene_lamps.as_slice())),
                        side_mirror_rendered,
                    )?;
                    self.last_cpu_phase_spans.push((
                        RenderCpuPhase::Cab,
                        cab_start,
                        cab_start.elapsed(),
                    ));
                }

                total_batches += self.render_chase_panel_pass(
                    engine,
                    host,
                    &frame_ctx,
                    player_car,
                    interp_player_gauges,
                )?;

                if !self.dev_render_overrides.disable_top_mirror
                    && let Some(ref mirror_ctx) = mirror_ctx
                {
                    let mir_start = Instant::now();
                    total_batches +=
                        self.render_top_mirror_pass(engine, host, &frame_ctx, mirror_ctx)?;
                    self.last_cpu_phase_spans.push((
                        RenderCpuPhase::Mirrors,
                        mir_start,
                        mir_start.elapsed(),
                    ));
                }
            }

            // Post-scene 30 Hz windscreen raindrop refraction refresh (runs AFTER all 3D draws so
            // the 4x MSAA `SceneHDR` pass never splits mid-frame in steady-state rain). Keep `uv_rect`
            // strictly inside the windshield (below any active top mirror, above the dashboard).
            if looking_forward_for_rain
                && let Some(ref cab) = cab_render_info
                && let Some(ws) = windscreen.as_deref_mut()
                && let Some(cab_node) = host.env.scene.graph.node(cab.cab_root)
            {
                let v0 = self.last_top_mirror_rect.map_or(0.06_f32, |mr| {
                    ((mr.y + mr.h) / (frame_ctx.native_h.max(1) as f32) + 0.01).clamp(0.06, 0.32)
                });
                let _ = ws.capture_env_post_scene(
                    engine,
                    &mut self.assets,
                    cab_node.cluster,
                    [0.08, v0, 0.92, 0.56],
                );
            }

            Ok(total_batches)
        })();

        // 5. Unconditional restore of shared palette slot 4 (zero `SceneGraph` mutation occurred)
        //    and sync latest bounded `PassProfiler` timings for `dev_menu` Tab 5.
        self.assets
            .set_shared_palette_entry(4, prepared.prev_palette4);
        self.sync_pass_timings(engine);

        render_result
    }

    #[allow(clippy::too_many_arguments)]
    fn build_player_exterior_lod_frame(
        &self,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        main_view_4x4: &[f32; 16],
        main_dev_vp: &openkor_scene::DeviceViewportProjection,
        vehicle_items: &[VehicleRenderItem],
        player_car: Option<TruckCarId>,
    ) -> Option<(openkor_render::Cabin3dFrameState, [f32; 16])> {
        if self.classic_mode || !self.cabin_3d.has_exterior_lod_interior() {
            return None;
        }
        let pcar = player_car?;
        let item = vehicle_items
            .iter()
            .find(|it| it.is_player && !it.hidden_in_retail_cam)?;
        let v = host.world.core.vehicles.get(pcar)?;
        let m = &item.visual_world_mat.m;
        let truck_world_col = [
            m[0], m[1], m[2], 0.0, // col 0
            m[3], m[4], m[5], 0.0, // col 1
            m[6], m[7], m[8], 0.0, // col 2
            m[9], m[10], m[11], 1.0, // col 3
        ];
        let paint_rgb = host
            .mod_vehicles
            .get_by_car_type(v.car_type)
            .map(|e| e.paint_tint(v.sub_model_20396))
            .unwrap_or(match v.sub_model_20396 {
                1 => [0.85, 0.24, 0.22],
                2 => [0.22, 0.56, 0.30],
                3 => [0.88, 0.78, 0.30],
                _ => [1.0, 1.0, 1.0],
            });
        let steer_pedal = v
            .cab
            .and_then(|cid| host.world.core.cabs.get(cid))
            .map_or(0.0, |c| c.engine.pedal_10720);
        let lod_frame = openkor_render::Cabin3dFrameState {
            view_matrix: *main_view_4x4,
            proj_matrix: main_dev_vp.proj_4x4,
            pixel_viewport: PixelViewport {
                x: main_dev_vp.rect[0],
                y: main_dev_vp.rect[1],
                width: main_dev_vp.rect[2],
                height: main_dev_vp.rect[3],
                min_depth: 0.0,
                max_depth: 1.0,
            },
            logical_viewport: openkor_render::LogicalViewport {
                x: 0.0,
                y: 0.0,
                width: ctx.w as f32,
                height: ctx.h as f32,
            },
            vehicle_cam_origin: host.world.core.player_view.camera_origin_604(),
            wheel_angle_rad: -steer_pedal * self.cam_feel.steering_wheel_half_lock_rad(),
            paint_rgb,
            ignition: v.engine_state_21012 != 0,
            headlights: v.sync.flags_20920 > 0,
            high_beam: v.sync.flags_20920 >= 2,
            radar_installed: v.ramps_21152.get(6).is_some_and(|r| r.range != 0),
            abs_installed: v.ramps_21152.get(5).is_some_and(|r| r.range != 0),
            nitro_installed: v.ramps_21152.get(7).is_some_and(|r| r.range != 0),
            armor_installed: v.ramps_21152.get(4).is_some_and(|r| r.range != 0),
            engine_upgraded: v.ramps_21152.first().is_some_and(|r| r.range != 0),
            ..Default::default()
        };
        Some((lod_frame, truck_world_col))
    }

    #[allow(clippy::too_many_arguments)]
    fn render_player_exterior_lod_interior_opaque(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        main_view_4x4: &[f32; 16],
        main_dev_vp: &openkor_scene::DeviceViewportProjection,
        vehicle_items: &[VehicleRenderItem],
        player_car: Option<TruckCarId>,
    ) -> Result<usize, RenderError> {
        let Some((lod_frame, truck_world_col)) = self.build_player_exterior_lod_frame(
            host,
            ctx,
            main_view_4x4,
            main_dev_vp,
            vehicle_items,
            player_car,
        ) else {
            return Ok(0);
        };
        self.cabin_3d
            .render_exterior_lod_interior_opaque(engine, &lod_frame, truck_world_col)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_player_exterior_lod_interior_translucent(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        main_view_4x4: &[f32; 16],
        main_dev_vp: &openkor_scene::DeviceViewportProjection,
        vehicle_items: &[VehicleRenderItem],
        player_car: Option<TruckCarId>,
    ) -> Result<usize, RenderError> {
        let Some((lod_frame, truck_world_col)) = self.build_player_exterior_lod_frame(
            host,
            ctx,
            main_view_4x4,
            main_dev_vp,
            vehicle_items,
            player_car,
        ) else {
            return Ok(0);
        };
        self.cabin_3d
            .render_exterior_lod_interior_translucent(engine, &lod_frame, truck_world_col)
    }

    fn begin_main_clustered_view(
        engine: &mut RenderEngine,
        clustered: &passes::ClusteredFrameLights,
        main_local_lights: &[LightDesc],
        main_view_4x4: &[f32; 16],
        main_dev_vp: &openkor_scene::DeviceViewportProjection,
        main_cam: &VisibilityCamera,
    ) {
        engine.begin_clustered_view(&ClusteredViewDesc {
            view_matrix: *main_view_4x4,
            proj_matrix: main_dev_vp.proj_4x4,
            pixel_viewport: PixelViewport {
                x: main_dev_vp.rect[0],
                y: main_dev_vp.rect[1],
                width: main_dev_vp.rect[2],
                height: main_dev_vp.rect[3],
                min_depth: 0.0,
                max_depth: 1.0,
            },
            near_z: main_cam.near_z as f32,
            far_z: main_cam.far_z as f32,
            sky_ambient: clustered.sky_ambient,
            ground_ambient: clustered.ground_ambient,
            hemi_up: [0.0, 0.0, 1.0],
            directional_lights: &clustered.directional_lights,
            local_lights: main_local_lights,
        });
    }

    fn compile_falling_trees_frame(
        &self,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        scaled_fog_scope: &openkor_scene::ScopedFogAmbient,
        extra_lights: &[openkor_scene::SceneLightDesc],
    ) -> Option<(VisibilityFrame, CompiledSceneFrame)> {
        if host.env.falling_trees.is_empty() {
            return None;
        }
        let root_view = PortalViewState::from_camera(ctx.main_cam);
        let mut tree_frame = CompiledSceneFrame::default();
        let tree_vis = VisibilityFrame {
            views: vec![root_view],
            ..VisibilityFrame::default()
        };
        for (&mover_id, ft) in &host.env.falling_trees {
            let Some(body) = host.world.core.fleet.get(mover_id) else {
                continue;
            };
            let world_mat = body.item.mat692.mul_mat(&body.item.mat500);
            let tree_pos = Vec3::new(world_mat.m[9], world_mat.m[10], world_mat.m[11]);
            if (tree_pos - ctx.cam_pos).length() > 600.0 {
                continue;
            }
            let Some(cl) = host.env.scene.graph.cluster(ft.cluster) else {
                continue;
            };
            let pal = self.assets.palette_for_cluster(ft.cluster);
            let fog_ambient = compile_fog_ambient(scaled_fog_scope, &pal);
            if let Some(batch) = compile_procedural_tree_batch(
                ft.cluster,
                ft.tree_node,
                0,
                world_mat,
                Vec3::ZERO,
                ft.height,
                ft.flags,
                true,
                255,
                false,
                &cl.materials,
                &root_view,
                &pal,
                &fog_ambient,
                extra_lights,
                ctx.compile_opts,
                |idx| self.assets.tex_meta(ft.cluster, idx),
            ) {
                tree_frame.batches.push(batch);
            }
        }
        (!tree_frame.batches.is_empty()).then_some((tree_vis, tree_frame))
    }

    #[allow(clippy::too_many_arguments)]
    fn render_backdrop_and_sky_pass(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        base_layered: LayeredOverrides<'_>,
        cam_world: &Mat3x4,
        aspect: f32,
        skip_post_depth_clear: bool,
    ) -> Result<usize, RenderError> {
        let mut total_batches = 0usize;
        if self.sky_root.is_none() && ctx.weather_out.sky_idx >= 0 {
            let back_idx = ctx.weather_out.sky_idx as usize;
            let back_cluster = ctx
                .common_cluster
                .filter(|&c| back_idx < self.assets.backdrop_count(c))
                .or_else(|| {
                    NativeSceneAdapter::decode_node(host.env.scene.camera_room)
                        .and_then(|rid| host.env.scene.graph.node(rid))
                        .map(|n| n.cluster)
                        .filter(|&c| back_idx < self.assets.backdrop_count(c))
                });
            if let Some(bclu) = back_cluster
                && let Ok(bt) =
                    self.assets
                        .get_or_upload_backdrop(engine, bclu, back_idx, Some(ctx.vfs))
            {
                let fwd = Vec3::new(cam_world.m[3], cam_world.m[4], cam_world.m[5]);
                let pitch = fwd.z.clamp(-1.0, 1.0).asin();
                let roll = cam_world.m[2].clamp(-1.0, 1.0).asin();
                let strips = compute_backdrop_strips(
                    ctx.w as i32,
                    ctx.h as i32,
                    bt.width as i32,
                    bt.height as i32,
                    ctx.xpyr * 0.75,
                    ctx.xpyr * 0.75 * aspect,
                    ctx.cam_yaw,
                    pitch,
                    roll,
                    0.0,
                    0,
                    0,
                );
                self.submitter.submit_backdrop(
                    engine,
                    &mut self.assets,
                    bclu,
                    back_idx,
                    &strips,
                    (ctx.w, ctx.h),
                    ScissorRect {
                        x: 0,
                        y: 0,
                        width: ctx.w,
                        height: ctx.h,
                    },
                    Some(ctx.vfs),
                )?;
                if !strips.is_empty() {
                    total_batches += 1;
                }
            }
        }
        if let Some(sky_root) = self.sky_root {
            let stats = self.submitter.render_sky_pass_with_overrides_opts(
                engine,
                &mut self.assets,
                &host.env.scene.graph,
                base_layered,
                sky_root,
                self.sky_space,
                self.sky_key,
                ctx.main_cam,
                ctx.cam_pos,
                ctx.weather_out.sky_idx,
                None,
                self.sky_zb,
                self.sky_fun,
                ctx.compile_opts,
                &ctx.params,
                Some(ctx.vfs),
                skip_post_depth_clear,
            )?;
            total_batches += stats.batches_submitted;
        }
        Ok(total_batches)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_post_vehicle_world_fx(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        ctx: &RenderFrameCtx<'_>,
        emit_ctx: &WorldEmitterCamera<'_>,
        vehicle_items: &[VehicleRenderItem],
        scene_lamps: &[LightDesc],
        collected_vis: &[VisibilityFrame],
        terrain_solid_trees_sync: Option<&[[f32; 6]]>,
        player_car: Option<TruckCarId>,
        sea_active: bool,
    ) -> Result<(usize, Option<PrecipitationLiveInput>), RenderError> {
        let mut total_batches = 0usize;
        total_batches +=
            self.render_headlight_beams_pass(engine, host, ctx, vehicle_items, scene_lamps)?;
        total_batches += self.render_parked_and_tree_shadows_pass(
            engine,
            host,
            ctx,
            collected_vis,
            terrain_solid_trees_sync,
        )?;
        let (precip_batches, frame_precip_in) = self.render_precipitation_and_wind_pass(
            engine, host, ctx, emit_ctx, player_car, sea_active,
        )?;
        total_batches += precip_batches;
        if let Some(common_clu) = ctx.common_cluster {
            total_batches += self.render_fx_overlay(
                engine,
                host,
                common_clu,
                emit_ctx,
                ctx.vfs,
                true,
                ctx.eff_alpha,
            )?;
        }
        Ok((total_batches, frame_precip_in))
    }
}

/// Maximum local point/spot lights dispatched to a single Clustered Forward+ view (DEV-034).
pub(super) const MAX_CLUSTERED_LOCAL_LIGHTS: usize = 512;

fn prioritize_clustered_local_lights_inner(
    lights: &mut Vec<LightDesc>,
    mut origins: Option<&mut Vec<&'static str>>,
    cam_pos: Vec3,
    collect_dropped: bool,
) -> Vec<(LightDesc, &'static str)> {
    if lights.len() <= 1 {
        return Vec::new();
    }
    let mut keys: Vec<(f64, usize)> = lights
        .iter()
        .enumerate()
        .map(|(idx, l)| {
            let lp = Vec3::new(l.position[0], l.position[1], l.position[2]);
            let d2 = (lp - cam_pos).length_sq();
            let key = if d2.is_finite() { d2 } else { f64::INFINITY };
            (key, idx)
        })
        .collect();
    keys.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let orig_lights = std::mem::take(lights);
    let orig_origins = origins.as_deref_mut().map(std::mem::take);
    let mut slots: Vec<Option<LightDesc>> = orig_lights.into_iter().map(Some).collect();
    let mut dropped = Vec::new();
    for (rank, (_, idx)) in keys.into_iter().enumerate() {
        let Some(l) = slots[idx].take() else {
            continue;
        };
        let origin = orig_origins
            .as_ref()
            .and_then(|v| v.get(idx).copied())
            .unwrap_or("");
        if rank < MAX_CLUSTERED_LOCAL_LIGHTS {
            lights.push(l);
            if let Some(o) = origins.as_deref_mut() {
                o.push(origin);
            }
        } else if collect_dropped && dropped.len() < 16 {
            dropped.push((l, origin));
        }
    }
    dropped
}

/// Deterministically ranks a view's local lights by squared distance to `cam_pos` (preserving
/// original order on ties) and caps the list to [`MAX_CLUSTERED_LOCAL_LIGHTS`] so nearby
/// vehicle/street lights always fill the 63-light per-cluster slots before distant town lamps.
pub(super) fn prioritize_clustered_local_lights(lights: &mut Vec<LightDesc>, cam_pos: Vec3) {
    let _ = prioritize_clustered_local_lights_inner(lights, None, cam_pos, false);
}

/// Same deterministic ranking as [`prioritize_clustered_local_lights`], keeping parallel origin
/// labels aligned and returning up to `16` dropped overflow lights for Tab 5 Light Inspector.
pub(super) fn prioritize_clustered_local_lights_with_origins(
    lights: &mut Vec<LightDesc>,
    origins: &mut Vec<&'static str>,
    cam_pos: Vec3,
) -> Vec<(LightDesc, &'static str)> {
    prioritize_clustered_local_lights_inner(lights, Some(origins), cam_pos, true)
}

pub(super) fn select_live_roots(
    host: &NativeWorldHost,
    cam_pos: Vec3,
    in_free_cam: bool,
    main_mvp: &Mat3x4,
    near_z: f64,
    far_z: f64,
) -> Vec<NodeId> {
    let mut roots: Vec<NodeId> = Vec::new();
    if !in_free_cam
        && let Some(mut cam_rid) = NativeSceneAdapter::decode_node(host.env.scene.camera_room)
        && host.env.scene.graph.node(cam_rid).is_some_and(|n| n.alive)
    {
        let base_m = host.env.scene.camera_matrix;
        let base_pos = Vec3::new(base_m.m[9], base_m.m[10], base_m.m[11]);
        if (cam_pos - base_pos).length_sq() > 1e-4
            && let Some(crossed) = host
                .env
                .scene
                .graph
                .query_room_transition(cam_rid, base_pos, cam_pos, None)
            && host.env.scene.graph.node(crossed).is_some_and(|n| n.alive)
        {
            cam_rid = crossed;
        }
        roots.push(cam_rid);
        return roots;
    }

    // Fallback or Free Cam: rank frustum-visible alive rooms across mounted map clusters by distance.
    let map_cids: BTreeSet<ClusterId> = host
        .env
        .scene
        .mounted_map_clusters()
        .into_iter()
        .map(|(_, cid)| cid)
        .collect();
    let mut ranked: Vec<(bool, f64, f64, NodeId)> = Vec::new();
    for &rid in host.env.scene.graph.rooms() {
        let Some(node) = host.env.scene.graph.node(rid) else {
            continue;
        };
        if !node.alive || !map_cids.contains(&node.cluster) {
            continue;
        }
        let Some(sph): Option<BoundingSphere> = room_geometry_bounds(&host.env.scene.graph, rid)
        else {
            continue;
        };
        if sph.radius <= 0.1 {
            continue;
        }
        let d = (sph.center - cam_pos).length();
        let r = f64::from(sph.radius);
        let inside = d <= r;
        if !inside
            && view_sphere_clip(main_mvp, near_z, far_z, true, sph) == FrustumClipFlags::OUTSIDE
        {
            continue;
        }
        let primary = if inside { r } else { d - r };
        ranked.push((inside, primary, d, rid));
    }
    ranked.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.2.total_cmp(&b.2))
    });
    let max_surface_dist = far_z.max(2200.0);
    for (inside, surface_dist, _, rid) in ranked {
        if (inside || surface_dist <= max_surface_dist) && !roots.contains(&rid) {
            roots.push(rid);
            if roots.len() >= 48 {
                break;
            }
        }
    }
    roots
}

/// Computes an average ground shadow plane from live touching wheel contacts, rejecting
/// stale or distant contacts (`>= 12.0 m` from the vehicle center) so vehicles transitioning
/// out of rail mode never project their shadows onto a remote plane.
pub(super) fn compute_live_wheel_shadow_plane(
    car_pos: Vec3,
    wheels: &[openkor_world::cab::CabWheelContactState],
) -> Option<(Vec3, Vec3)> {
    const MAX_WHEEL_CONTACT_DIST: f64 = 12.0;
    let mut p_sum = Vec3::ZERO;
    let mut n_sum = Vec3::ZERO;
    let mut count = 0u32;
    for sw in wheels {
        if sw.touching != 0
            && sw.normal.z > 0.25
            && sw.point.z.is_finite()
            && (sw.point - car_pos).length() < MAX_WHEEL_CONTACT_DIST
        {
            p_sum += sw.point;
            n_sum += sw.normal;
            count += 1;
        }
    }
    if count > 0 && n_sum.length() > 1e-4 {
        let inv = 1.0 / (count as f32);
        Some((
            Vec3::new(p_sum.x * inv, p_sum.y * inv, p_sum.z * inv),
            n_sum.normalized(),
        ))
    } else {
        None
    }
}

/// Converts a simulated `openkor-world` [`SimWeatherFrameOutput`] + clock into [`WeatherLiveParams`].
#[must_use]
pub fn build_live_weather_params(
    w: &SimWeatherFrameOutput,
    hour: f64,
    weather_wave: f32,
    lightning_flags: u32,
    game_time: f64,
) -> WeatherLiveParams {
    let is_night = (w.sky.sun_light_bright == 0 && w.sky.amb_light_bright != 0)
        || !(5.5..=21.5).contains(&hour);
    // Exact retail threshold (`effects.cpp:7816`, `helicopter.cpp:3945`): `wave_value(0.0) >= 0.7`.
    let raining = !w.sky.clear_windscreen_rain && weather_wave >= 0.7;
    // Retail `Weather_ApplySky` (`weather.rs:864`): 5 Hz strobe while
    // `lightning_flags & 2` remains active for ~1.0 s.
    let lightning_flash = (lightning_flags & 2) != 0 && ((game_time * 5.0) as i32) % 2 == 0;
    let sun_light_rgb = if w.sky.sun_light_bright != 0 {
        w.sky.sun_light_rgb
    } else if w.sky.amb_light_bright != 0 {
        w.sky.amb_light_rgb
    } else {
        [0.28, 0.32, 0.42]
    };

    // Retail `sun_dir` stores `(cos(az)*cos(el), sin(az)*cos(el), sin(el))`, while `sun_s0`
    // (`Rz(az) * Rx(el) * (0,1,0)`) places the visual sun at `(-sin(az)*cos(el), cos(az)*cos(el), sin(el))`.
    // Align directional light with `sun_s0` (shining downward from sun by day, antipode moon by night).
    let raw_sun = Vec3::new(-w.sky.sun_dir[1], w.sky.sun_dir[0], w.sky.sun_dir[2]);
    let light_dir = if raw_sun.length() > 1e-4 {
        let d = raw_sun.normalized();
        if d.z > 0.0 {
            Vec3::new(-d.x, -d.y, -d.z)
        } else {
            d
        }
    } else if is_night {
        Vec3::new(-0.35, 0.30, -0.88).normalized()
    } else {
        Vec3::new(0.42, 0.35, -0.84).normalized()
    };

    // `SkyDomeKey` only defines region slots `1 = gr_main` (`sky_idx = 0`) and
    // `2 = gr_mount` (`sky_idx = 1`); time-of-day/weather drives `sky_env` and `sky_lamp*`.
    let sky_idx = 0;

    // Blend `WEATHER.INI` `sunsky_*` (`fill_light_rgb`) with `sky_amb_rgb` for authentic sky tone
    // (rather than flat warm `fog_goodday` horizon haze).
    let sky_color_rgb = [
        (w.sky.fill_light_rgb[0] * 0.65 + w.sky.sky_amb_rgb[0] * 0.25).clamp(0.0, 1.0),
        (w.sky.fill_light_rgb[1] * 0.72 + w.sky.sky_amb_rgb[1] * 0.20).clamp(0.0, 1.0),
        (w.sky.fill_light_rgb[2] * 0.88 + w.sky.sky_amb_rgb[2] * 0.12).clamp(0.0, 1.0),
    ];

    WeatherLiveParams {
        fog_palette_rgb: w.sky.sky_fog_palette_rgb,
        sky_color_rgb,
        env_amb_rgb: w.sky.env_amb_rgb,
        sky_amb_rgb: w.sky.sky_amb_rgb,
        sky_fog_d56: w.sky.sky_fog_d56,
        sky_fog_d64: w.sky.sky_fog_d64,
        fog_start: w.sky.fog_start,
        fog_end: w.sky.fog_end,
        sun_light_rgb,
        sun_light_bright: w.sky.sun_light_bright,
        sun_light_alpha: w.sky.sun_light_alpha,
        fill_light_rgb: w.sky.fill_light_rgb,
        rim_light_rgb: w.sky.rim_light_rgb,
        amb_light_rgb: w.sky.amb_light_rgb,
        amb_light_bright: w.sky.amb_light_bright,
        star_dome_rot_y: w.advance.star_dome_rot_y,
        sun_dir: light_dir,
        switch_states: w.sky.switch_states,
        is_night,
        raining,
        lightning_flash,
        sky_idx,
        root_palette_grey: w.daylight.root_palette_grey,
        stillness: w.daylight.stillness,
        ..WeatherLiveParams::default()
    }
}

/// Retail `SwitchAnimator("Faza8Key", 8, 1.0)` phase (`0..=7`, 8 frames per 1.0 s cycle).
#[must_use]
pub(super) fn faza8_phase_for_time(frame_time: f64) -> i32 {
    if !frame_time.is_finite() || frame_time <= 0.0 {
        return 0;
    }
    ((frame_time.fract() * 8.0).floor() as i32).clamp(0, 7)
}

/// Triangulates a Z-strip ordered `parked_car_shadow_quad` (`c0, c1, c2, c3`) into two
/// non-overlapping triangles on the ground contact plane `ground_z`.
#[must_use]
pub(super) fn parked_shadow_quad_vertices(
    corners: [[f32; 3]; 4],
    ground_z: f32,
    alpha_scale: f32,
) -> [Vertex3D; 6] {
    let col = [0.0, 0.0, 0.0, (0.55 * alpha_scale).clamp(0.0, 1.0)];
    let mk = |pt: [f32; 3], uv: [f32; 2]| {
        Vertex3D::from_f32_color([pt[0], pt[1], ground_z], [0.0, 0.0, 1.0], col, uv, uv)
    };
    [
        mk(corners[0], [0.0, 0.0]),
        mk(corners[1], [1.0, 0.0]),
        mk(corners[2], [0.0, 1.0]),
        mk(corners[1], [1.0, 0.0]),
        mk(corners[3], [1.0, 1.0]),
        mk(corners[2], [0.0, 1.0]),
    ]
}

/// Computes matching retail top rear-view mirror `(frame_rect, glass_scissor)` for `m16\mirrTL.msk`
/// (`s_psValues[2]` in `src/truck/world_objects.cpp:1861`: 300×100 frame with 10px glass inset,
/// placed directly below the active [`openkor_ui::TopHudConfig`] top dashboard bar).
#[must_use]
pub fn retail_top_mirror_rects(
    vw: u32,
    vh: u32,
    top_hud: openkor_ui::TopHudConfig,
) -> (UiRect, ScissorRect) {
    let fvw = vw.max(1) as f32;
    let fvh = vh.max(1) as f32;
    let bar_h = openkor_ui::top_dash_bar_layout_ex(fvw, fvh, top_hud).bar_h;
    // Retail `s_psValues[2]` (768p `mirrTL.msk` 300x100) vs `s_psValues[3]` (1200p `mirrTH.msk` 480x170).
    let (base_h, raw_fw, raw_fh, raw_ix, raw_iy, raw_gw, raw_gh, raw_margin) = if vh >= 900 {
        (1200.0_f32, 480.0, 170.0, 10.0, 10.0, 460.0, 150.0, 68.0)
    } else {
        (768.0_f32, 300.0, 100.0, 10.0, 10.0, 280.0, 80.0, 44.0)
    };
    let ms = (fvh / base_h).clamp(0.5, 2.5);
    let s = ms.min(fvw * 0.45 / raw_fw).min(fvh * 0.22 / raw_fh);
    let frame_w = raw_fw * s;
    let frame_h = raw_fh * s;
    let right_margin = raw_margin * s;
    let frame_x = (fvw - frame_w - right_margin).max(0.0).round();
    let frame_y = (bar_h + 2.0).round();

    let gx = (frame_x + raw_ix * s).round().max(0.0) as u32;
    let gy = (frame_y + raw_iy * s).round().max(0.0) as u32;
    let gw = (raw_gw * s).round().max(16.0) as u32;
    let gh = (raw_gh * s).round().max(16.0) as u32;
    let glass = ScissorRect {
        x: gx.min(vw.saturating_sub(1)),
        y: gy.min(vh.saturating_sub(1)),
        width: gw.min(vw.saturating_sub(gx)),
        height: gh.min(vh.saturating_sub(gy)),
    };
    (UiRect::new(frame_x, frame_y, frame_w, frame_h), glass)
}

/// Applies off-axis sub-rectangle frustum scaling/offset to a mirror `proj_mat` when a side
/// mirror glass rectangle overhangs a screen edge (matching `PortalViewState::to_device_viewport`).
pub(super) fn apply_mirror_subrect_proj(
    proj: &mut Mat3x4,
    unclipped: UiRect,
    clipped: ScissorRect,
) {
    let vww = f64::from(clipped.width.max(1));
    let vwh = f64::from(clipped.height.max(1));
    let rw = f64::from(unclipped.w.max(1.0));
    let rh = f64::from(unclipped.h.max(1.0));
    let rx = f64::from(unclipped.x);
    let ry = f64::from(unclipped.y);
    let vwx = f64::from(clipped.x);
    let vwy = f64::from(clipped.y);
    let sx = rw / vww;
    let ox = (2.0 * (rx - vwx) + (rw - vww)) / vww;
    let sy = rh / vwh;
    let oy = (2.0 * (vwy - ry) + (vwh - rh)) / vwh;
    proj.m[0] = (f64::from(proj.m[0]) * sx) as f32;
    proj.m[3] = (f64::from(proj.m[3]) * sx + ox) as f32;
    proj.m[8] = (f64::from(proj.m[8]) * sy) as f32;
    proj.m[5] = (f64::from(proj.m[5]) * sy + oy) as f32;
}

/// Computes the per-vehicle outward side-mirror bracket clearance (in meters along `±X`)
/// so heavy trucks hold their mirrors clear of the A-pillar in forward widescreen view while
/// passenger cars keep mirrors snug against the door.
#[must_use]
pub(super) fn side_mirror_outward_offset(passenger: bool, bbox_width_m: f32) -> f32 {
    if passenger {
        0.04
    } else {
        let w = bbox_width_m.clamp(1.6, 2.8);
        0.06 + ((w - 1.6) / 1.2) * 0.16
    }
}

/// Computes the retail side-mirror bezel, clipped glass scissor, unclipped glass rectangles,
/// and exact `COMMON/esc16.RES` mask asset name:
/// - `vh >= 900`: hi-res `s_psValues[3]` (`m16\mirrLH.msk` `169×419` / `m16\mirrRH.msk` `81×202`).
/// - `vh < 900`: `s_psValues[2]` (`m16\mirrLL.msk` `108×268` / `m16\mirrRL.msk` `50×126`).
///
/// Scales bezel size inversely with `xpyr` (`1.6 / xpyr`) so the mirror stays proportional to
/// the 3D cabin across `Home`/`End` FOV adjustments, and gently foreshortens width (`0.84..=1.0`)
/// when looking straight ahead vs turned toward that side.
#[must_use]
pub(super) fn retail_side_mirror_rects(
    vw: u32,
    vh: u32,
    fx: f32,
    fy: f32,
    is_left: bool,
    xpyr: f32,
    look_yaw: f32,
) -> Option<(UiRect, ScissorRect, UiRect, &'static str)> {
    let fvw = vw.max(1) as f32;
    let fvh = vh.max(1) as f32;
    let hi_res = vh >= 900;
    let base_s = if hi_res {
        (fvh / 1200.0).clamp(0.5, 2.5)
    } else {
        (fvh / 768.0).clamp(0.5, 2.5)
    };
    // Deviation DEV-040: widen clamp to `1.0..=2.4` for opt-in `unified_zoom` while remaining
    // mathematically identical across retail `1.2..=2.0`.
    let fov_s = (1.6 / xpyr.clamp(1.0, 2.4)).clamp(0.66, 1.60);
    let sy = base_s * fov_s;
    let turn_toward = if is_left {
        look_yaw.max(0.0)
    } else {
        (-look_yaw).max(0.0)
    };
    let look_t = (turn_toward / 0.55_f32).clamp(0.0, 1.0);
    let sx = sy * (0.84 + 0.16 * look_t);
    let (raw_fw, raw_fh, raw_ix, raw_iy, raw_gw, raw_gh, asset) = match (is_left, hi_res) {
        (true, true) => (169.0, 419.0, 14.0, 19.0, 126.0, 379.0, "m16\\mirrlh.msk"),
        (true, false) => (108.0, 268.0, 9.0, 12.0, 81.0, 243.0, "m16\\mirrll.msk"),
        (false, true) => (81.0, 202.0, 14.0, 9.0, 60.0, 182.0, "m16\\mirrrh.msk"),
        (false, false) => (50.0, 126.0, 8.0, 6.0, 38.0, 114.0, "m16\\mirrrl.msk"),
    };
    let (fw, fh, ins_x, ins_y, gw, gh) = (
        raw_fw * sx,
        raw_fh * sy,
        raw_ix * sx,
        raw_iy * sy,
        raw_gw * sx,
        raw_gh * sy,
    );
    let frame_x = (fx - ins_x - gw * 0.5).round();
    let frame_y = (fy - ins_y - gh * 0.5).round();
    let glass_left = frame_x + ins_x;
    let glass_top = frame_y + ins_y;
    let glass_right = glass_left + gw;
    let glass_bottom = glass_top + gh;
    // Retail `world_objects.cpp:3919-3921`: require at least 8 px of mirror glass inside viewport.
    if glass_right <= 8.0
        || glass_left >= fvw - 8.0
        || glass_bottom <= 8.0
        || glass_top >= fvh - 8.0
    {
        return None;
    }
    let gx0 = glass_left.round().clamp(0.0, fvw) as u32;
    let gy0 = glass_top.round().clamp(0.0, fvh) as u32;
    let gx1 = glass_right.round().clamp(0.0, fvw) as u32;
    let gy1 = glass_bottom.round().clamp(0.0, fvh) as u32;
    let gw_clip = gx1.saturating_sub(gx0);
    let gh_clip = gy1.saturating_sub(gy0);
    if gw_clip < 8 || gh_clip < 8 {
        return None;
    }
    Some((
        UiRect::new(frame_x, frame_y, fw, fh),
        ScissorRect {
            x: gx0,
            y: gy0,
            width: gw_clip,
            height: gh_clip,
        },
        UiRect::new(glass_left, glass_top, gw, gh),
        asset,
    ))
}

/// Builds a conforming multi-row vehicle shadow triangle mesh using retail `build_ground_decal`
/// (`rows × 6` grid, row stride `6`, `rows` in `4..=16` by distance matching `Shadow_Add`),
/// with soft feathered penumbra vertex alpha matching retail's gentle under-chassis shading.
/// `corners` MUST be in retail Z-order `[FL, FR, BL, BR]` (matching `CarTypeRecord::pts_4` /
/// `body.active_pts`) so `e1 = FR - FL` (width) and `e2 = BL - FL` (length) never shear sideways.
#[cfg(test)]
pub(super) fn build_vehicle_shadow_mesh(
    corners: [Vec3; 4],
    height_k: f32,
    rows: u32,
    shadow_alpha: f32,
    records: &[SurfaceRecord],
) -> Vec<Vertex3D> {
    build_vehicle_shadow_mesh_with_terrain(corners, height_k, rows, shadow_alpha, records, None)
}

/// Evaluates the exact 3D sloped plane height at `(x, y)` from the nearest valid `SurfaceRecord`
/// (preventing sloped road/bridge shadows from flattening when `build_object_decal` runs).
fn nearest_surface_record_z(x: f32, y: f32, records: &[SurfaceRecord]) -> f64 {
    let mut best_d2 = f32::INFINITY;
    let mut best = records[0];
    for &r in records {
        let dx = x - r.point[0];
        let dy = y - r.point[1];
        let d2 = dx * dx + dy * dy;
        if d2 < best_d2 {
            best_d2 = d2;
            best = r;
        }
    }
    let nz = f64::from(best.normal[2]).max(0.25);
    f64::from(best.point[2])
        - (f64::from(best.normal[0]) * f64::from(x - best.point[0])
            + f64::from(best.normal[1]) * f64::from(y - best.point[1]))
            / nz
}

/// Filters `ObstacleRay` hits for Layer 1/3 headlight clipping: ignores upward-facing road/hill
/// surfaces (`normal.z > 0.6`) so uphill ramps never chop headlights, while clipping vertical walls.
pub(super) fn clip_headlight_ray_hit(
    lamp_origin: Vec3,
    hit_point: Vec3,
    hit_normal: Vec3,
) -> Option<f32> {
    if !hit_point.x.is_finite()
        || !hit_point.y.is_finite()
        || !hit_point.z.is_finite()
        || hit_normal.z > 0.6
    {
        return None;
    }
    Some((hit_point - lamp_origin).length() as f32)
}

pub(super) fn build_vehicle_shadow_mesh_with_terrain(
    corners: [Vec3; 4],
    height_k: f32,
    rows: u32,
    shadow_alpha: f32,
    records: &[SurfaceRecord],
    terrain: Option<&TerrainRenderer>,
) -> Vec<Vertex3D> {
    const SHADOW_COLS: usize = 6;
    const MAX_SHADOW_ROWS: usize = 16;
    const MEAN_H_TOL: f32 = 3.0;
    if records.is_empty() {
        return Vec::new();
    }
    let avg_z = 0.25 * (corners[0].z + corners[1].z + corners[2].z + corners[3].z);
    // Retail `Decal_BuildOnObjects` (`src/truck/force_feedback.cpp`): reject any ground record
    // whose height differs from the vehicle footprint by more than `3.0 m` so distant/stale or
    // overhead surfaces never extrapolate a shadow rectangle into the sky.
    let mut valid_buf = [SurfaceRecord {
        point: [0.0; 3],
        normal: [0.0; 3],
    }; 8];
    let mut hit_zs_buf = [0.0_f32; 8];
    let mut valid_len = 0usize;
    for &r in records {
        if (r.point[2] - avg_z).abs() <= MEAN_H_TOL && r.normal[2] > 0.25 {
            valid_buf[valid_len] = r;
            hit_zs_buf[valid_len] = r.point[2];
            valid_len += 1;
            if valid_len == valid_buf.len() {
                break;
            }
        }
    }
    if valid_len == 0 {
        return Vec::new();
    }
    let valid_records = &valid_buf[..valid_len];
    let hit_zs = &hit_zs_buf[..valid_len];
    let rows_clamped = rows.clamp(4, MAX_SHADOW_ROWS as u32);
    let rows_usize = rows_clamped as usize;
    let decal_corners = [
        [corners[0].x, corners[0].y, corners[0].z],
        [corners[1].x, corners[1].y, corners[1].z],
        [corners[2].x, corners[2].y, corners[2].z],
        [corners[3].x, corners[3].y, corners[3].z],
    ];
    let mut dverts = [DecalVertex::default(); MAX_SHADOW_ROWS * SHADOW_COLS];
    let used_dverts = &mut dverts[..(rows_usize * SHADOW_COLS)];
    if !build_object_decal(
        decal_corners,
        rows_clamped,
        height_k,
        valid_records,
        hit_zs,
        &[],
        None,
        true,
        |x, y| {
            let plane_z = nearest_surface_record_z(x, y, valid_records);
            if let Some(t) = terrain
                && (TERRAIN_GRID_BOUNDS.origin_x..=TERRAIN_GRID_BOUNDS.max_x).contains(&x)
                && (TERRAIN_GRID_BOUNDS.origin_y..=TERRAIN_GRID_BOUNDS.max_y).contains(&y)
            {
                let h = f64::from(t.height_at(x, y));
                if h.is_finite() && (h - plane_z).abs() <= 1.2 {
                    return h;
                }
            }
            plane_z
        },
        used_dverts,
    ) {
        return Vec::new();
    }
    if used_dverts
        .iter()
        .any(|dv| !dv.pos[2].is_finite() || (dv.pos[2] - avg_z).abs() > MEAN_H_TOL + 1.5)
    {
        return Vec::new();
    }
    let base_alpha = shadow_alpha.clamp(0.20, 0.85);
    let col_feather = [0.55_f32, 0.84, 1.0, 1.0, 0.84, 0.55];
    let mut out = Vec::with_capacity((rows_usize - 1) * (SHADOW_COLS - 1) * 6);
    let to_gpu = |rx: usize, dv: &DecalVertex| {
        // Feather longitudinally by normalized `dv.v` (constant 20% penumbra across 4/8/16 rows)
        // so shadows never pop in brightness when switching LODs at 25 m / 60 m.
        let end_dist = dv.v.min(1.0 - dv.v);
        let row_feather = 0.55_f32 + 0.45_f32 * (end_dist / 0.20_f32).clamp(0.0, 1.0);
        let a = (base_alpha * col_feather[rx] * row_feather).clamp(0.0, 1.0);
        Vertex3D::from_f32_color(
            [dv.pos[0], dv.pos[1], dv.pos[2]],
            dv.normal,
            [1.0, 1.0, 1.0, a],
            [dv.u, dv.v],
            [dv.u, dv.v],
        )
    };
    for ry in 0..(rows_usize - 1) {
        for rx in 0..(SHADOW_COLS - 1) {
            let i00 = ry * SHADOW_COLS + rx;
            let i10 = i00 + 1;
            let i01 = i00 + SHADOW_COLS;
            let i11 = i01 + 1;
            out.push(to_gpu(rx, &used_dverts[i00]));
            out.push(to_gpu(rx + 1, &used_dverts[i10]));
            out.push(to_gpu(rx + 1, &used_dverts[i11]));
            out.push(to_gpu(rx, &used_dverts[i00]));
            out.push(to_gpu(rx + 1, &used_dverts[i11]));
            out.push(to_gpu(rx, &used_dverts[i01]));
        }
    }
    out
}

#[inline]
fn mul_mat4_col_major_vec4(m: &[f32; 16], v: [f32; 4]) -> [f32; 4] {
    [
        m[0] * v[0] + m[4] * v[1] + m[8] * v[2] + m[12] * v[3],
        m[1] * v[0] + m[5] * v[1] + m[9] * v[2] + m[13] * v[3],
        m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * v[3],
        m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] * v[3],
    ]
}

/// Projects a 3D world point through the exact column-major 4×4 D3D7/wgpu camera matrices
/// (`u.proj * (u.view * vec4(p, 1.0))`) into viewport pixels `(sx, sy)`.
pub(super) fn project_world_to_screen(
    view_4x4: &[f32; 16],
    proj_4x4: &[f32; 16],
    p: [f32; 3],
    vw: f32,
    vh: f32,
) -> Option<(f32, f32)> {
    project_world_to_screen_min_w(view_4x4, proj_4x4, p, vw, vh, 0.5)
}

pub(super) fn project_world_to_screen_min_w(
    view_4x4: &[f32; 16],
    proj_4x4: &[f32; 16],
    p: [f32; 3],
    vw: f32,
    vh: f32,
    min_w: f32,
) -> Option<(f32, f32)> {
    let view_pos = mul_mat4_col_major_vec4(view_4x4, [p[0], p[1], p[2], 1.0]);
    let clip = mul_mat4_col_major_vec4(proj_4x4, view_pos);
    // When `min_w < 1.0` (e.g. close cab side mirrors at 0.5..0.9 m < `near_z = 1.0`), `clip[3] > min_w`
    // guarantees the anchor is strictly in front of the eye without culling it at the near plane.
    let near_ok = if min_w >= 0.5 { clip[2] >= 0.0 } else { true };
    if !clip[3].is_finite() || clip[3] <= min_w || !near_ok || clip[2] > clip[3] {
        return None;
    }
    let ndc_x = clip[0] / clip[3];
    let ndc_y = clip[1] / clip[3];
    if ndc_x.abs() > 1.05 || ndc_y.abs() > 1.05 {
        return None;
    }
    let sx = (ndc_x * 0.5 + 0.5) * vw;
    let sy = (0.5 - ndc_y * 0.5) * vh;
    Some((sx, sy))
}

/// Projects a 3D world-space line segment `[a, b]` into screen coordinates `(x0, y0, x1, y1)`,
/// clipping cleanly in view space against near plane `z = 0.25` so segments crossing behind the
/// camera never invert or explode across the viewport.
pub(super) fn project_world_segment_clipped(
    view_4x4: &[f32; 16],
    proj_4x4: &[f32; 16],
    a: [f32; 3],
    b: [f32; 3],
    vw: f32,
    vh: f32,
) -> Option<(f32, f32, f32, f32)> {
    const NEAR_Z: f32 = 0.25;
    let mut va = mul_mat4_col_major_vec4(view_4x4, [a[0], a[1], a[2], 1.0]);
    let mut vb = mul_mat4_col_major_vec4(view_4x4, [b[0], b[1], b[2], 1.0]);
    if va[2] < NEAR_Z && vb[2] < NEAR_Z {
        return None;
    }
    if va[2] < NEAR_Z {
        let denom = vb[2] - va[2];
        if denom.abs() < 1e-6 {
            return None;
        }
        let t = (NEAR_Z - va[2]) / denom;
        va = [
            va[0] + (vb[0] - va[0]) * t,
            va[1] + (vb[1] - va[1]) * t,
            NEAR_Z,
            1.0,
        ];
    } else if vb[2] < NEAR_Z {
        let denom = va[2] - vb[2];
        if denom.abs() < 1e-6 {
            return None;
        }
        let t = (NEAR_Z - vb[2]) / denom;
        vb = [
            vb[0] + (va[0] - vb[0]) * t,
            vb[1] + (va[1] - vb[1]) * t,
            NEAR_Z,
            1.0,
        ];
    }
    let ca = mul_mat4_col_major_vec4(proj_4x4, va);
    let cb = mul_mat4_col_major_vec4(proj_4x4, vb);
    if !ca[3].is_finite() || !cb[3].is_finite() || ca[3] <= 1e-4 || cb[3] <= 1e-4 {
        return None;
    }
    let ax = ca[0] / ca[3];
    let ay = ca[1] / ca[3];
    let bx = cb[0] / cb[3];
    let by = cb[1] / cb[3];
    // Reject segments completely outside a generous screen margin to avoid huge offscreen lines.
    if (ax < -2.5 && bx < -2.5)
        || (ax > 2.5 && bx > 2.5)
        || (ay < -2.5 && by < -2.5)
        || (ay > 2.5 && by > 2.5)
    {
        return None;
    }
    Some((
        (ax * 0.5 + 0.5) * vw,
        (0.5 - ay * 0.5) * vh,
        (bx * 0.5 + 0.5) * vw,
        (0.5 - by * 0.5) * vh,
    ))
}
