#![forbid(unsafe_code)]
//! Pure-Rust `wgpu` + WGSL renderer for Hard Truck 2 (`OpenKOR`).
//!
//! Replaces the transitional OpenGL 3.3 Core backend with a portable, zero-UB GPU
//! renderer supporting Windows (DX12/Vulkan/WARP), Linux (Vulkan/Lavapipe),
//! macOS (Metal), and Android (Vulkan + surface suspend/resume).

mod block_on;
mod dev_menu_font8x16;
pub mod engine;
pub mod env_probe;
pub mod formats_upload;
pub mod math;
pub mod pixels;
pub mod scene_submit;
pub mod semantic_material;
pub mod shaders;
pub mod shadows;
pub mod spot_shadows;
pub mod types;
pub mod ui_renderer;
pub mod world_emitters;

pub use engine::{MAX_PROFILED_PASSES, PassTimingSample, RenderEngine};
pub use env_probe::{
    ENV_PROBE_FACE_COUNT, ENV_PROBE_FAR_Z, ENV_PROBE_MAX_ROOM_DIST_M, ENV_PROBE_MIN_CLUTTER_DIST_M,
    ENV_PROBE_NEAR_Z, ENV_PROBE_STILLNESS_JUMP, ENV_PROBE_TELEPORT_DIST_M, EnvProbeCache,
    EnvProbeFaceTask, EnvProbeFramePlan, build_env_probe_face_camera, env_probe_face_basis,
};
pub use formats_upload::{
    BackdropTexture, MaskTexture, SceneAssetBank, upload_fon_atlas, upload_msk,
    upload_msk_with_space, upload_sft_atlas, upload_txr, upload_txr_with_space,
};
pub use scene_submit::{
    FrameRenderParams, SceneSubmitStats, SceneSubmitter, SubmitPassMask,
    build_light_aligned_view_state, build_mirror_camera, build_perspective_proj,
    find_best_rooms_for_point, map_scene_light, mat3x4_to_col_major_4x4, room_geometry_bounds,
    shadow_casters_to_visibility_frame,
};
pub use semantic_material::{
    MaterialOverrideRule, MaterialOverrides, SemanticMaterial, SurfaceClass, SurfaceFlags,
    is_retail_decal_name,
};
pub use shadows::{
    BuiltCascade, CsmCameraBasis, CsmCascadeCache, CsmCascadeTask, CsmFramePlan, CsmPlanInput,
    CsmShadowUniforms, MAX_CSM_CASCADES, build_texel_snapped_cascade, compute_csm_strength,
    compute_csm_strength_for_light, compute_practical_splits, extract_ortho_frustum_planes,
    light_horizontal_right, light_view_basis,
};
pub use spot_shadows::{
    MAX_SPOT_SHADOWS, SPOT_BASE_TILE_RES, SPOT_HYSTERESIS_MULTIPLIER, SPOT_MOVER_SPHERE_PADDING,
    SPOT_RECEIVER_DEPTH_BIAS_NDC, SPOT_SHADOW_FADE_SECS, SpotAtlasLayout, SpotDynamicMover,
    SpotShadowAtlasCache, SpotShadowCandidate, SpotShadowFramePlan, SpotShadowKey,
    SpotShadowSlotUniform, SpotShadowTileTask, SpotShadowUniforms, build_spot_shadow_matrix,
    build_static_spot_shadow_candidate, build_vehicle_headlight_shadow_candidate,
    compute_spot_atlas_layout, frustum_intersects_aabb, frustum_intersects_sphere,
};
pub use types::*;
pub use ui_renderer::UiRenderer;
pub use wgpu;
pub use world_emitters::{
    CabDashboardParts, ChasePanelParts, ClusteredVehicleLight, CompiledWorldVehicle,
    DiscoveredVehicleModel, EffectsQualityTable, MarineRenderer, PrecipitationLiveInput,
    PrecipitationVisuals, SEA_BASE_Z, SEA_MAX_X, SEA_MAX_Y, SEA_MIN_X, SEA_MIN_Y,
    TERRAIN_GRID_BOUNDS, TERRAIN_SPLIT_HEIGHT, TerrainRenderer, VehicleCarParts,
    VehicleInstancePose, VehicleLampGeometry, VehicleLightRole, VehicleVisuals, WeatherFrameOutput,
    WeatherGraphBackup, WeatherLiveParams, WeatherPreset, WeatherVisuals, WindParticlesLiveInput,
    WindParticlesVisuals, WorldEmitterCamera, WorldVehicleRenderDesc, append_tree_shadow_quad,
    build_storm_lightning_directional_light, compute_chase_panel_local_offset,
    compute_hemisphere_ambient, compute_odometer_digits, project_vehicle_shadow_quad,
    resolve_cab_dashboard_parts, resolve_chase_panel_parts, retail_cab_daylight_scale,
    retail_tree_shadow_spec, rgb_to_hsl_mod,
};

/// Serializes offscreen `wgpu` device creation across library unit tests so drivers that dislike
/// concurrent Vulkan device init (e.g. Qualcomm Adreno) never flake under `cargo test`.
#[cfg(test)]
pub(crate) static LIB_GPU_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
