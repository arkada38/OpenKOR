#![forbid(unsafe_code)]

//! Pure-Rust, headless scene graph, cluster/room/portal hierarchy, transform
//! propagation, spatial collision/ray/sweep query engine, read-only
//! frustum/portal/LOD visibility traversal, dynamic cluster/room runtime, and
//! headless camera/effect/fader controllers for `OpenKOR`.
//!
//! Strictly Layer 2 in the crate DAG: depends only on `openkor-math`, `openkor-vfs`,
//! `openkor-formats`, and `openkor-terrain` (zero GPU, audio, windowing, UI, or FFI
//! dependencies).

pub mod camera;
pub mod draw_compile;
pub mod effects;
pub mod faders;
pub mod graph;
pub mod ids;
pub mod lighting;
pub mod material;
pub mod overrides;
pub mod runtime;
pub mod spatial;
pub mod transform;
pub mod visibility;

pub use camera::{
    CamAvoidState, CamNearContext, CamProbeResult, ChaseCamera, ChaseCameraInput,
    TracksideCameraPoint, TvCamera, TvCameraMode, cam_avoid_objects, cam_avoid_objects_with,
    compute_pyramid_fov, matrix_from_pose, trace_ray_pushout,
};
pub use draw_compile::{
    BackdropBandColor, BackdropFillBand, BackdropSliceCmd, BackdropStrip, CompiledSceneFrame,
    DrawCompileOptions, DustGlowParams, EffectDrawBinding, GlareEmitterDesc, SceneBatchGeometry,
    SceneDrawBatch, ScenePrimitive, SceneVertex3D, SkyPlacement, Sprite2DDrawCmd, StaticMeshKey,
    collect_cluster_static_mesh_keys, compile_procedural_tree_batch,
    compile_procedural_tree_batch_with_sway, compile_scene_draws, compile_scene_draws_with_lights,
    compile_scene_draws_with_overrides, compile_scene_draws_with_tree_sway,
    compile_static_mesh_into, compute_backdrop_strips, compute_sky_light_rgb,
    compute_sky_placement,
};
pub use effects::{
    EffectFadeMode, EffectHandle, EffectInstance, EffectKind, EffectPool, EffectQuad,
    EffectStepOutput, GlowConeMode, SwitchAnimator, TrailSpawnDesc, VehGlowCone, VehGlowTable,
};
pub use faders::{FaderEntry, FaderLight, FaderList, FaderManager, FaderSpawnDesc};
pub use graph::{
    PortalGeometry, SceneCluster, SceneError, SceneGraph, SceneMaterial, SceneNode, SceneNodeKind,
    ScenePolygon, SceneRoomDesc, SceneShape, WayPath,
};
pub use ids::{
    BoundingSphere, ClusterId, MaterialId, NodeId, PortalId, RoomId, exact_sphere_union,
    sphere_merge,
};
pub use lighting::{
    CompiledFogAmbient, MAX_ACTIVE_LIGHTS, SceneLightDesc, SceneLightType,
    build_d3d_camera_matrices, choose_top_lights, compile_fog_ambient, compile_scene_light,
    compile_scene_light_with_overrides, light_reaches_sphere, score_light_priority,
};
pub use material::{
    CompiledMaterialState, CompiledStageState, MaterialCaps, SceneAddressMode, SceneCompareFunc,
    SceneCullMode, SceneFilterMode, SceneStageOp, StageTextureSource, TextureSlotMeta,
    compile_material_state, compile_material_state_with_override,
    compile_material_state_with_overrides, eval_distance_alpha_byte, eval_layer_uv,
    project_point_xz, project_room_env_uv, resolve_quality_material,
};
pub use overrides::{
    EnvFogOverride, LayeredOverrides, LightOverride, MaterialOverride, SceneOverrides,
};
pub use runtime::{ClusterRefEdge, MatrixApplyMode};
pub use spatial::{
    Ht2TerrainHook, MAX_SHARP_POINTS, QueryFlags, SharpPointHit, SpatialHit, SpatialQuery,
    TerrainCollisionHook, TerrainHit, cast_ray_node, cast_ray_slot, face_ray_hit, near3,
    plane_order_hit, poly_sweep_edges, poly_sweep_hit, shape_sweep_hit, slot_segment_cast,
    volume_contains, wall_sweep_hit,
};
pub use transform::{
    DynamicPoseSlot, MatrixMode, node_world_matrix, node_world_matrix_interpolated,
    node_world_matrix_with_overrides, node_world_pos, node_world_pos_interpolated,
};
pub use visibility::{
    DeviceViewportProjection, DrawPacket, DrawPacketKind, FrustumClipFlags, LodConfig,
    LodSelection, MAX_SCOPED_PACKET_LIGHTS, PortalViewState, RoomEnvMap, ScopedFogAmbient,
    ScopedLightInstance, ShadowCasterFrame, ShadowCasterPacket, VisibilityCamera, VisibilityFrame,
    VisibleSoundSource, VisibleWeldingEmitter, clip_in_front, collect_cluster_lights_in_frustum,
    collect_shadow_casters_with_overrides, collect_shadow_casters_with_room_bounds,
    collect_subtree_shadow_casters_with_overrides, collect_visible, collect_visible_interpolated,
    collect_visible_interpolated_with_overrides, compute_conservative_room_caster_sphere,
    compute_room_caster_sphere, render_portal_view, select_lod_slot, select_lod_slot_for_shadow,
    select_volume_lod, sphere_intersects_ortho_planes, transform_bounding_sphere, view_sphere_clip,
};
