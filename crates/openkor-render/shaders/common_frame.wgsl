// Shared Frame/View (@group(0)) and Object/Material (@group(2)) layouts for 3D passes.
// Strictly <= 2 read-only storage buffers per shader stage (Vulkan 1.1 mobile floor):
// - VERTEX stage:   1 SSBO (`objects` at @group(2) @binding(0))
// - FRAGMENT stage: 2 SSBOs (`lights` at @group(0) @binding(1), `cluster_data` at @group(0) @binding(2))

const SURFACE_DOUBLE_SIDED: u32 = 4u;     // 1 << 2
const SURFACE_RECEIVES_SHADOW: u32 = 16u; // 1 << 4
const SURFACE_WET_SURFACE: u32 = 32u;     // 1 << 5
const SURFACE_REFLECTIVE: u32 = 64u;      // 1 << 6
const SURFACE_EMISSIVE: u32 = 128u;       // 1 << 7
const SURFACE_REFRACTIVE_GLASS: u32 = 256u; // 1 << 8
const SURFACE_IS_FOLIAGE: u32 = 512u;     // 1 << 9
const SURFACE_IS_SKY: u32 = 1024u;        // 1 << 10
const SURFACE_IS_WATER: u32 = 2048u;      // 1 << 11
const SURFACE_SRGB_ALPHA_BLEND: u32 = 4096u; // 1 << 12
const SURFACE_CLASS_CAR_PAINT: u32 = 4u;
const POST_FLAG_AO_ACTIVE: u32 = 1u;
const POST_FLAG_BLOOM_ACTIVE: u32 = 2u;
const POST_FLAG_ATMOS_FOG: u32 = 4u;

const CLUSTER_DIM_X: u32 = 16u;
const CLUSTER_DIM_Y: u32 = 8u;
const CLUSTER_DIM_Z: u32 = 24u;
const CLUSTER_STRIDE_WORDS: u32 = 64u;
const CLUSTER_MAX_LIGHTS: u32 = 63u;

struct FrameUniforms {
    view: mat4x4<f32>,              // offset 0
    proj: mat4x4<f32>,              // offset 64 (Reversed-Z)
    view_proj: mat4x4<f32>,         // offset 128
    prev_view_proj: mat4x4<f32>,    // offset 192
    tex_mat0: mat4x4<f32>,          // offset 256
    tex_mat1: mat4x4<f32>,          // offset 320
    cam_world_pos: vec4<f32>,       // offset 384
    viewport: vec4<f32>,            // offset 400 (logical x, y, w, h)
    vp_remap: vec4<f32>,            // offset 416 (sx, sy, ox, oy)
    fog_color: vec4<f32>,           // offset 432 (linear RGB, 1.0)
    fog_params: vec4<f32>,          // offset 448 (start, end, density, pad)
    ambient_color: vec4<f32>,       // offset 464 (linear sky/global ambient RGB, 1.0)
    frame_meta: vec4<f32>,          // offset 480 (time, wetness, exposure, pad)
    hud_xform_x: vec4<f32>,         // offset 496 (src_anchor, scale, dst_anchor, inv_hdr_w)
    hud_xform_y: vec4<f32>,         // offset 512 (src_anchor, scale, dst_anchor, inv_hdr_h)
    frame_flags: vec4<u32>,         // offset 528 (frame_index, fog_enable, fog_mode, mode | (debug << 8) | (refl << 16) | (post << 24))
    ground_ambient: vec4<f32>,      // offset 544 (linear ground/nadir ambient RGB, 1.0)
    hemi_up: vec4<f32>,             // offset 560 (world-up dir in active shading space)
    cluster_view_rect: vec4<f32>,   // offset 576 (clamped view x, y, w, h in HDR pixels)
    cluster_z_params: vec4<f32>,    // offset 592 (z_near, z_far, z_scale, z_bias)
    cluster_meta: vec4<u32>,        // offset 608 (cluster_base_word or forward_local_count, dir_off, dir_cnt, local_off)
    debug_tiles: vec4<u32>,         // offset 624 (tile_count, packed_views, flags (bit0=ssr_only), pad)
};

struct ObjectInstance {
    world_matrix: mat4x4<f32>, // offset 0
    tint_rgba: vec4<f32>,      // offset 64 (linear RGB, linear A)
    obj_meta: vec4<u32>,       // offset 80 (light_offset, light_count, object_flags, pad)
};

struct MaterialUniforms {
    mat_diffuse: vec4<f32>,        // offset 0 (linear RGB, A)
    mat_ambient: vec4<f32>,        // offset 16 (linear RGB, A)
    mat_emissive: vec4<f32>,       // offset 32 (linear RGB, A)
    tex_factor: vec4<f32>,         // offset 48 (linear RGB, A)
    stage1_planar_refl: vec4<f32>, // offset 64 (scale_x, scale_y, active, alpha_ref)
    pbr_params: vec4<f32>,         // offset 80 (roughness, metallic, clearcoat, emissive_gain)
    stage0_op: vec4<u32>,          // offset 96 (color_op, color_args, alpha_op, alpha_args)
    stage1_op: vec4<u32>,          // offset 112 (color_op, color_args, alpha_op, alpha_args)
    flags0: vec4<u32>,             // offset 128 (is_rhw, has_diffuse, lighting, color_vertex)
    flags1: vec4<u32>,             // offset 144 (mat_src_packed, tex_trans_packed, tci0, tci1)
    flags2: vec4<u32>,             // offset 160 (has_tex0, has_tex1, alpha_test_func_packed, surface_flags)
};

struct ShadowUniforms {
    light_view_proj: array<mat4x4<f32>, 4>, // offset 0   (256 bytes)
    cascade_texel_size: vec4<f32>,          // offset 256 (16 bytes)
    shadow_cam_pos: vec4<f32>,              // offset 272 (16 bytes: xyz = main_cam_world_pos, w = fade_start)
    shadow_params: vec4<f32>,               // offset 288 (16 bytes: strength, fade_end, normal_bias_scale, foliage_bias_scale)
    shadow_meta: vec4<u32>,                 // offset 304 (16 bytes: cascade_count, filter_mode, csm_enabled, pad)
    sun_dir: vec4<f32>,                     // offset 320 (16 bytes: normalized light-to-ground direction xyz, z <= 0)
}; // 336 bytes total

struct SpotShadowSlot {
    light_view_proj: mat4x4<f32>, // offset 0  (64 bytes)
    uv_rect: vec4<f32>,           // offset 64 (16 bytes: u_min, v_min, u_scale, v_scale)
    bias_params: vec4<f32>,       // offset 80 (16 bytes: texel_world_per_m, depth_bias_ndc, filter_radius_texels, inv_tile_res)
}; // 96 bytes/slot

struct SpotShadowUniforms {
    slots: array<SpotShadowSlot, 16>, // offset 0    (1536 bytes)
    spot_meta: vec4<u32>,             // offset 1536 (16 bytes: active_slot_mask, filter_mode, atlas_enabled, grid_cols | (grid_rows << 8))
}; // 1552 bytes total

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(2) var<storage, read> cluster_data: array<u32>;
@group(0) @binding(3) var<uniform> shadow: ShadowUniforms;
@group(0) @binding(4) var t_csm_shadow: texture_depth_2d_array;
@group(0) @binding(5) var s_shadow_cmp: sampler_comparison;
@group(0) @binding(6) var t_spot_shadow_atlas: texture_depth_2d;
@group(0) @binding(7) var<uniform> spot_shadow: SpotShadowUniforms;
@group(0) @binding(8) var t_env_cubemap: texture_cube<f32>;
@group(0) @binding(9) var s_env_linear: sampler;
@group(0) @binding(10) var t_ao: texture_2d<f32>;

@group(1) @binding(0) var t_tex0: texture_2d<f32>;
@group(1) @binding(1) var s_tex0: sampler;
@group(1) @binding(2) var t_tex1: texture_2d<f32>;
@group(1) @binding(3) var s_tex1: sampler;
@group(1) @binding(4) var t_pbr_normal: texture_2d<f32>;
@group(1) @binding(5) var t_pbr_rm: texture_2d<f32>;
@group(1) @binding(6) var t_pbr_emissive: texture_2d<f32>;

@group(2) @binding(0) var<storage, read> objects: array<ObjectInstance>;
@group(2) @binding(1) var<uniform> mat: MaterialUniforms;
