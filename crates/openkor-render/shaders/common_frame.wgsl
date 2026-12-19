// Shared Frame/View (@group(0)) and Object/Material (@group(2)) layouts for 3D passes.
// Strictly <= 2 read-only storage buffers per shader stage (Vulkan 1.1 mobile floor):
// - VERTEX stage:   1 SSBO (`objects` at @group(2) @binding(0))
// - FRAGMENT stage: 2 SSBOs (`lights` at @group(0) @binding(1), `cluster_data` at @group(0) @binding(2))

const SURFACE_IS_FOLIAGE: u32 = 512u; // 1 << 9
const SURFACE_IS_SKY: u32 = 1024u;    // 1 << 10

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
    hud_xform_x: vec4<f32>,         // offset 496 (src_anchor, scale, dst_anchor, pad)
    hud_xform_y: vec4<f32>,         // offset 512 (src_anchor, scale, dst_anchor, pad)
    frame_flags: vec4<u32>,         // offset 528 (frame_index, fog_enable, fog_mode, mode | (debug << 8))
    ground_ambient: vec4<f32>,      // offset 544 (linear ground/nadir ambient RGB, 1.0)
    hemi_up: vec4<f32>,             // offset 560 (world-up dir in active shading space)
    cluster_view_rect: vec4<f32>,   // offset 576 (clamped view x, y, w, h in HDR pixels)
    cluster_z_params: vec4<f32>,    // offset 592 (z_near, z_far, z_scale, z_bias)
    cluster_meta: vec4<u32>,        // offset 608 (cluster_base_word or forward_local_count, dir_off, dir_cnt, local_off)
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

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(2) var<storage, read> cluster_data: array<u32>;

@group(1) @binding(0) var t_tex0: texture_2d<f32>;
@group(1) @binding(1) var s_tex0: sampler;
@group(1) @binding(2) var t_tex1: texture_2d<f32>;
@group(1) @binding(3) var s_tex1: sampler;

@group(2) @binding(0) var<storage, read> objects: array<ObjectInstance>;
@group(2) @binding(1) var<uniform> mat: MaterialUniforms;
