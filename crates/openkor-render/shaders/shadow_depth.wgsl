// Depth-only Cascaded Shadow Map pass shader (sample_count = 1).
// Strictly <= 1 SSBO in VERTEX stage and 0 SSBOs in FRAGMENT stage (Vulkan 1.1 mobile floor).
// Fixed bind-group layout across both opaque and cutout pipelines:
// - @group(0): shadow_pass_bgl (dynamic ShadowPassUniforms, 80 bytes)
// - @group(1): shadow_obj_bgl  (1-entry read-only VERTEX SSBO `objects`, no dynamic offset)
// - @group(2): scene_tex_bgl   (reused Material Textures bind group, cutout fragment only)

struct ShadowPassUniforms {
    light_view_proj: mat4x4<f32>, // offset 0
    params: vec4<f32>,            // offset 64 (alpha_ref, clamp_near_in_vs, pad, pad)
};

struct ObjectInstance {
    world_matrix: mat4x4<f32>, // offset 0
    tint_rgba: vec4<f32>,      // offset 64
    obj_meta: vec4<u32>,       // offset 80
};

@group(0) @binding(0) var<uniform> shadow_pass: ShadowPassUniforms;
@group(1) @binding(0) var<storage, read> objects: array<ObjectInstance>;

@group(2) @binding(0) var t_tex0: texture_2d<f32>;
@group(2) @binding(1) var s_tex0: sampler;
@group(2) @binding(2) var t_tex1: texture_2d<f32>;
@group(2) @binding(3) var s_tex1: sampler;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(3) uv0: vec2<f32>,
};

struct VsOutCutout {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv0: vec2<f32>,
};

fn project_shadow_vertex(local_pos: vec3<f32>, inst_idx: u32) -> vec4<f32> {
    let world_pos = (objects[inst_idx].world_matrix * vec4<f32>(local_pos, 1.0)).xyz;
    var clip = shadow_pass.light_view_proj * vec4<f32>(world_pos, 1.0);
    if (shadow_pass.params.y > 0.5) {
        clip.z = max(clip.z, 0.0);
    }
    return clip;
}

@vertex
fn vs_opaque(
    @location(0) pos: vec3<f32>,
    @builtin(instance_index) inst_idx: u32,
) -> @builtin(position) vec4<f32> {
    return project_shadow_vertex(pos, inst_idx);
}

@vertex
fn vs_cutout(
    in: VsIn,
    @builtin(instance_index) inst_idx: u32,
) -> VsOutCutout {
    var out: VsOutCutout;
    out.clip_pos = project_shadow_vertex(in.pos, inst_idx);
    out.uv0 = in.uv0;
    return out;
}

@vertex
fn vs_clear(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    let x = select(-1.0, 3.0, vid == 1u);
    let y = select(-1.0, 3.0, vid == 2u);
    return vec4<f32>(x, y, 1.0, 1.0);
}

@fragment
fn fs_cutout(in: VsOutCutout) {
    let alpha = textureSample(t_tex0, s_tex0, in.uv0).a;
    if (alpha <= shadow_pass.params.x) {
        discard;
    }
}
