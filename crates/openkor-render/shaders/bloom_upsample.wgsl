// Energy-conserving 9-tap 3x3 tent HDR Bloom upsample (`mip k+1 -> mip k` via hardware additive blend).
// Deviation DEV-039: opt-in post-processing HDR bloom (off in Classic preset).
// Zero UBOs, zero SSBOs, zero storage textures.

@group(0) @binding(0) var t_src: texture_2d<f32>;
@group(0) @binding(1) var s_linear: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var uv = array<vec2<f32>, 3>(
        vec2<f32>(0.0,  1.0),
        vec2<f32>(2.0,  1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(pos[idx], 0.0, 1.0);
    out.uv = uv[idx];
    return out;
}

fn sample_clamped(uv: vec2<f32>) -> vec3<f32> {
    let raw = textureSample(t_src, s_linear, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0))).rgb;
    let finite_c = select(vec3<f32>(0.0), raw, raw == raw);
    return max(finite_c, vec3<f32>(0.0));
}

@fragment
fn fs_upsample(in: VsOut) -> @location(0) vec4<f32> {
    let src_dims = vec2<f32>(max(textureDimensions(t_src), vec2<u32>(1u)));
    let r = vec2<f32>(0.75) / src_dims;
    let uv = in.uv;

    // 4-tap bilinear tent (covers 3x3 source footprint via hardware bilinear filtering).
    let a = sample_clamped(uv + vec2<f32>(-r.x,  r.y));
    let b = sample_clamped(uv + vec2<f32>( r.x,  r.y));
    let c = sample_clamped(uv + vec2<f32>(-r.x, -r.y));
    let d = sample_clamped(uv + vec2<f32>( r.x, -r.y));

    let out_rgb = (a + b + c + d) * 0.25;
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), 1.0);
}
