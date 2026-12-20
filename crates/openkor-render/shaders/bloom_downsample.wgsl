// Energy-conserving 13-tap box-tent HDR Bloom downsample (Jimenez / COD:AW dual-filtering).
// Deviation DEV-039: opt-in post-processing HDR bloom (off in Classic preset).
// Zero UBOs, zero SSBOs, zero storage textures (`textureDimensions` drives exact texel steps).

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

fn sanitize_hdr(c: vec3<f32>) -> vec3<f32> {
    let finite_c = select(vec3<f32>(0.0), c, c == c);
    return clamp(finite_c, vec3<f32>(0.0), vec3<f32>(32.0));
}

fn hdr_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn karis_weight(c: vec3<f32>) -> f32 {
    return 1.0 / (1.0 + hdr_luma(c));
}

fn soft_threshold(c: vec3<f32>) -> vec3<f32> {
    let threshold = 1.05;
    let knee = 0.50;
    let br = max(c.r, max(c.g, c.b));
    let soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    let soft_term = (soft * soft) / (4.0 * knee + 1e-5);
    let contrib = max(soft_term, br - threshold) / max(br, 1e-5);
    return c * max(contrib, 0.0);
}

fn sample_clamped(uv: vec2<f32>) -> vec3<f32> {
    return sanitize_hdr(textureSample(t_src, s_linear, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0))).rgb);
}

// Level 0 (`scene_hdr -> bloom mip 0`): 5-tap Karis-weighted bilinear box + soft-knee threshold.
// Hardware bilinear filtering at `(±1 px, ±1 px)` covers the full 4x4 neighborhood in 5 fetches
// (2.6x less `Rgba16Float` DRAM bandwidth than 13-tap at Retina/4K while preserving Karis stability).
@fragment
fn fs_downsample_first(in: VsOut) -> @location(0) vec4<f32> {
    let src_dims = vec2<f32>(max(textureDimensions(t_src), vec2<u32>(1u)));
    let px = vec2<f32>(1.0) / src_dims;
    let uv = in.uv;

    let g0 = soft_threshold(sample_clamped(uv));
    let g1 = soft_threshold(sample_clamped(uv + vec2<f32>(-px.x,  px.y)));
    let g2 = soft_threshold(sample_clamped(uv + vec2<f32>( px.x,  px.y)));
    let g3 = soft_threshold(sample_clamped(uv + vec2<f32>(-px.x, -px.y)));
    let g4 = soft_threshold(sample_clamped(uv + vec2<f32>( px.x, -px.y)));

    let w0 = karis_weight(g0) * 0.50;
    let w1 = karis_weight(g1) * 0.125;
    let w2 = karis_weight(g2) * 0.125;
    let w3 = karis_weight(g3) * 0.125;
    let w4 = karis_weight(g4) * 0.125;
    let w_sum = max(w0 + w1 + w2 + w3 + w4, 1e-5);
    let out_rgb = (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / w_sum;
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), 1.0);
}

// Levels `1..mips-1` (`bloom mip k-1 -> bloom mip k`): energy-conserving 5-tap bilinear box.
@fragment
fn fs_downsample_mip(in: VsOut) -> @location(0) vec4<f32> {
    let src_dims = vec2<f32>(max(textureDimensions(t_src), vec2<u32>(1u)));
    let px = vec2<f32>(1.0) / src_dims;
    let uv = in.uv;

    let c = sample_clamped(uv);
    let tl = sample_clamped(uv + vec2<f32>(-px.x,  px.y));
    let tr = sample_clamped(uv + vec2<f32>( px.x,  px.y));
    let bl = sample_clamped(uv + vec2<f32>(-px.x, -px.y));
    let br = sample_clamped(uv + vec2<f32>( px.x, -px.y));

    let out_rgb = c * 0.50 + (tl + tr + bl + br) * 0.125;
    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), 1.0);
}
