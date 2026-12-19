// Dedicated 2D UI / HUD / sprite quad shader (28-byte Vertex2D, dual HDR/LDR pipelines).
// Shares @group(1) texture/sampler bind group layout with scene_3d.wgsl.

override TARGET_IS_HDR: bool = false;

struct Ui2DUniforms {
    viewport: vec4<f32>, // logical_w, logical_h, alpha_ref, pad
    flags: vec4<u32>,    // has_tex0, sharp_2d, alpha_test, tex_is_srgb
};

@group(0) @binding(0) var<uniform> u: Ui2DUniforms;
@group(1) @binding(0) var t_tex0: texture_2d<f32>;
@group(1) @binding(1) var s_tex0: sampler;
@group(1) @binding(2) var t_tex1: texture_2d<f32>;
@group(1) @binding(3) var s_tex1: sampler;

struct VsIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv_clamp: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) uv_clamp: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let vw = max(u.viewport.x, 1.0);
    let vh = max(u.viewport.y, 1.0);
    let ndc_x = (in.pos.x / vw) * 2.0 - 1.0;
    let ndc_y = 1.0 - (in.pos.y / vh) * 2.0;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 1.0, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    out.uv_clamp = in.uv_clamp;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Compute derivatives and sample texture in strictly uniform control flow before any discard.
    let tex_size = vec2<f32>(textureDimensions(t_tex0, 0));
    let p = in.uv * tex_size;
    let fw = clamp(fwidth(p), vec2<f32>(1e-5), vec2<f32>(1.0));

    var uv0 = in.uv;
    if (u.flags.y != 0u && u.flags.x != 0u) {
        let tx = p - vec2<f32>(0.5);
        let fl = floor(tx);
        let fr = fract(tx);
        let aa = clamp((fr - vec2<f32>(0.5)) / fw + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
        uv0 = clamp((fl + aa + vec2<f32>(0.5)) / tex_size, in.uv_clamp.xy, in.uv_clamp.zw);
    }

    let t0_raw = textureSample(t_tex0, s_tex0, uv0);

    var t0_rgb = vec3<f32>(1.0);
    var v_rgb = in.color.rgb;
    if (TARGET_IS_HDR) {
        if (u.flags.x != 0u) {
            t0_rgb = select(srgb_to_linear(t0_raw.rgb), t0_raw.rgb, u.flags.w != 0u);
        }
        v_rgb = srgb_to_linear(in.color.rgb);
    } else {
        if (u.flags.x != 0u) {
            t0_rgb = select(t0_raw.rgb, linear_to_srgb(t0_raw.rgb), u.flags.w != 0u);
        }
    }

    let t0_a = select(1.0, t0_raw.a, u.flags.x != 0u);
    let out_a = t0_a * in.color.a;
    if (u.flags.z != 0u && out_a <= u.viewport.z + (0.25 / 255.0)) {
        discard;
    }
    return vec4<f32>(t0_rgb * v_rgb, out_a);
}
