// Fullscreen-triangle resolve/blit shader:
// - HDR -> LDR ResolveLinear (k = 0.95) + sRGB OETF (flags.y == 2u)
// - HDR -> sRGB texture ResolveLinear linear output (flags.y == 3u)
// - LDR -> sRGB swapchain linearization (flags.y == 1u)
// - LDR -> LDR identity / readback downsample (flags.y == 0u)
// - Retail Dial_Update windscreen refraction (flags.z == 1u: Rgba8Unorm, 2u: Rgba8UnormSrgb)
// - Unclamped HDR MSAA seed passthrough (flags.w != 0u)

struct BlitUniforms {
    uv_rect: vec4<f32>,
    flags: vec4<u32>, // x = force_opaque_alpha, y = color_mode, z = glass_refract_mode, w = preserve_hdr
};

@group(0) @binding(0) var<uniform> u: BlitUniforms;
@group(1) @binding(0) var t_src: texture_2d<f32>;
@group(1) @binding(1) var s_src: sampler;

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
    var base_uv = array<vec2<f32>, 3>(
        vec2<f32>(0.0,  1.0),
        vec2<f32>(2.0,  1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(pos[idx], 0.0, 1.0);
    out.uv = mix(u.uv_rect.xy, u.uv_rect.zw, base_uv[idx]);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if (u.flags.z != 0u) {
        let rect_sz = max(u.uv_rect.zw - u.uv_rect.xy, vec2<f32>(1e-4));
        let g = floor(in.pos.xy);
        let w1 = sin(g.x * 1.73 + 0.4) * 0.55 + cos(g.x * 3.11 + 1.1) * 0.45;
        let w2 = sin(g.y * 1.91 + 0.9) * 0.55 + cos(g.y * 2.87 + 2.3) * 0.45;
        let du = (w1 + w2) * 0.045 * rect_sz.x;
        let dv = (w1 - w2) * 0.032 * rect_sz.y;
        let margin = 0.005 * rect_sz;
        let lo = u.uv_rect.xy + margin;
        let hi = u.uv_rect.zw - margin;
        let c_uv = clamp(in.uv + vec2<f32>(du, dv), lo, hi);
        let refr = max(textureSample(t_src, s_src, c_uv).rgb, vec3<f32>(0.0));
        let lens = 1.0 + (w1 * w2) * 0.22;
        let wet_tint_lin = srgb_to_linear(vec3<f32>(0.80, 0.86, 0.92));
        let wet_lin = mix(refr * lens, wet_tint_lin, 0.16);
        let mapped = resolve_linear_shoulder(wet_lin);
        // z == 2u targets Rgba8UnormSrgb (hardware sRGB encode); z == 1u targets Rgba8Unorm (explicit OETF).
        let out_rgb = select(linear_to_srgb(mapped), mapped, u.flags.z == 2u);
        return vec4<f32>(out_rgb, 1.0);
    }

    if (u.flags.w == 2u) {
        // 4-tap 4×4 bilinear tent downsample for EnvProbe Rgba16Float mip generation (zero storage textures).
        let src_dims = vec2<f32>(max(textureDimensions(t_src), vec2<u32>(1u)));
        let px = vec2<f32>(1.0) / src_dims;
        let s0 = textureSample(t_src, s_src, clamp(in.uv + vec2<f32>(-px.x, -px.y), vec2<f32>(0.0), vec2<f32>(1.0)));
        let s1 = textureSample(t_src, s_src, clamp(in.uv + vec2<f32>( px.x, -px.y), vec2<f32>(0.0), vec2<f32>(1.0)));
        let s2 = textureSample(t_src, s_src, clamp(in.uv + vec2<f32>(-px.x,  px.y), vec2<f32>(0.0), vec2<f32>(1.0)));
        let s3 = textureSample(t_src, s_src, clamp(in.uv + vec2<f32>( px.x,  px.y), vec2<f32>(0.0), vec2<f32>(1.0)));
        return vec4<f32>(max((s0.rgb + s1.rgb + s2.rgb + s3.rgb) * 0.25, vec3<f32>(0.0)), 1.0);
    }

    let texel = textureSample(t_src, s_src, in.uv);
    if (u.flags.w != 0u) {
        return texel;
    }

    var rgb = texel.rgb;
    if (u.flags.y == 2u) {
        rgb = linear_to_srgb(resolve_linear_shoulder(rgb));
    } else if (u.flags.y == 3u) {
        rgb = resolve_linear_shoulder(rgb);
    } else if (u.flags.y == 1u) {
        rgb = srgb_to_linear(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)));
    } else {
        rgb = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    }

    let raw_a = clamp(texel.a, 0.0, 1.0);
    let a = select(raw_a, 1.0, u.flags.x != 0u);
    return vec4<f32>(rgb, a);
}
