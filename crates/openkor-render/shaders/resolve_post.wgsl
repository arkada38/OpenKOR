// Pass 9 HDR-to-LDR post-process resolve (`scene_hdr` + optional `bloom` -> `resolve_linear_shoulder`
// + sRGB OETF, optionally packing Rec.709 perceptual luma in `.a` for downstream 3D-only FXAA).
// Deviation DEV-039: opt-in Bloom & FXAA resolve integration.

struct ResolvePostUniforms {
    params: vec4<f32>, // x = bloom_intensity (0.0 when off), y = pad, z = pad, w = pad
    flags: vec4<u32>,  // x = write_luma_alpha (1 when targeting fxaa_src_ldr), y = debug_tile_count, z = packed_debug_views, w = pad
};

fn overexposure_color(hdr: vec3<f32>) -> vec3<f32> {
    let peak = max(hdr.r, max(hdr.g, hdr.b));
    if (peak <= 1.0) {
        let base_srgb = linear_to_srgb(hdr);
        let lum = dot(base_srgb, vec3<f32>(0.299, 0.587, 0.114));
        return vec3<f32>(lum * 0.72);
    }
    if (peak <= 2.0) {
        return vec3<f32>(1.00, 0.92, 0.15);
    }
    if (peak <= 4.0) {
        return vec3<f32>(1.00, 0.48, 0.08);
    }
    if (peak <= 8.0) {
        return vec3<f32>(0.95, 0.12, 0.12);
    }
    return vec3<f32>(0.85, 0.15, 0.95);
}

@group(0) @binding(0) var<uniform> u: ResolvePostUniforms;
@group(1) @binding(0) var t_scene_hdr: texture_2d<f32>;
@group(1) @binding(1) var t_bloom: texture_2d<f32>;
@group(1) @binding(2) var s_linear: sampler;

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

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var hdr = max(textureSample(t_scene_hdr, s_linear, in.uv).rgb, vec3<f32>(0.0));
    if (u.params.x > 0.0) {
        let bloom_raw = textureSample(t_bloom, s_linear, in.uv).rgb;
        let bloom_clean = select(vec3<f32>(0.0), max(bloom_raw, vec3<f32>(0.0)), bloom_raw == bloom_raw);
        hdr = hdr + bloom_clean * u.params.x;
    }
    let tile_view = resolve_debug_tile_view(vec4<u32>(u.flags.y, u.flags.z, 0u, 0u), 0u, in.uv);
    let srgb = select(
        linear_to_srgb(resolve_linear_shoulder(hdr)),
        overexposure_color(hdr),
        tile_view == 10u,
    );
    let luma = dot(srgb, vec3<f32>(0.299, 0.587, 0.114));
    let alpha = select(1.0, luma, u.flags.x != 0u);
    return vec4<f32>(srgb, alpha);
}
