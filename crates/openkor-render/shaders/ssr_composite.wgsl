// Pass 6b SSR bilateral composite & hazard-free F11 Normals / SSRConfidence debug shader.
// NEVER binds `t_scene_hdr` while targeting `scene_hdr` (zero read-write hazard).
// Pipeline hardware ROP blend:
//   color: One * src + SrcAlpha * dst   (Add)
//   alpha: Zero * src + One * dst       (Add)
// - Normal SSR (`debug == 0 || 4`): outputs `vec4(refl_rgb, 1.0)` on wet pixels (exact additive),
//   `vec4(0, 0, 0, 1)` on matte/sky (exact no-op, zero curb/tire bleed).
// - Pass-5 debug views (`1, 2, 3, 5, 6`): outputs `vec4(0, 0, 0, 1)` (exact no-op).
// - `Normals` (`7`): `vec4(N * 0.5 + 0.5, 0.0)` on geometry (exact replace), `vec4(0,0,0,1)` on sky.
// - `SSRConfidence` (`8`): `vec4(heat * 0.78, 0.22)` on wet pixels, `vec4(0.03,0.05,0.12, 0.22)` else.

struct SsrUniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,
    cam_world_pos: vec4<f32>,
    frame_meta: vec4<f32>,
    ssr_params: vec4<f32>,
    ssr_flags: vec4<u32>,
    fog_params: vec4<f32>,
    debug_tiles: vec4<u32>,
};

@group(0) @binding(0) var<uniform> u: SsrUniforms;
@group(0) @binding(1) var t_ssr_curr: texture_2d<f32>;
@group(0) @binding(2) var t_normal_rough: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    return vec4<f32>(pos[idx], 0.0, 1.0);
}

fn sample_ssr_bilateral(full_xy: vec2<i32>, center_rough: f32) -> vec4<f32> {
    let ssr_max = vec2<i32>(max(i32(u.ssr_params.z) - 1, 0), max(i32(u.ssr_params.w) - 1, 0));
    let full_max = vec2<i32>(max(i32(u.ssr_params.x) - 1, 0), max(i32(u.ssr_params.y) - 1, 0));
    if (u.ssr_flags.x <= 1u) {
        return textureLoad(t_ssr_curr, clamp(full_xy, vec2<i32>(0), ssr_max), 0);
    }

    // 4-tap validity-weighted bilateral upsample for scaled SSR (`div >= 2`: filters out matte
    // neighbors so dark halos never bleed around tires, curbs, or road edges).
    let div_i = max(i32(u.ssr_flags.x), 1);
    let f = vec2<f32>(full_xy) / f32(div_i);
    let h0 = vec2<i32>(floor(f));
    let frac = f - vec2<f32>(h0);

    var offsets = array<vec2<i32>, 4>(
        vec2<i32>(0, 0),
        vec2<i32>(1, 0),
        vec2<i32>(0, 1),
        vec2<i32>(1, 1),
    );
    var b_weights = array<f32, 4>(
        (1.0 - frac.x) * (1.0 - frac.y),
        frac.x * (1.0 - frac.y),
        (1.0 - frac.x) * frac.y,
        frac.x * frac.y,
    );

    var sum = vec4<f32>(0.0);
    var w_sum = 0.0;
    for (var k = 0u; k < 4u; k = k + 1u) {
        let bw = b_weights[k];
        if (bw <= 0.0) {
            continue;
        }
        let th = clamp(h0 + offsets[k], vec2<i32>(0), ssr_max);
        let tf = clamp(th * div_i, vec2<i32>(0), full_max);
        let tap_nr = textureLoad(t_normal_rough, tf, 0);
        if (tap_nr.w > 0.0 && tap_nr.z <= SSR_MAX_ROUGHNESS) {
            let rough_w = exp(-abs(tap_nr.z - center_rough) * 10.0);
            let w = bw * rough_w;
            sum = sum + textureLoad(t_ssr_curr, th, 0) * w;
            w_sum = w_sum + w;
        }
    }
    if (w_sum > 1e-4) {
        return sum / w_sum;
    }
    return textureLoad(t_ssr_curr, clamp(h0, vec2<i32>(0), ssr_max), 0);
}

fn ssr_confidence_heatmap(conf: f32) -> vec3<f32> {
    let c = clamp(conf, 0.0, 1.0);
    let c_low = vec3<f32>(0.05, 0.25, 0.90);
    let c_mid = vec3<f32>(0.10, 0.85, 0.35);
    let c_hi = vec3<f32>(1.00, 0.80, 0.10);
    if (c < 0.5) {
        return mix(c_low, c_mid, c * 2.0);
    }
    return mix(c_mid, c_hi, (c - 0.5) * 2.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let full_max = vec2<i32>(max(i32(u.ssr_params.x) - 1, 0), max(i32(u.ssr_params.y) - 1, 0));
    let full_xy = clamp(vec2<i32>(pos.xy), vec2<i32>(0), full_max);
    let full_uv = (vec2<f32>(full_xy) + vec2<f32>(0.5)) / max(u.ssr_params.xy, vec2<f32>(1.0));
    let debug_view = resolve_debug_tile_view(u.debug_tiles, u.ssr_flags.z, full_uv);

    // Pass-5 debug views (LightClusterHeatmap, LinearDepth, ShadowCascades, PuddleMask, Roughness,
    // AmbientOcclusion): discard to avoid unnecessary Rgba16Float ROP read-modify-write bandwidth.
    // Overexposure (`10u`) and empty 4th tile (`0u`) preserve full wet-road SSR compositing.
    if (
        debug_view != 0u
            && debug_view != 4u
            && debug_view != 7u
            && debug_view != 8u
            && debug_view != 10u
    ) {
        discard;
    }

    let nr = textureLoad(t_normal_rough, full_xy, 0);

    if (debug_view == 7u) {
        // Normals debug view: exact replace on geometry (`nr.w > 0`), preserve sky (`nr.w == 0`).
        if (nr.w <= 0.0) {
            discard;
        }
        let n = oct_decode(nr.xy * 2.0 - vec2<f32>(1.0));
        return vec4<f32>(n * 0.5 + vec3<f32>(0.5), 0.0);
    }

    if (debug_view == 8u) {
        // SSRConfidence heatmap blended directly over dimmed scene luminance (0.22 * dst).
        if (nr.w <= 0.0 || nr.z > SSR_MAX_ROUGHNESS) {
            return vec4<f32>(0.03, 0.05, 0.12, 0.22);
        }
        let ssr = sample_ssr_bilateral(full_xy, nr.z);
        let heat = ssr_confidence_heatmap(ssr.a);
        return vec4<f32>(heat * 0.78, 0.22);
    }

    // Normal SSR (Off / ShadowAtlas): discard dry/matte/sky pixels to skip Rgba16Float ROP traffic.
    if (nr.w <= 0.0 || nr.z > SSR_MAX_ROUGHNESS) {
        discard;
    }
    let ssr = sample_ssr_bilateral(full_xy, nr.z);
    return vec4<f32>(max(ssr.rgb, vec3<f32>(0.0)), 1.0);
}
