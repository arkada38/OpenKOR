// Optional Desktop Screen-Space Reflections (SSR) raymarch pass (`High` Half-Res / `Ultra` Full-Res).
// - Zero SSBOs and zero storage textures.
// - Reads `t_depth_1x` and `t_normal_rough` strictly via `textureLoad` at exact `full_coord = px * div`.
// - Reconstructs world position from exact full-res pixel center via CPU f64 `inv_view_proj`.
// - Linear + 4-step binary-refinement raymarch in view space with linear Reversed-Z thickness,
//   seamless Phase 5.1 EnvProbe cubemap fallback, and rough-asphalt ping-pong temporal stabilization.

struct SsrUniforms {
    view: mat4x4<f32>,           // offset 0
    proj: mat4x4<f32>,           // offset 64  (Reversed-Z)
    inv_proj: mat4x4<f32>,       // offset 128 (CPU f64 inverse of proj)
    inv_view_proj: mat4x4<f32>,  // offset 192 (CPU f64 inverse of proj * view)
    prev_view_proj: mat4x4<f32>, // offset 256 (previous frame Reversed-Z view_proj)
    cam_world_pos: vec4<f32>,    // offset 320 (xyz = cam_world_pos, w = env_mip_max)
    frame_meta: vec4<f32>,       // offset 336 (time_secs, wetness, rain_intensity, history_valid)
    ssr_params: vec4<f32>,       // offset 352 (full_w, full_h, ssr_w, ssr_h)
    ssr_flags: vec4<u32>,        // offset 368 (scale_divisor, max_steps, debug_view_id, frame_index)
    fog_params: vec4<f32>,       // offset 384 (fog_start, fog_end, fog_density, fog_mode: 0=off,1=exp,2=exp2,3=linear)
};

@group(0) @binding(0) var<uniform> u: SsrUniforms;
@group(0) @binding(1) var t_scene_hdr: texture_2d<f32>;
@group(0) @binding(2) var t_depth_1x: texture_depth_2d;
@group(0) @binding(3) var t_normal_rough: texture_2d<f32>;
@group(0) @binding(4) var t_env_cubemap: texture_cube<f32>;
@group(0) @binding(5) var t_ssr_prev: texture_2d<f32>;
@group(0) @binding(6) var s_linear: sampler;

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    return vec4<f32>(pos[idx], 0.0, 1.0);
}

fn bayer4x4(p: vec2<i32>) -> f32 {
    let x = u32(p.x) & 3u;
    let y = u32(p.y) & 3u;
    let idx = y * 4u + x;
    var tbl = array<f32, 16>(
         0.0,  8.0,  2.0, 10.0,
        12.0,  4.0, 14.0,  6.0,
         3.0, 11.0,  1.0,  9.0,
        15.0,  7.0, 13.0,  5.0,
    );
    return (tbl[idx] + 0.5) * (1.0 / 16.0);
}

fn linear_view_z(ndc_z: f32) -> f32 {
    let v = u.inv_proj * vec4<f32>(0.0, 0.0, ndc_z, 1.0);
    let denom = select(1e-6, v.w, abs(v.w) > 1e-6);
    return v.z / denom;
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let px = vec2<i32>(pos.xy);
    let div = max(i32(u.ssr_flags.x), 1);
    let full_dims_i = vec2<i32>(max(i32(u.ssr_params.x), 1), max(i32(u.ssr_params.y), 1));
    let full_coord = min(px * div, full_dims_i - vec2<i32>(1));

    let depth = textureLoad(t_depth_1x, full_coord, 0);
    let nr = textureLoad(t_normal_rough, full_coord, 0);
    if (depth <= 0.0 || nr.w <= 0.0 || nr.z > SSR_MAX_ROUGHNESS) {
        return vec4<f32>(0.0);
    }

    // Reconstruct world position from exact full-res pixel center (eliminates 0.5-pixel shift on High).
    let full_uv = (vec2<f32>(full_coord) + vec2<f32>(0.5)) / max(u.ssr_params.xy, vec2<f32>(1.0));
    let ndc = vec4<f32>(full_uv.x * 2.0 - 1.0, 1.0 - full_uv.y * 2.0, depth, 1.0);
    let wp_h = u.inv_view_proj * ndc;
    if (abs(wp_h.w) < 1e-6) {
        return vec4<f32>(0.0);
    }
    let world_pos = wp_h.xyz / wp_h.w;

    let n_vec = oct_decode(nr.xy);
    let to_cam = u.cam_world_pos.xyz - world_pos;
    let cam_dist = length(to_cam);
    let v_vec = select(vec3<f32>(0.0, 0.0, 1.0), to_cam / cam_dist, cam_dist > 1e-5);
    let ndotv = max(dot(n_vec, v_vec), 0.0);
    let r_raw = reflect(-v_vec, n_vec);
    let r_len = length(r_raw);
    let r_vec = select(vec3<f32>(0.0, 0.0, 1.0), r_raw / r_len, r_len > 1e-5);

    let wetness = u.frame_meta.y;
    let puddle_mask = eval_puddle_mask(world_pos, u.cam_world_pos.xyz, wetness);
    var refl_w = compute_wet_road_refl_weight(nr.z, wetness, puddle_mask, ndotv);

    // Attenuate SSR reflection by the exact Pass-5 distance fog factor so wet roads fade cleanly
    // into horizon fog instead of glowing brighter than heavy rain haze.
    let fog_mode = u32(u.fog_params.w + 0.5);
    if (fog_mode != 0u) {
        let eye_dist = abs((u.view * vec4<f32>(world_pos, 1.0)).z);
        var fog_factor = 1.0;
        if (fog_mode == 1u) {
            fog_factor = clamp(exp(-u.fog_params.z * eye_dist), 0.0, 1.0);
        } else if (fog_mode == 2u) {
            let fd = u.fog_params.z * eye_dist;
            fog_factor = clamp(exp(-(fd * fd)), 0.0, 1.0);
        } else {
            let span = max(u.fog_params.y - u.fog_params.x, 0.001);
            fog_factor = clamp((u.fog_params.y - eye_dist) / span, 0.0, 1.0);
        }
        refl_w = refl_w * fog_factor;
    }

    let env_mip_max = u.cam_world_pos.w;
    let refl_cube = vec3<f32>(r_vec.x, r_vec.z, r_vec.y);
    let env_lod = clamp(nr.z * env_mip_max, 0.0, env_mip_max);
    let env_col = max(textureSampleLevel(t_env_cubemap, s_linear, refl_cube, env_lod).rgb, vec3<f32>(0.0));

    // View-space raymarch along R with normal-offset bias to eliminate road self-intersection.
    let ray_origin_ws = world_pos + n_vec * (0.04 + 0.002 * cam_dist);
    let origin_vs = (u.view * vec4<f32>(ray_origin_ws, 1.0)).xyz;
    let dir_vs_raw = (u.view * vec4<f32>(r_vec, 0.0)).xyz;
    let dir_vs_len = length(dir_vs_raw);
    let dir_vs = select(vec3<f32>(0.0, 0.0, 1.0), dir_vs_raw / dir_vs_len, dir_vs_len > 1e-5);

    let max_steps = clamp(u.ssr_flags.y, 16u, 64u);
    let is_ultra = max_steps >= 48u;
    var step_size = select(0.14, 0.12, is_ultra);
    let step_growth = select(1.095, 1.065, is_ultra);
    let jitter = bayer4x4(px);
    var t = max(step_size * jitter, 0.04);
    var prev_t = 0.0;
    let max_dist = select(62.0, 75.0, is_ultra);

    var hit = false;
    var hit_uv = vec2<f32>(0.0);
    var hit_t = 0.0;

    for (var i = 0u; i < max_steps; i = i + 1u) {
        let cur_vs = origin_vs + dir_vs * t;
        if (cur_vs.z <= 0.15 || t > max_dist) {
            break;
        }
        let clip = u.proj * vec4<f32>(cur_vs, 1.0);
        if (clip.w <= 1e-4) {
            break;
        }
        let s_ndc = clip.xyz / clip.w;
        let s_uv = vec2<f32>(s_ndc.x * 0.5 + 0.5, 0.5 - s_ndc.y * 0.5);
        if (s_uv.x < 0.0 || s_uv.x > 1.0 || s_uv.y < 0.0 || s_uv.y > 1.0) {
            break;
        }
        let s_xy = clamp(
            vec2<i32>(s_uv * u.ssr_params.xy),
            vec2<i32>(0),
            full_dims_i - vec2<i32>(1),
        );
        let scene_z = textureLoad(t_depth_1x, s_xy, 0);
        if (scene_z > 0.0 && s_ndc.z < scene_z) {
            let scene_vz = linear_view_z(scene_z);
            let depth_diff = cur_vs.z - scene_vz;
            // Thickness scales above `step_size` so rays never tunnel through cars, trailers,
            // poles, or buildings when exponential steps widen past 2-3 m.
            let step_span = max(t - prev_t, step_size);
            let thickness = max(0.45 + 0.07 * t, step_span * 1.65);
            if (depth_diff > 0.0 && depth_diff < thickness) {
                // 5-step binary refinement between prev_t and t for crisp contact edges.
                var lo_t = prev_t;
                var hi_t = t;
                var best_uv = s_uv;
                var best_t = t;
                for (var b = 0u; b < 5u; b = b + 1u) {
                    let mid_t = 0.5 * (lo_t + hi_t);
                    let mid_vs = origin_vs + dir_vs * mid_t;
                    let mid_clip = u.proj * vec4<f32>(mid_vs, 1.0);
                    if (mid_clip.w > 1e-4) {
                        let mid_ndc = mid_clip.xyz / mid_clip.w;
                        let mid_uv = vec2<f32>(mid_ndc.x * 0.5 + 0.5, 0.5 - mid_ndc.y * 0.5);
                        let mid_xy = clamp(
                            vec2<i32>(mid_uv * u.ssr_params.xy),
                            vec2<i32>(0),
                            full_dims_i - vec2<i32>(1),
                        );
                        let mid_scene_z = textureLoad(t_depth_1x, mid_xy, 0);
                        if (mid_scene_z > 0.0 && mid_ndc.z < mid_scene_z) {
                            let mid_diff = mid_vs.z - linear_view_z(mid_scene_z);
                            let mid_thickness = max(0.45 + 0.07 * mid_t, step_span * 1.65);
                            if (mid_diff > 0.0 && mid_diff < mid_thickness) {
                                hi_t = mid_t;
                                best_uv = mid_uv;
                                best_t = mid_t;
                            } else {
                                lo_t = mid_t;
                            }
                        } else {
                            lo_t = mid_t;
                        }
                    }
                }
                hit = true;
                hit_uv = best_uv;
                hit_t = best_t;
                break;
            }
        }
        prev_t = t;
        t = t + step_size;
        step_size = step_size * step_growth;
    }

    var confidence = 0.0;
    var ssr_hit_rgb = env_col;
    if (hit) {
        let edge_dist = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
        let edge_fade = smoothstep(0.02, 0.12, edge_dist);
        let dir_fade = smoothstep(-0.75, -0.25, dir_vs.z);
        let dist_fade = 1.0 - smoothstep(max_dist * 0.72, max_dist, hit_t);
        confidence = clamp(edge_fade * dir_fade * dist_fade, 0.0, 1.0);
        let raw_hit = textureSampleLevel(t_scene_hdr, s_linear, hit_uv, 0.0).rgb;
        let is_finite = all(raw_hit == raw_hit);
        ssr_hit_rgb = select(env_col, clamp(raw_hit, vec3<f32>(0.0), vec3<f32>(16.0)), is_finite);
    }

    var out_rgb = mix(env_col, ssr_hit_rgb, confidence) * refl_w;
    var out_conf = confidence;

    // Temporal stabilization on rough damp asphalt (`nr.z > 0.08`) via previous-frame reprojection.
    if (u.frame_meta.w > 0.5 && nr.z > 0.08) {
        let prev_clip = u.prev_view_proj * vec4<f32>(world_pos, 1.0);
        if (prev_clip.w > 1e-4) {
            let prev_ndc = prev_clip.xy / prev_clip.w;
            let prev_uv = vec2<f32>(prev_ndc.x * 0.5 + 0.5, 0.5 - prev_ndc.y * 0.5);
            if (prev_uv.x > 0.01 && prev_uv.x < 0.99 && prev_uv.y > 0.01 && prev_uv.y < 0.99) {
                let prev_ssr = textureSampleLevel(t_ssr_prev, s_linear, prev_uv, 0.0);
                let prev_ok = all(prev_ssr == prev_ssr);
                if (prev_ok) {
                    let lo_rgb = max(out_rgb * 0.45, vec3<f32>(0.0));
                    let hi_rgb = max(out_rgb * 2.1, env_col * refl_w * 2.1 + vec3<f32>(0.04));
                    let clamped_prev = clamp(prev_ssr.rgb, lo_rgb, hi_rgb);
                    let alpha = mix(0.15, 0.45, smoothstep(0.08, 0.35, nr.z));
                    out_rgb = mix(out_rgb, clamped_prev, alpha);
                    out_conf = mix(out_conf, clamp(prev_ssr.a, 0.0, 1.0), alpha);
                }
            }
        }
    }

    return vec4<f32>(max(out_rgb, vec3<f32>(0.0)), clamp(out_conf, 0.0, 1.0));
}
