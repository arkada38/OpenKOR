// Optional Desktop Screen-Space Reflections (SSR) raymarch pass (`High` Half-Res / `Ultra` Full-Res).
// - Zero SSBOs and zero storage textures.
// - Reads `t_depth_1x`, `t_depth_hiz_0`/`t_depth_hiz_1` (split single-mip conservative Max-Z
//   Reversed-Z pyramid), and `t_normal_rough` strictly via `textureLoad` at `full_coord = px * div`.
// - Reconstructs world position from exact full-res pixel center via CPU f64 `inv_view_proj`.
// - Clip-space linear ray stepping (`clip_0 + clip_d * t`), conservative Hi-Z empty-space skipping,
//   4-step binary refinement, seamless Phase 5.1 EnvProbe cubemap fallback, and rough-asphalt
//   ping-pong temporal stabilization.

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
    debug_tiles: vec4<u32>,      // offset 400 (tile_count, packed_views, flags (bit0=ssr_only), pad)
};

@group(0) @binding(0) var<uniform> u: SsrUniforms;
@group(0) @binding(1) var t_scene_hdr: texture_2d<f32>;
@group(0) @binding(2) var t_depth_1x: texture_depth_2d;
@group(0) @binding(3) var t_normal_rough: texture_2d<f32>;
@group(0) @binding(4) var t_env_cubemap: texture_cube<f32>;
@group(0) @binding(5) var t_ssr_prev: texture_2d<f32>;
@group(0) @binding(6) var s_linear: sampler;
@group(0) @binding(7) var t_depth_hiz_0: texture_2d<f32>;
@group(0) @binding(8) var t_depth_hiz_1: texture_2d<f32>;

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

// Scalar 2-FMA linear view-space Z reconstruction from Reversed-Z NDC depth (avoids mat4x4 mul).
fn linear_view_z(ndc_z: f32) -> f32 {
    let vz = u.inv_proj[2].z * ndc_z + u.inv_proj[3].z;
    let vw = u.inv_proj[2].w * ndc_z + u.inv_proj[3].w;
    let denom = select(1e-6, vw, abs(vw) > 1e-6);
    return vz / denom;
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let px = vec2<i32>(pos.xy);
    let div = max(i32(u.ssr_flags.x), 1);
    let full_dims_i = vec2<i32>(max(i32(u.ssr_params.x), 1), max(i32(u.ssr_params.y), 1));
    let full_coord = min(px * div, full_dims_i - vec2<i32>(1));

    // Test compact 32-bit `normal_rough` first so non-road pixels (~70-85% of screen) skip
    // `Depth32Float` loads altogether.
    let nr = textureLoad(t_normal_rough, full_coord, 0);
    if (nr.w <= 0.0 || nr.z > SSR_MAX_ROUGHNESS) {
        return vec4<f32>(0.0);
    }
    let depth = textureLoad(t_depth_1x, full_coord, 0);
    if (depth <= 0.0) {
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

    let n_vec = oct_decode(nr.xy * 2.0 - vec2<f32>(1.0));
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

    // Attenuate SSR reflection by the matching Pass-5 distance/atmospheric fog factor so wet roads
    // fade cleanly into horizon fog instead of glowing brighter than heavy rain haze.
    let fog_mode = u32(u.fog_params.w + 0.5);
    let atmos_fog = (u.ssr_flags.y >> 16u) != 0u;
    if (fog_mode != 0u) {
        var fog_factor = 1.0;
        if (atmos_fog) {
            let eye_dist = cam_dist;
            let fog_start = u.fog_params.x;
            let fog_end = max(u.fog_params.y, fog_start + 0.001);
            let dist_norm = clamp((eye_dist - fog_start) / (fog_end - fog_start), 0.0, 1.0);
            let rel_z = max(world_pos.z - u.cam_world_pos.z, 0.0);
            let alt_above = max(world_pos.z - 180.0, 0.0);
            let height_scale = clamp(
                exp(-rel_z * 0.0045) * clamp(1.0 - alt_above * 0.0018, 0.45, 1.0),
                0.35,
                1.0,
            );
            let eff_height = mix(height_scale, 1.0, smoothstep(0.65, 1.0, dist_norm));
            if (fog_mode == 1u) {
                fog_factor = clamp(exp(-u.fog_params.z * eye_dist * eff_height), 0.0, 1.0);
            } else if (fog_mode == 2u) {
                let fd = u.fog_params.z * eye_dist * eff_height;
                fog_factor = clamp(exp(-(fd * fd)), 0.0, 1.0);
            } else {
                let base_fog = smoothstep(fog_start, fog_end, eye_dist);
                fog_factor = 1.0 - clamp(base_fog * eff_height, 0.0, 1.0);
            }
        } else {
            let eye_dist = abs((u.view * vec4<f32>(world_pos, 1.0)).z);
            if (fog_mode == 1u) {
                fog_factor = clamp(exp(-u.fog_params.z * eye_dist), 0.0, 1.0);
            } else if (fog_mode == 2u) {
                let fd = u.fog_params.z * eye_dist;
                fog_factor = clamp(exp(-(fd * fd)), 0.0, 1.0);
            } else {
                let span = max(u.fog_params.y - u.fog_params.x, 0.001);
                fog_factor = clamp((u.fog_params.y - eye_dist) / span, 0.0, 1.0);
            }
        }
        refl_w = refl_w * fog_factor;
    }

    let debug_view = resolve_debug_tile_view(u.debug_tiles, u.ssr_flags.z, full_uv);
    let ssr_only = (u.debug_tiles.z & 1u) != 0u;
    // Skip raymarching on tiles showing Pass-5 debug views or Normals (`1..=3, 5..=7, 9`).
    if (
        debug_view != 0u
            && debug_view != 4u
            && debug_view != 8u
            && debug_view != 10u
    ) {
        return vec4<f32>(0.0);
    }
    // Completely invisible wet contribution: skip cubemap fetch and raymarch altogether.
    if (debug_view != 8u && refl_w < 0.004) {
        return vec4<f32>(0.0);
    }

    let env_mip_max = u.cam_world_pos.w;
    let refl_cube = vec3<f32>(r_vec.x, r_vec.z, r_vec.y);
    let env_lod = clamp(nr.z * env_mip_max, 0.0, env_mip_max);
    let env_col = select(
        max(textureSampleLevel(t_env_cubemap, s_linear, refl_cube, env_lod).rgb, vec3<f32>(0.0)),
        vec3<f32>(0.0),
        ssr_only,
    );

    let dir_vs_raw = (u.view * vec4<f32>(r_vec, 0.0)).xyz;
    let dir_vs_len = length(dir_vs_raw);
    let dir_vs = select(vec3<f32>(0.0, 0.0, 1.0), dir_vs_raw / dir_vs_len, dir_vs_len > 1e-5);

    // Early-out before raymarching when fogged reflection weight is negligible (outside
    // SSRConfidence debug view), on distant horizon slivers (> 85 m), or when the reflection ray
    // points back toward the camera (`dir_fade == 0.0`).
    if ((debug_view != 8u && (refl_w < 0.012 || cam_dist > 85.0)) || dir_vs.z <= -0.74) {
        return vec4<f32>(max(env_col * refl_w, vec3<f32>(0.0)), 0.0);
    }

    // Clip-space linear ray setup: `clip(t) = clip_0 + clip_d * t` (replaces 60 mat4x4 muls).
    let ray_origin_ws = world_pos + n_vec * (0.04 + 0.002 * cam_dist);
    let origin_vs = (u.view * vec4<f32>(ray_origin_ws, 1.0)).xyz;
    let clip_0 = u.proj * vec4<f32>(origin_vs, 1.0);
    let clip_d = u.proj * vec4<f32>(dir_vs, 0.0);

    let base_max_steps = clamp(u.ssr_flags.y & 0xFFFFu, 16u, 64u);
    let is_ultra = div <= 1;
    // Scale step budget down on rough non-puddle damp asphalt and distant roads (> 45 m).
    var max_steps = select(base_max_steps, min(base_max_steps, 14u), puddle_mask < 0.05 && nr.z > 0.22);
    if (cam_dist > 45.0) {
        max_steps = min(max_steps, 14u);
    }
    let refine_steps = select(4u, 3u, puddle_mask < 0.05 && nr.z > 0.18);
    var step_size = select(0.22, 0.15, is_ultra);
    let step_growth = select(1.14, 1.10, is_ultra);
    let jitter = bayer4x4(px);
    var t = max(step_size * jitter, 0.04);
    var prev_t = 0.0;
    let max_dist = select(64.0, 76.0, is_ultra);

    // Hoist Hi-Z texture dimensions outside the inner raymarch loop.
    let hiz0_max = max(vec2<i32>(textureDimensions(t_depth_hiz_0, 0)) - vec2<i32>(1), vec2<i32>(0));
    let hiz1_max = max(vec2<i32>(textureDimensions(t_depth_hiz_1, 0)) - vec2<i32>(1), vec2<i32>(0));

    let max_hiz_mip: i32 = 1;
    var mip: i32 = -1;
    var fine_steps_left: u32 = 1u;
    var prev_xy = full_coord;
    var prev_stride = 1.0;

    var hit = false;
    var hit_uv = vec2<f32>(0.0);
    var hit_t = 0.0;

    for (var i = 0u; i < max_steps; i = i + 1u) {
        let cur_vz = origin_vs.z + dir_vs.z * t;
        if (cur_vz <= 0.15 || t > max_dist) {
            break;
        }
        let clip = clip_0 + clip_d * t;
        if (clip.w <= 1e-4) {
            break;
        }
        let inv_w = 1.0 / clip.w;
        let s_ndc_z = clip.z * inv_w;
        let s_uv = vec2<f32>(clip.x * inv_w * 0.5 + 0.5, 0.5 - clip.y * inv_w * 0.5);
        if (s_uv.x < 0.0 || s_uv.x > 1.0 || s_uv.y < 0.0 || s_uv.y > 1.0) {
            break;
        }
        let s_xy = clamp(
            vec2<i32>(s_uv * u.ssr_params.xy),
            vec2<i32>(0),
            full_dims_i - vec2<i32>(1),
        );

        var sampled_z = 0.0;
        if (mip < 0) {
            sampled_z = textureLoad(t_depth_1x, s_xy, 0);
        } else if (mip == 0) {
            let hiz_xy = clamp(s_xy >> vec2<u32>(1u), vec2<i32>(0), hiz0_max);
            sampled_z = textureLoad(t_depth_hiz_0, hiz_xy, 0).r;
        } else {
            let hiz_xy = clamp(s_xy >> vec2<u32>(2u), vec2<i32>(0), hiz1_max);
            sampled_z = textureLoad(t_depth_hiz_1, hiz_xy, 0).r;
        }

        if (sampled_z > 0.0 && s_ndc_z < sampled_z) {
            if (mip >= 0) {
                // Coarse Hi-Z cell contains geometry closer than ray: revert step growth,
                // clamp `t` so we never jump forward past the coarse hit, and march finely.
                step_size = step_size / step_growth;
                t = min(t, prev_t + step_size);
                prev_stride = 1.0;
                mip = -1;
                fine_steps_left = 4u;
                continue;
            }
            let scene_vz = linear_view_z(sampled_z);
            let depth_diff = cur_vz - scene_vz;
            let step_span = max(t - prev_t, step_size);
            let thickness = max(0.45 + 0.07 * t, step_span * 1.65);
            if (depth_diff > 0.0 && depth_diff < thickness) {
                // Binary refinement between `prev_t` and `t` using clip-space interpolation
                // (4 steps on standing puddles, 3 steps on rough non-puddle damp asphalt).
                var lo_t = prev_t;
                var hi_t = t;
                var best_uv = s_uv;
                var best_t = t;
                for (var b = 0u; b < refine_steps; b = b + 1u) {
                    let mid_t = 0.5 * (lo_t + hi_t);
                    let mid_clip = clip_0 + clip_d * mid_t;
                    if (mid_clip.w > 1e-4) {
                        let mid_inv_w = 1.0 / mid_clip.w;
                        let mid_ndc_z = mid_clip.z * mid_inv_w;
                        let mid_uv = vec2<f32>(
                            mid_clip.x * mid_inv_w * 0.5 + 0.5,
                            0.5 - mid_clip.y * mid_inv_w * 0.5,
                        );
                        let mid_xy = clamp(
                            vec2<i32>(mid_uv * u.ssr_params.xy),
                            vec2<i32>(0),
                            full_dims_i - vec2<i32>(1),
                        );
                        let mid_scene_z = textureLoad(t_depth_1x, mid_xy, 0);
                        if (mid_scene_z > 0.0 && mid_ndc_z < mid_scene_z) {
                            let mid_vz = origin_vs.z + dir_vs.z * mid_t;
                            let mid_diff = mid_vz - linear_view_z(mid_scene_z);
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
            // Ray passed behind a thin foreground occluder: keep stepping finely until clear.
            prev_xy = s_xy;
            prev_stride = 1.0;
            prev_t = t;
            t = t + step_size;
            step_size = step_size * step_growth;
        } else {
            // Empty space (in front of conservative Max-Z): cap stride to at most one Hi-Z cell
            // in screen space so thin poles/signs/vehicles are never skipped over.
            let px_delta = f32(max(abs(s_xy.x - prev_xy.x), abs(s_xy.y - prev_xy.y)));
            let px_per_unit_step = px_delta / max(prev_stride, 1.0);
            var stride_mul = 1.0;
            if (mip >= 0) {
                let cell_size = f32(1u << u32(mip + 1));
                stride_mul = clamp(cell_size / max(px_per_unit_step, 0.25), 1.0, cell_size);
            }
            prev_xy = s_xy;
            prev_stride = stride_mul;
            prev_t = t;
            t = t + step_size * stride_mul;
            step_size = step_size * step_growth;
            if (mip < 0) {
                if (fine_steps_left > 0u) {
                    fine_steps_left = fine_steps_left - 1u;
                } else if (t > 0.6 && max_hiz_mip >= 0 && px_per_unit_step <= 3.0) {
                    mip = 0;
                }
            } else if (mip < max_hiz_mip && px_per_unit_step <= 4.0) {
                mip = mip + 1;
            }
        }
    }

    var confidence = 0.0;
    var ssr_hit_rgb = env_col;
    if (hit) {
        let edge_dist = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
        let edge_fade = smoothstep(0.02, 0.12, edge_dist);
        let dir_fade = smoothstep(-0.75, -0.25, dir_vs.z);
        let dist_fade = 1.0 - smoothstep(max_dist * 0.72, max_dist, hit_t);
        let cam_fade = select(1.0 - smoothstep(65.0, 85.0, cam_dist), 1.0, debug_view == 8u);
        confidence = clamp(edge_fade * dir_fade * dist_fade * cam_fade, 0.0, 1.0);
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
