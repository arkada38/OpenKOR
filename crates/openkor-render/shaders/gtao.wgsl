// Desktop Prepass-fed half-res Ground-Truth Ambient Occlusion (GTAO).
// Deviation DEV-039: opt-in Desktop GTAO sharing Pass 3 Prepass + Depth Resolve (off on Android/Classic).
// D3D7 left-handed view space: +Z forward (`view_pos.z > 0`), +Y up, screen Y down.
// Zero SSBOs, zero storage textures; uses `textureLoad` on `Depth32Float` and `normal_rough_1x`.

struct GtaoUniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    dims: vec4<f32>,   // full_w, full_h, ao_w, ao_h
    params: vec4<f32>, // radius_m, fade_start, fade_end, power
};

@group(0) @binding(0) var<uniform> u: GtaoUniforms;
@group(0) @binding(1) var t_depth_1x: texture_depth_2d;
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

fn bayer4x4_ao(p: vec2<i32>) -> f32 {
    let x = u32(p.x & 3);
    let y = u32(p.y & 3);
    let idx = y * 4u + x;
    var lut = array<f32, 16>(
        0.0 / 16.0,  8.0 / 16.0,  2.0 / 16.0, 10.0 / 16.0,
       12.0 / 16.0,  4.0 / 16.0, 14.0 / 16.0,  6.0 / 16.0,
        3.0 / 16.0, 11.0 / 16.0,  1.0 / 16.0,  9.0 / 16.0,
       15.0 / 16.0,  7.0 / 16.0, 13.0 / 16.0,  5.0 / 16.0,
    );
    return lut[idx];
}

fn reconstruct_view_pos(full_xy: vec2<i32>, depth: f32) -> vec3<f32> {
    let full_dims = max(u.dims.xy, vec2<f32>(1.0));
    let uv = (vec2<f32>(full_xy) + vec2<f32>(0.5)) / full_dims;
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    let vw = depth * u.inv_proj[2].w + u.inv_proj[3].w;
    let inv_w = select(1.0, 1.0 / vw, abs(vw) > 1e-6);
    let vx = (ndc_x * u.inv_proj[0].x + u.inv_proj[3].x) * inv_w;
    let vy = (ndc_y * u.inv_proj[1].y + u.inv_proj[3].y) * inv_w;
    let vz = (depth * u.inv_proj[2].z + u.inv_proj[3].z) * inv_w;
    return vec3<f32>(vx, vy, vz);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let px = vec2<i32>(pos.xy);
    let full_dims = max(u.dims.xy, vec2<f32>(1.0));
    let ao_dims = max(u.dims.zw, vec2<f32>(1.0));
    let full_dims_i = vec2<i32>(max(i32(full_dims.x), 1), max(i32(full_dims.y), 1));
    let full_coord = clamp(
        vec2<i32>((vec2<f32>(px) + vec2<f32>(0.5)) * (full_dims / ao_dims)),
        vec2<i32>(0),
        full_dims_i - vec2<i32>(1),
    );

    let depth = textureLoad(t_depth_1x, full_coord, 0);
    let nr = textureLoad(t_normal_rough, full_coord, 0);
    if (depth <= 0.0 || nr.w <= 0.0) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }

    let view_pos = reconstruct_view_pos(full_coord, depth);
    let view_z = view_pos.z;
    let fade_start = u.params.y;
    let fade_end = u.params.z;
    if (view_z <= 0.1 || view_z >= fade_end) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }

    let world_n = oct_decode(nr.xy * 2.0 - vec2<f32>(1.0));
    let view_mat3 = mat3x3<f32>(u.view[0].xyz, u.view[1].xyz, u.view[2].xyz);
    let vn_raw = view_mat3 * world_n;
    let vn_len = length(vn_raw);
    let view_n = select(vec3<f32>(0.0, 0.0, -1.0), vn_raw / vn_len, vn_len > 1e-5);
    let v_dir = normalize(-view_pos);

    let world_radius = u.params.x;
    let proj_scale = max(abs(u.proj[1][1]) * full_dims.y * 0.5, 1.0);
    let screen_radius = clamp((world_radius * proj_scale) / max(view_z, 0.25), 3.0, 42.0);
    let inv_radius_sq = 1.0 / max(world_radius * world_radius * 2.25, 0.05);

    let noise = bayer4x4_ao(px);
    let step_jitter = fract(noise * 4.0 + 0.17);
    let pi = 3.14159265;
    let num_dirs = 3u;
    let num_steps = 3u;
    var vis_sum = 0.0;

    for (var d = 0u; d < num_dirs; d = d + 1u) {
        let angle = (f32(d) + noise) * (pi / f32(num_dirs));
        let omega = vec2<f32>(cos(angle), sin(angle));
        // Screen-space Y is inverted relative to view-space +Y.
        let dir_vs = vec3<f32>(omega.x, -omega.y, 0.0);
        let ortho_dir = dir_vs - v_dir * dot(dir_vs, v_dir);
        let axis_raw = cross(dir_vs, v_dir);
        let axis_len = length(axis_raw);
        let slice_axis = select(vec3<f32>(1.0, 0.0, 0.0), axis_raw / axis_len, axis_len > 1e-5);
        let proj_n = view_n - slice_axis * dot(view_n, slice_axis);
        let proj_n_len = max(length(proj_n), 1e-4);
        let cos_n = clamp(dot(proj_n, v_dir) / proj_n_len, -1.0, 1.0);
        let sign_n = select(-1.0, 1.0, dot(ortho_dir, proj_n) >= 0.0);
        let n_angle = sign_n * acos(cos_n);

        var max_cos_pos = cos(n_angle + 0.5 * pi);
        var max_cos_neg = cos(n_angle - 0.5 * pi);

        for (var s = 1u; s <= num_steps; s = s + 1u) {
            let frac = (f32(s) - 0.5 + 0.45 * step_jitter) / f32(num_steps);
            let step_px = max(frac * frac * screen_radius, 1.25);

            // Positive side along slice
            let c_pos = clamp(
                full_coord + vec2<i32>(round(omega * step_px)),
                vec2<i32>(0),
                full_dims_i - vec2<i32>(1),
            );
            let d_pos = textureLoad(t_depth_1x, c_pos, 0);
            if (d_pos > 0.0) {
                let p_pos = reconstruct_view_pos(c_pos, d_pos);
                let delta = p_pos - view_pos;
                let dist_sq = dot(delta, delta);
                if (dist_sq > 1e-5) {
                    let horizon_cos = dot(delta, v_dir) * inverseSqrt(dist_sq);
                    let falloff = clamp(1.0 - dist_sq * inv_radius_sq, 0.0, 1.0);
                    max_cos_pos = max(max_cos_pos, mix(-1.0, horizon_cos, falloff));
                }
            }

            // Negative side along slice
            let c_neg = clamp(
                full_coord - vec2<i32>(round(omega * step_px)),
                vec2<i32>(0),
                full_dims_i - vec2<i32>(1),
            );
            let d_neg = textureLoad(t_depth_1x, c_neg, 0);
            if (d_neg > 0.0) {
                let p_neg = reconstruct_view_pos(c_neg, d_neg);
                let delta = p_neg - view_pos;
                let dist_sq = dot(delta, delta);
                if (dist_sq > 1e-5) {
                    let horizon_cos = dot(delta, v_dir) * inverseSqrt(dist_sq);
                    let falloff = clamp(1.0 - dist_sq * inv_radius_sq, 0.0, 1.0);
                    max_cos_neg = max(max_cos_neg, mix(-1.0, horizon_cos, falloff));
                }
            }
        }

        let h1 = n_angle + clamp(acos(clamp(max_cos_pos, -1.0, 1.0)) - n_angle, -0.5 * pi, 0.5 * pi);
        let h2 = n_angle + clamp(-acos(clamp(max_cos_neg, -1.0, 1.0)) - n_angle, -0.5 * pi, 0.5 * pi);
        let sin_n = sin(n_angle);
        let arc1 = -cos(2.0 * h1 - n_angle) + cos_n + 2.0 * h1 * sin_n;
        let arc2 = -cos(2.0 * h2 - n_angle) + cos_n + 2.0 * h2 * sin_n;
        let slice_vis = max(proj_n_len * 0.25 * (arc1 + arc2), 0.0);
        vis_sum = vis_sum + slice_vis;
    }

    let raw_ao = clamp(vis_sum / f32(num_dirs), 0.0, 1.0);
    let dist_fade = 1.0 - smoothstep(fade_start, fade_end, view_z);
    let powered = pow(raw_ao, max(u.params.w, 0.25));
    let final_ao = mix(1.0, powered, dist_fade);
    return vec4<f32>(final_ao, final_ao, final_ao, 1.0);
}
