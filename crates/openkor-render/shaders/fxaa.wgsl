// Lightweight 3D-only FXAA 3.11 fallback when `msaa == 1` (`fxaa_src_ldr -> scene_ldr`).
// Deviation DEV-039: runs strictly before 2D HUD, tablo, menus, and sharp fonts so UI stays crisp.
// Reads precomputed Rec.709 perceptual luma from `.a` channel of `t_ldr_luma`.
// Zero UBOs, zero SSBOs, zero storage textures.

@group(0) @binding(0) var t_ldr_luma: texture_2d<f32>;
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

fn fetch_luma(uv: vec2<f32>) -> f32 {
    return textureSampleLevel(t_ldr_luma, s_linear, clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0)), 0.0).a;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(max(textureDimensions(t_ldr_luma), vec2<u32>(1u)));
    let rcp = vec2<f32>(1.0) / dims;
    let uv = in.uv;

    let center = textureSampleLevel(t_ldr_luma, s_linear, uv, 0.0);
    let l_m = center.a;
    let l_n = fetch_luma(uv + vec2<f32>(0.0, -rcp.y));
    let l_s = fetch_luma(uv + vec2<f32>(0.0,  rcp.y));
    let l_w = fetch_luma(uv + vec2<f32>(-rcp.x, 0.0));
    let l_e = fetch_luma(uv + vec2<f32>( rcp.x, 0.0));

    let range_max = max(max(l_n, l_s), max(l_m, max(l_w, l_e)));
    let range_min = min(min(l_n, l_s), min(l_m, min(l_w, l_e)));
    let range = range_max - range_min;

    let edge_threshold = 0.125;
    let edge_threshold_min = 0.0625;
    if (range < max(edge_threshold_min, range_max * edge_threshold)) {
        return vec4<f32>(center.rgb, 1.0);
    }

    let l_nw = fetch_luma(uv + vec2<f32>(-rcp.x, -rcp.y));
    let l_ne = fetch_luma(uv + vec2<f32>( rcp.x, -rcp.y));
    let l_sw = fetch_luma(uv + vec2<f32>(-rcp.x,  rcp.y));
    let l_se = fetch_luma(uv + vec2<f32>( rcp.x,  rcp.y));

    let l_ns = l_n + l_s;
    let l_we = l_w + l_e;
    let subpix_luma = (2.0 * (l_ns + l_we) + (l_nw + l_ne + l_sw + l_se)) * (1.0 / 12.0);
    let subpix_c = clamp(abs(subpix_luma - l_m) / max(range, 1e-5), 0.0, 1.0);
    let subpix_s = (-2.0 * subpix_c + 3.0) * subpix_c * subpix_c;
    let subpix_offset = subpix_s * subpix_s * 0.65;

    let edge_h = abs(-2.0 * l_w + l_nw + l_sw)
        + abs(-2.0 * l_m + l_n + l_s) * 2.0
        + abs(-2.0 * l_e + l_ne + l_se);
    let edge_v = abs(-2.0 * l_n + l_nw + l_ne)
        + abs(-2.0 * l_m + l_w + l_e) * 2.0
        + abs(-2.0 * l_s + l_sw + l_se);
    let is_horz = edge_h >= edge_v;

    let l1 = select(l_w, l_n, is_horz);
    let l2 = select(l_e, l_s, is_horz);
    let grad1 = abs(l1 - l_m);
    let grad2 = abs(l2 - l_m);
    let is_1_steepest = grad1 >= grad2;
    let grad_scaled = 0.25 * max(grad1, grad2);

    var step_len = select(rcp.x, rcp.y, is_horz);
    var luma_local_avg = 0.0;
    if (is_1_steepest) {
        step_len = -step_len;
        luma_local_avg = 0.5 * (l1 + l_m);
    } else {
        luma_local_avg = 0.5 * (l2 + l_m);
    }

    var cur_uv = uv;
    if (is_horz) {
        cur_uv.y = cur_uv.y + step_len * 0.5;
    } else {
        cur_uv.x = cur_uv.x + step_len * 0.5;
    }
    let offset = select(vec2<f32>(0.0, rcp.y), vec2<f32>(rcp.x, 0.0), is_horz);

    var uv1 = cur_uv - offset;
    var uv2 = cur_uv + offset;
    var end1 = fetch_luma(uv1) - luma_local_avg;
    var end2 = fetch_luma(uv2) - luma_local_avg;
    var reached1 = abs(end1) >= grad_scaled;
    var reached2 = abs(end2) >= grad_scaled;
    var reached_both = reached1 && reached2;

    var search_steps = array<f32, 5>(1.0, 1.5, 2.0, 2.0, 4.0);
    for (var i = 0u; i < 5u; i = i + 1u) {
        if (reached_both) {
            break;
        }
        let step_mul = search_steps[i];
        if (!reached1) {
            uv1 = uv1 - offset * step_mul;
            end1 = fetch_luma(uv1) - luma_local_avg;
            reached1 = abs(end1) >= grad_scaled;
        }
        if (!reached2) {
            uv2 = uv2 + offset * step_mul;
            end2 = fetch_luma(uv2) - luma_local_avg;
            reached2 = abs(end2) >= grad_scaled;
        }
        reached_both = reached1 && reached2;
    }

    let dist1 = select(uv.y - uv1.y, uv.x - uv1.x, is_horz);
    let dist2 = select(uv2.y - uv.y, uv2.x - uv.x, is_horz);
    let is_dir1 = dist1 < dist2;
    let dist_final = min(dist1, dist2);
    let edge_thickness = max(dist1 + dist2, 1e-5);
    let pixel_offset = -dist_final / edge_thickness + 0.5;
    let is_luma_center_smaller = l_m < luma_local_avg;
    let end_sel = select(end2, end1, is_dir1);
    let correct_var = (end_sel < 0.0) != is_luma_center_smaller;
    let final_edge_offset = select(0.0, pixel_offset, correct_var);
    let final_offset = max(final_edge_offset, subpix_offset);

    var final_uv = uv;
    if (is_horz) {
        final_uv.y = final_uv.y + final_offset * step_len;
    } else {
        final_uv.x = final_uv.x + final_offset * step_len;
    }
    let final_rgb = textureSampleLevel(
        t_ldr_luma,
        s_linear,
        clamp(final_uv, vec2<f32>(0.0), vec2<f32>(1.0)),
        0.0,
    ).rgb;
    return vec4<f32>(final_rgb, 1.0);
}
