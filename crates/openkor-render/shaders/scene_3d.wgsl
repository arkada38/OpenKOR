// Main 3D linear-HDR scene shader (36-byte Vertex3D, unified Classic / ClusteredForward /
// ForwardHemi per-pixel HDR lighting, hemisphere ambient, foliage wrap diffuse, BeamShape
// grazing-angle headlights, MSAA-only alpha_to_coverage, and heatmap/depth debug views).

override ALPHA_TO_COVERAGE: bool = false;
override MAY_DISCARD: bool = true;
override SHADING_MODE: u32 = 1u;
override SHADOWS_ON: bool = false;
override DEBUG_VIEW_ON: bool = false;
override REFLECTIONS_ON: bool = false;
override FORCE_OPAQUE_ALPHA: bool = false;
override HAS_PBR_MAPS: bool = false;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv0: vec2<f32>,
    @location(4) uv1: vec2<f32>,
};

struct VsOut {
    @invariant @builtin(position) clip_pos: vec4<f32>,
    @location(0) v_color_lin: vec4<f32>,
    @location(1) uv0: vec2<f32>,
    @location(2) uv1: vec2<f32>,
    @location(3) fog_factor: f32,
    @location(4) world_pos: vec3<f32>,
    @location(5) world_norm: vec3<f32>,
    @location(6) @interpolate(flat) light_offset: u32,
    @location(7) @interpolate(flat) light_count: u32,
};

fn eval_stage_uv(
    stage_uv: vec2<f32>,
    coord_idx: u32,
    trans_flags: u32,
    tex_mat: mat4x4<f32>,
    view_pos: vec3<f32>,
    view_norm: vec3<f32>,
) -> vec2<f32> {
    let tci_mode = coord_idx & 0xFFFF0000u;
    var tc: vec4<f32>;
    if (tci_mode == 0x00010000u) {
        tc = vec4<f32>(view_norm, 1.0);
    } else if (tci_mode == 0x00020000u) {
        tc = vec4<f32>(view_pos, 1.0);
    } else if (tci_mode == 0x00030000u) {
        let vp_len = length(view_pos);
        let i_vec = select(vec3<f32>(0.0, 0.0, 1.0), view_pos / vp_len, vp_len > 1e-6);
        let vn_len = length(view_norm);
        let n_vec = select(vec3<f32>(0.0, 0.0, 1.0), view_norm / vn_len, vn_len > 1e-6);
        tc = vec4<f32>(reflect(i_vec, n_vec), 1.0);
    } else {
        tc = vec4<f32>(stage_uv.x, stage_uv.y, 1.0, 1.0);
    }
    let cnt = trans_flags & 0xFFu;
    if (cnt > 0u) {
        var tr = tex_mat * tc;
        if ((trans_flags & 256u) != 0u) {
            var denom = 1.0;
            if (cnt == 3u) {
                denom = tr.z;
            } else if (cnt >= 4u) {
                denom = tr.w;
            }
            if (abs(denom) > 1e-6) {
                return tr.xy / denom;
            }
        }
        return tr.xy;
    }
    return tc.xy;
}

fn pick_mat_source(src_mode: u32, mat_col: vec4<f32>, v_color: vec4<f32>) -> vec4<f32> {
    if (mat.flags0.w == 0u || src_mode == 0u) {
        return mat_col;
    }
    if (src_mode == 1u) {
        return select(mat_col, v_color, mat.flags0.y != 0u);
    }
    return mat_col;
}

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) instance_idx: u32) -> VsOut {
    let obj = objects[instance_idx];
    var out: VsOut;
    out.fog_factor = 1.0;
    out.light_offset = obj.obj_meta.x;
    out.light_count = obj.obj_meta.y;

    let raw_col_lin = vec4<f32>(srgb_to_linear(in.color.rgb), in.color.a);
    let tinted_col_lin = raw_col_lin * obj.tint_rgba;
    var clip: vec4<f32>;

    if (mat.flags0.x != 0u) {
        // Legacy XYZRHW screen-space vertex (Reversed-Z depth `1.0 - z`).
        let vw = max(frame.viewport.z, 1.0);
        let vh = max(frame.viewport.w, 1.0);
        let rx = frame.hud_xform_x.z + (in.pos.x - frame.hud_xform_x.x) * frame.hud_xform_x.y;
        let ry = frame.hud_xform_y.z + (in.pos.y - frame.hud_xform_y.x) * frame.hud_xform_y.y;
        let ndc_x = ((rx - frame.viewport.x) / vw) * 2.0 - 1.0;
        let ndc_y = 1.0 - ((ry - frame.viewport.y) / vh) * 2.0;
        let ndc_z = 1.0 - clamp(in.pos.z, 0.0, 1.0);
        clip = vec4<f32>(ndc_x, ndc_y, ndc_z, 1.0);

        out.v_color_lin = tinted_col_lin;
        out.uv0 = in.uv0;
        out.uv1 = in.uv1;
        out.world_pos = vec3<f32>(0.0);
        out.world_norm = vec3<f32>(0.0, 0.0, 1.0);
        out.light_count = 0u;
    } else {
        let world_pos = obj.world_matrix * vec4<f32>(in.pos, 1.0);
        out.world_pos = world_pos.xyz;
        let view_pos = frame.view * world_pos;
        clip = frame.proj * view_pos;

        let world_mat3 = mat3x3<f32>(
            obj.world_matrix[0].xyz,
            obj.world_matrix[1].xyz,
            obj.world_matrix[2].xyz,
        );
        var world_norm = world_mat3 * in.normal.xyz;
        let n_len = length(world_norm);
        if (n_len > 1e-6) {
            world_norm = world_norm / n_len;
        } else {
            world_norm = vec3<f32>(0.0, 0.0, 1.0);
        }
        out.world_norm = world_norm;

        let view_mat3 = mat3x3<f32>(frame.view[0].xyz, frame.view[1].xyz, frame.view[2].xyz);
        let view_norm = view_mat3 * world_norm;

        let trans0 = mat.flags1.y & 0xFFFFu;
        let trans1 = (mat.flags1.y >> 16u) & 0xFFFFu;
        out.uv0 = eval_stage_uv(in.uv0, mat.flags1.z, trans0, frame.tex_mat0, view_pos.xyz, view_norm);
        out.uv1 = eval_stage_uv(in.uv1, mat.flags1.w, trans1, frame.tex_mat1, view_pos.xyz, view_norm);
        out.v_color_lin = tinted_col_lin;

        if (frame.frame_flags.y != 0u && frame.frame_flags.z != 0u) {
            let eye_dist = abs(view_pos.z);
            if (frame.frame_flags.z == 1u) {
                out.fog_factor = clamp(exp(-frame.fog_params.z * eye_dist), 0.0, 1.0);
            } else if (frame.frame_flags.z == 2u) {
                let fd = frame.fog_params.z * eye_dist;
                out.fog_factor = clamp(exp(-(fd * fd)), 0.0, 1.0);
            } else {
                let span = max(frame.fog_params.y - frame.fog_params.x, 0.001);
                out.fog_factor = clamp((frame.fog_params.y - eye_dist) / span, 0.0, 1.0);
            }
        }
    }

    clip.x = clip.x * frame.vp_remap.x + clip.w * frame.vp_remap.z;
    clip.y = clip.y * frame.vp_remap.y + clip.w * frame.vp_remap.w;
    out.clip_pos = clip;
    return out;
}

fn fetch_arg(
    arg: u32,
    current: vec4<f32>,
    texel: vec4<f32>,
    has_tex: u32,
    v_diffuse: vec4<f32>,
) -> vec4<f32> {
    let src = arg & 0x0Fu;
    var val = current;
    if (src == 0u) {
        val = v_diffuse;
    } else if (src == 1u) {
        val = current;
    } else if (src == 2u) {
        val = select(current, texel, has_tex != 0u);
    } else if (src == 3u) {
        val = mat.tex_factor;
    } else if (src == 4u) {
        val = vec4<f32>(0.0);
    }
    if ((arg & 0x10u) != 0u) {
        val = vec4<f32>(1.0) - val;
    }
    if ((arg & 0x20u) != 0u) {
        val = vec4<f32>(val.a);
    }
    return val;
}

// Linear HDR color combiners: preserve HDR headroom > 1.0 (clamp only >= 0.0).
fn eval_color_op(
    op: u32,
    a1: vec3<f32>,
    a2: vec3<f32>,
    diff_a: f32,
    tex_a: f32,
    fac_a: f32,
    cur_a: f32,
) -> vec3<f32> {
    let z = vec3<f32>(0.0);
    if (op == 2u) { return a1; }
    if (op == 3u) { return a2; }
    if (op == 4u) { return a1 * a2; }
    if (op == 5u) { return max(a1 * a2 * 2.0, z); }
    if (op == 6u) { return max(a1 * a2 * 4.0, z); }
    if (op == 7u) { return max(a1 + a2, z); }
    if (op == 8u) { return max(a1 + a2 - vec3<f32>(0.5), z); }
    if (op == 9u) { return max((a1 + a2 - vec3<f32>(0.5)) * 2.0, z); }
    if (op == 10u) { return max(a1 - a2, z); }
    if (op == 11u) { return max(a1 + a2 - a1 * a2, z); }
    if (op == 12u) { return mix(a2, a1, diff_a); }
    if (op == 13u) { return mix(a2, a1, tex_a); }
    if (op == 14u) { return mix(a2, a1, fac_a); }
    if (op == 15u) { return max(a1 + a2 * (1.0 - tex_a), z); }
    if (op == 16u) { return mix(a2, a1, cur_a); }
    return a1;
}

fn eval_alpha_op(
    op: u32,
    a1: f32,
    a2: f32,
    diff_a: f32,
    tex_a: f32,
    fac_a: f32,
    cur_a: f32,
) -> f32 {
    if (op == 2u) { return a1; }
    if (op == 3u) { return a2; }
    if (op == 4u) { return a1 * a2; }
    if (op == 5u) { return clamp(a1 * a2 * 2.0, 0.0, 1.0); }
    if (op == 6u) { return clamp(a1 * a2 * 4.0, 0.0, 1.0); }
    if (op == 7u) { return clamp(a1 + a2, 0.0, 1.0); }
    if (op == 8u) { return clamp(a1 + a2 - 0.5, 0.0, 1.0); }
    if (op == 10u) { return clamp(a1 - a2, 0.0, 1.0); }
    if (op == 12u) { return mix(a2, a1, diff_a); }
    if (op == 13u) { return mix(a2, a1, tex_a); }
    if (op == 14u) { return mix(a2, a1, fac_a); }
    if (op == 15u) { return clamp(a1 + a2 * (1.0 - tex_a), 0.0, 1.0); }
    if (op == 16u) { return mix(a2, a1, cur_a); }
    return a1;
}

fn run_stage(
    st_op: vec4<u32>,
    current: vec4<f32>,
    texel: vec4<f32>,
    has_tex: u32,
    v_diffuse: vec4<f32>,
) -> vec4<f32> {
    let c_op = st_op.x;
    if (c_op <= 1u) {
        return current;
    }
    let c_arg1 = st_op.y & 0xFFu;
    let c_arg2 = (st_op.y >> 8u) & 0xFFu;
    let a_op = st_op.z;
    let a_arg1 = st_op.w & 0xFFu;
    let a_arg2 = (st_op.w >> 8u) & 0xFFu;
    let ca1 = fetch_arg(c_arg1, current, texel, has_tex, v_diffuse);
    let ca2 = fetch_arg(c_arg2, current, texel, has_tex, v_diffuse);
    let tex_a = select(current.a, texel.a, has_tex != 0u);
    let out_rgb = eval_color_op(c_op, ca1.rgb, ca2.rgb, v_diffuse.a, tex_a, mat.tex_factor.a, current.a);
    var out_a = current.a;
    if (a_op > 1u) {
        let aa1 = fetch_arg(a_arg1, current, texel, has_tex, v_diffuse);
        let aa2 = fetch_arg(a_arg2, current, texel, has_tex, v_diffuse);
        out_a = eval_alpha_op(a_op, aa1.a, aa2.a, v_diffuse.a, tex_a, mat.tex_factor.a, current.a);
    }
    return vec4<f32>(out_rgb, out_a);
}

fn pass_alpha_func(fn_id: u32, a: f32, ref_a: f32) -> bool {
    if (fn_id == 1u) { return false; }
    if (fn_id == 2u) { return a < ref_a; }
    if (fn_id == 3u) { return abs(a - ref_a) < (0.5 / 255.0); }
    if (fn_id == 4u) { return a <= ref_a + (0.5 / 255.0); }
    if (fn_id == 5u) { return a > ref_a + (0.25 / 255.0); }
    if (fn_id == 6u) { return abs(a - ref_a) >= (0.5 / 255.0); }
    if (fn_id == 7u) { return a >= ref_a - (0.25 / 255.0); }
    return true;
}

const POISSON_12: array<vec2<f32>, 12> = array<vec2<f32>, 12>(
    vec2<f32>(-0.326212, -0.405810),
    vec2<f32>(-0.840144, -0.073580),
    vec2<f32>(-0.695914, 0.457137),
    vec2<f32>(-0.203345, 0.620716),
    vec2<f32>(0.962340, -0.194983),
    vec2<f32>(0.473434, -0.480026),
    vec2<f32>(0.519456, 0.767022),
    vec2<f32>(0.185461, -0.893124),
    vec2<f32>(0.507431, 0.064425),
    vec2<f32>(0.896420, 0.412458),
    vec2<f32>(-0.321940, -0.932615),
    vec2<f32>(-0.791559, -0.597710),
);

fn select_csm_cascade(world_pos: vec3<f32>) -> vec4<f32> {
    let count = min(shadow.shadow_meta.x, 4u);
    for (var c = 0u; c < count; c = c + 1u) {
        let clip = shadow.light_view_proj[c] * vec4<f32>(world_pos, 1.0);
        let ndc = clip.xyz / max(clip.w, 1e-6);
        let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
        if (
            uv.x >= 0.02
            && uv.x <= 0.98
            && uv.y >= 0.02
            && uv.y <= 0.98
            && ndc.z >= 0.0
            && ndc.z <= 1.0
        ) {
            return vec4<f32>(uv, ndc.z, f32(c));
        }
    }
    return vec4<f32>(0.0, 0.0, 0.0, -1.0);
}

fn sample_cascade_pcf(
    cascade: u32,
    uv: vec2<f32>,
    depth: f32,
    filter_mode: u32,
) -> f32 {
    let dims = vec2<f32>(textureDimensions(t_csm_shadow));
    let inv_dims = 1.0 / max(dims, vec2<f32>(1.0));
    let layer = i32(cascade);
    if (filter_mode == 0u) {
        let o = inv_dims * 0.5;
        let s0 = textureSampleCompareLevel(t_csm_shadow, s_shadow_cmp, uv + vec2<f32>(-o.x, -o.y), layer, depth);
        let s1 = textureSampleCompareLevel(t_csm_shadow, s_shadow_cmp, uv + vec2<f32>(o.x, -o.y), layer, depth);
        let s2 = textureSampleCompareLevel(t_csm_shadow, s_shadow_cmp, uv + vec2<f32>(-o.x, o.y), layer, depth);
        let s3 = textureSampleCompareLevel(t_csm_shadow, s_shadow_cmp, uv + vec2<f32>(o.x, o.y), layer, depth);
        return (s0 + s1 + s2 + s3) * 0.25;
    }
    if (filter_mode == 1u) {
        // Crisp world-stable deterministic 3×3 Tent PCF (zero screen-space noise boiling).
        let o = inv_dims * 0.85;
        let s00 = textureSampleCompareLevel(t_csm_shadow, s_shadow_cmp, uv + vec2<f32>(-o.x, -o.y), layer, depth);
        let s10 = textureSampleCompareLevel(t_csm_shadow, s_shadow_cmp, uv + vec2<f32>( 0.0, -o.y), layer, depth);
        let s20 = textureSampleCompareLevel(t_csm_shadow, s_shadow_cmp, uv + vec2<f32>( o.x, -o.y), layer, depth);
        let s01 = textureSampleCompareLevel(t_csm_shadow, s_shadow_cmp, uv + vec2<f32>(-o.x,  0.0), layer, depth);
        let s11 = textureSampleCompareLevel(t_csm_shadow, s_shadow_cmp, uv, layer, depth);
        let s21 = textureSampleCompareLevel(t_csm_shadow, s_shadow_cmp, uv + vec2<f32>( o.x,  0.0), layer, depth);
        let s02 = textureSampleCompareLevel(t_csm_shadow, s_shadow_cmp, uv + vec2<f32>(-o.x,  o.y), layer, depth);
        let s12 = textureSampleCompareLevel(t_csm_shadow, s_shadow_cmp, uv + vec2<f32>( 0.0,  o.y), layer, depth);
        let s22 = textureSampleCompareLevel(t_csm_shadow, s_shadow_cmp, uv + vec2<f32>( o.x,  o.y), layer, depth);
        return (s00 + s20 + s02 + s22 + 2.0 * (s10 + s01 + s21 + s12) + 4.0 * s11) * (1.0 / 16.0);
    }
    // Crisp world-stable fixed-orientation 12-tap Poisson PCF.
    let radius = inv_dims * 1.1;
    var sum = 0.0;
    for (var i = 0u; i < 12u; i = i + 1u) {
        sum = sum + textureSampleCompareLevel(
            t_csm_shadow,
            s_shadow_cmp,
            uv + POISSON_12[i] * radius,
            layer,
            depth,
        );
    }
    return sum * (1.0 / 12.0);
}

fn sample_csm_shadow(
    world_pos: vec3<f32>,
    world_norm: vec3<f32>,
    light_dir: vec3<f32>,
    is_foliage_or_ds: bool,
) -> f32 {
    if (shadow.shadow_meta.z == 0u || shadow.shadow_params.x <= 0.001) {
        return 1.0;
    }
    let cam_dist = length(world_pos - shadow.shadow_cam_pos.xyz);
    let fade_start = shadow.shadow_cam_pos.w;
    let fade_end = shadow.shadow_params.y;
    if (cam_dist >= fade_end) {
        return 1.0;
    }
    let dist_fade = 1.0 - smoothstep(fade_start, max(fade_end, fade_start + 0.01), cam_dist);

    let sel = select_csm_cascade(world_pos);
    if (sel.w < 0.0) {
        return 1.0;
    }
    let c = u32(sel.w);
    let l_len = length(light_dir);
    let l_vec = select(vec3<f32>(0.0, 0.0, 1.0), -light_dir / l_len, l_len > 1e-6);
    let ndotl_raw = dot(world_norm, l_vec);
    let slope_factor = clamp(1.0 - abs(ndotl_raw), 0.15, 1.0);
    let bias_mul = select(1.0, shadow.shadow_params.w, is_foliage_or_ds);

    let texel_c = shadow.cascade_texel_size[c];
    let n_bias_c = shadow.shadow_params.z * texel_c * slope_factor * bias_mul;
    let clip_c = shadow.light_view_proj[c] * vec4<f32>(world_pos + world_norm * n_bias_c, 1.0);
    let ndc_c = clip_c.xyz / max(clip_c.w, 1e-6);
    let uv_c = vec2<f32>(ndc_c.x * 0.5 + 0.5, 0.5 - ndc_c.y * 0.5);
    // Near cascades (0..1) use full configured filter (4/9/12-tap); far cascades (2..3)
    // and secondary border-blend taps use fast 4-tap hardware PCF (visually identical at
    // distance while cutting shadow texture bandwidth by up to 3x).
    let near_filter = select(0u, shadow.shadow_meta.y, c < 2u);
    var vis = sample_cascade_pcf(
        c,
        clamp(uv_c, vec2<f32>(0.001), vec2<f32>(0.999)),
        clamp(ndc_c.z, 0.0, 1.0),
        near_filter,
    );

    let edge = max(abs(sel.x - 0.5), abs(sel.y - 0.5));
    let count = min(shadow.shadow_meta.x, 4u);
    if (edge > 0.42 && c + 1u < count) {
        let c_next = c + 1u;
        let texel_n = shadow.cascade_texel_size[c_next];
        let n_bias_n = shadow.shadow_params.z * texel_n * slope_factor * bias_mul;
        let clip_n = shadow.light_view_proj[c_next] * vec4<f32>(world_pos + world_norm * n_bias_n, 1.0);
        let ndc_n = clip_n.xyz / max(clip_n.w, 1e-6);
        let uv_n = vec2<f32>(ndc_n.x * 0.5 + 0.5, 0.5 - ndc_n.y * 0.5);
        if (
            uv_n.x >= 0.01
            && uv_n.x <= 0.99
            && uv_n.y >= 0.01
            && uv_n.y <= 0.99
            && ndc_n.z >= 0.0
            && ndc_n.z <= 1.0
        ) {
            let vis_n = sample_cascade_pcf(c_next, uv_n, ndc_n.z, 0u);
            let blend = smoothstep(0.42, 0.48, edge);
            vis = mix(vis, vis_n, blend);
        }
    }

    let eff_strength = shadow.shadow_params.x * dist_fade;
    return mix(1.0, vis, eff_strength);
}

fn sample_spot_shadow_raw(
    slot_idx: u32,
    world_pos: vec3<f32>,
    geom_norm: vec3<f32>,
    ndotl_raw: f32,
    clip_xy: vec2<f32>,
    is_foliage_or_ds: bool,
) -> f32 {
    if (
        spot_shadow.spot_meta.z == 0u
        || slot_idx >= 16u
        || (spot_shadow.spot_meta.x & (1u << slot_idx)) == 0u
    ) {
        return 1.0;
    }
    let slot = spot_shadow.slots[slot_idx];
    let clip0 = slot.light_view_proj * vec4<f32>(world_pos, 1.0);
    if (clip0.w <= 1e-4) {
        return 1.0;
    }
    // Scale normal + depth bias smoothly with grazing slope (`1 - NdotL`) and PCF kernel reach
    // so shallow-angle headlights never self-shadow ("staircase" bands) across flat/curved asphalt
    // while upright blockers (vehicles, poles, walls) keep crisp grounded shadows.
    let slope = clamp(1.0 - max(ndotl_raw, 0.0), 0.15, 1.0);
    let pcf_reach = max(slot.bias_params.z * 0.75, 0.75);
    let n_bias_texels = select(1.0 + (pcf_reach + 0.6) * slope, 0.6, is_foliage_or_ds);
    let n_bias = clamp(clip0.w * slot.bias_params.x * n_bias_texels, 0.02, 0.45);
    let clip = slot.light_view_proj * vec4<f32>(world_pos + geom_norm * n_bias, 1.0);
    if (clip.w <= 1e-4) {
        return 1.0;
    }
    let ndc = clip.xyz / clip.w;
    if (ndc.z <= 0.0 || ndc.z >= 1.0) {
        return 1.0;
    }
    let uv_raw = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (uv_raw.x < 0.0 || uv_raw.x > 1.0 || uv_raw.y < 0.0 || uv_raw.y > 1.0) {
        return 1.0;
    }
    let margin = (slot.bias_params.z + 0.5) * slot.bias_params.w;
    let uv_tile = clamp(uv_raw, vec2<f32>(margin), vec2<f32>(1.0 - margin));
    let uv_atlas = slot.uv_rect.xy + uv_tile * slot.uv_rect.zw;
    let cmp_depth = clamp(ndc.z - slot.bias_params.y * (1.0 + 2.0 * slope), 0.0, 1.0);
    let texel_atlas = slot.bias_params.w * slot.uv_rect.zw;

    var vis = 1.0;
    // Use fast 4-tap PCF on Low/Medium or beyond 35 m from the spotlight origin where cone
    // attenuation has already softened edges, reserving 9-tap Poisson for close headlights.
    if (spot_shadow.spot_meta.y == 0u || clip0.w > 35.0) {
        let o = texel_atlas * 0.5;
        let s0 = textureSampleCompareLevel(t_spot_shadow_atlas, s_shadow_cmp, uv_atlas + vec2<f32>(-o.x, -o.y), cmp_depth);
        let s1 = textureSampleCompareLevel(t_spot_shadow_atlas, s_shadow_cmp, uv_atlas + vec2<f32>(o.x, -o.y), cmp_depth);
        let s2 = textureSampleCompareLevel(t_spot_shadow_atlas, s_shadow_cmp, uv_atlas + vec2<f32>(-o.x, o.y), cmp_depth);
        let s3 = textureSampleCompareLevel(t_spot_shadow_atlas, s_shadow_cmp, uv_atlas + vec2<f32>(o.x, o.y), cmp_depth);
        vis = (s0 + s1 + s2 + s3) * 0.25;
    } else {
        // World-stable deterministic 3×3 Tent PCF (zero screen-space noise boiling on thin poles).
        let o = texel_atlas * max(slot.bias_params.z * 0.75, 0.75);
        let s00 = textureSampleCompareLevel(t_spot_shadow_atlas, s_shadow_cmp, uv_atlas + vec2<f32>(-o.x, -o.y), cmp_depth);
        let s10 = textureSampleCompareLevel(t_spot_shadow_atlas, s_shadow_cmp, uv_atlas + vec2<f32>( 0.0, -o.y), cmp_depth);
        let s20 = textureSampleCompareLevel(t_spot_shadow_atlas, s_shadow_cmp, uv_atlas + vec2<f32>( o.x, -o.y), cmp_depth);
        let s01 = textureSampleCompareLevel(t_spot_shadow_atlas, s_shadow_cmp, uv_atlas + vec2<f32>(-o.x,  0.0), cmp_depth);
        let s11 = textureSampleCompareLevel(t_spot_shadow_atlas, s_shadow_cmp, uv_atlas, cmp_depth);
        let s21 = textureSampleCompareLevel(t_spot_shadow_atlas, s_shadow_cmp, uv_atlas + vec2<f32>( o.x,  0.0), cmp_depth);
        let s02 = textureSampleCompareLevel(t_spot_shadow_atlas, s_shadow_cmp, uv_atlas + vec2<f32>(-o.x,  o.y), cmp_depth);
        let s12 = textureSampleCompareLevel(t_spot_shadow_atlas, s_shadow_cmp, uv_atlas + vec2<f32>( 0.0,  o.y), cmp_depth);
        let s22 = textureSampleCompareLevel(t_spot_shadow_atlas, s_shadow_cmp, uv_atlas + vec2<f32>( o.x,  o.y), cmp_depth);
        vis = (s00 + s20 + s02 + s22 + 2.0 * (s10 + s01 + s21 + s12) + 4.0 * s11) * (1.0 / 16.0);
    }
    return vis;
}

fn eval_ggx_spec(
    n_vec: vec3<f32>,
    v_vec: vec3<f32>,
    l_vec: vec3<f32>,
    roughness: f32,
    metallic: f32,
    albedo: vec3<f32>,
    light_rgb: vec3<f32>,
) -> vec3<f32> {
    let ndotl = max(dot(n_vec, l_vec), 0.0);
    if (ndotl <= 0.0) {
        return vec3<f32>(0.0);
    }
    let ndotv = max(dot(n_vec, v_vec), 1e-4);
    let h_raw = v_vec + l_vec;
    let h_len = length(h_raw);
    if (h_len <= 1e-5) {
        return vec3<f32>(0.0);
    }
    let h_vec = h_raw / h_len;
    let ndoth = max(dot(n_vec, h_vec), 0.0);
    let vdoth = max(dot(v_vec, h_vec), 0.0);

    let alpha = max(roughness * roughness, 0.025);
    let a2 = alpha * alpha;
    let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
    let d_term = a2 / (3.14159265 * max(denom * denom, 1e-6));

    let k = (roughness + 1.0) * (roughness + 1.0) * 0.125;
    let gv = ndotv / (ndotv * (1.0 - k) + k);
    let gl = ndotl / (ndotl * (1.0 - k) + k);
    let g_term = gv * gl;

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let f_term = f0 + (vec3<f32>(1.0) - f0) * schlick_pow5(1.0 - vdoth);
    let spec_brdf = (d_term * g_term * f_term) / max(4.0 * ndotv * ndotl, 1e-4);
    return min(spec_brdf * ndotl * light_rgb, vec3<f32>(8.0));
}

struct SingleLightOut {
    diff: vec3<f32>,
    spec: vec3<f32>,
};

fn eval_single_light(
    l: GpuLight,
    world_pos: vec3<f32>,
    world_norm: vec3<f32>,
    geom_norm: vec3<f32>,
    view_dir: vec3<f32>,
    clip_xy: vec2<f32>,
    mat_diff: vec3<f32>,
    mat_amb: vec3<f32>,
    spec_albedo: vec3<f32>,
    eff_roughness: f32,
    metallic: f32,
    ggx_on: bool,
    modern: bool,
    is_foliage: bool,
    is_foliage_or_ds: bool,
    dir_shadow: f32,
    can_receive_spot: bool,
    last_spot_slot: ptr<function, i32>,
    last_spot_raw_vis: ptr<function, f32>,
) -> SingleLightOut {
    let lt = u32(l.spot_dir_type.w + 0.5);
    if (lt == 3u) {
        let dir = l.pos_dir.xyz;
        let l_len = length(dir);
        let l_vec = select(vec3<f32>(0.0, 0.0, 1.0), -dir / l_len, l_len > 1e-6);
        let ndotl_raw = dot(world_norm, l_vec);
        let ndotl = select(
            max(ndotl_raw, 0.0),
            clamp((ndotl_raw + 0.5) * (1.0 / 1.5), 0.0, 1.0),
            modern && is_foliage,
        );
        var spec = vec3<f32>(0.0);
        if (REFLECTIONS_ON && ggx_on && !is_foliage && ndotl_raw > 0.0) {
            spec = eval_ggx_spec(
                world_norm,
                view_dir,
                l_vec,
                eff_roughness,
                metallic,
                spec_albedo,
                l.diffuse.rgb * dir_shadow,
            );
        }
        let diff = l.ambient.rgb * mat_amb + (ndotl * dir_shadow) * l.diffuse.rgb * mat_diff;
        return SingleLightOut(diff, spec);
    }

    let to_light = l.pos_dir.xyz - world_pos;
    let dist = length(to_light);
    let range = l.atten_range.w;
    if (range > 0.0 && dist > range) {
        return SingleLightOut(vec3<f32>(0.0), vec3<f32>(0.0));
    }
    let l_vec = select(vec3<f32>(0.0, 0.0, 1.0), to_light / dist, dist > 1e-5);
    let denom = l.atten_range.x
        + l.atten_range.y * dist
        + l.atten_range.z * dist * dist;
    var att = select(1.0, 1.0 / denom, denom > 1e-6);
    if (modern && range > 0.0) {
        let r_norm = clamp(dist / max(range, 1e-3), 0.0, 1.0);
        let win = max(1.0 - r_norm * r_norm, 0.0);
        att = att * win * win;
    }
    if (lt == 2u) {
        let rho = dot(-l_vec, l.spot_dir_type.xyz);
        let cos_half_theta = l.spot_params.x;
        let cos_half_phi = l.spot_params.y;
        let falloff = l.spot_params.z;
        var spot = 0.0;
        if (rho > cos_half_theta) {
            spot = 1.0;
        } else if (rho > cos_half_phi) {
            let t = clamp(
                (rho - cos_half_phi) / max(cos_half_theta - cos_half_phi, 1e-6),
                0.0,
                1.0,
            );
            if (falloff <= 0.0) {
                spot = 1.0;
            } else if (abs(falloff - 1.0) < 1e-4) {
                spot = t;
            } else {
                spot = pow(t, falloff);
            }
        }
        if (spot <= 0.0) {
            return SingleLightOut(vec3<f32>(0.0), vec3<f32>(0.0));
        }
        att = att * spot;
    }
    let ndotl_raw = dot(world_norm, l_vec);
    var ndotl = max(ndotl_raw, 0.0);
    if (modern) {
        if (is_foliage) {
            ndotl = clamp((ndotl_raw + 0.5) * (1.0 / 1.5), 0.0, 1.0);
        } else if (l.spot_params.w > 0.0) {
            // Smooth wrapped Lambert for grazing-angle vehicle headlights/taillights/sirens:
            // eliminates hard dark cliffs on road cambers, banked curves, crests, and slopes.
            let w = l.spot_params.w;
            ndotl = clamp((ndotl_raw + w) / (1.0 + w), 0.0, 1.0);
        }
    }
    let has_amb = max(l.ambient.r, max(l.ambient.g, l.ambient.b)) > 0.001;
    if (ndotl <= 0.0 && !has_amb) {
        return SingleLightOut(vec3<f32>(0.0), vec3<f32>(0.0));
    }
    var light_shadow = 1.0;
    if (SHADOWS_ON && SHADING_MODE == 2u && can_receive_spot && ndotl > 0.0 && l.pos_dir.w >= 0.0 && l.ambient.w > 0.001) {
        let slot_i = i32(l.pos_dir.w + 0.5);
        var raw_vis = *last_spot_raw_vis;
        if (slot_i != *last_spot_slot) {
            raw_vis = sample_spot_shadow_raw(
                u32(slot_i),
                world_pos,
                geom_norm,
                dot(geom_norm, l_vec),
                clip_xy,
                is_foliage_or_ds,
            );
            *last_spot_slot = slot_i;
            *last_spot_raw_vis = raw_vis;
        }
        light_shadow = mix(1.0, raw_vis, l.ambient.w);
    }
    var spec = vec3<f32>(0.0);
    if (REFLECTIONS_ON && ggx_on && !is_foliage && ndotl_raw > 0.0) {
        spec = eval_ggx_spec(
            world_norm,
            view_dir,
            l_vec,
            eff_roughness,
            metallic,
            spec_albedo,
            l.diffuse.rgb * (att * light_shadow),
        );
    }
    let diff = att * (l.ambient.rgb * mat_amb + (ndotl * light_shadow) * l.diffuse.rgb * mat_diff);
    return SingleLightOut(diff, spec);
}

fn frag_view_z(world_pos: vec3<f32>) -> f32 {
    return frame.view[0].z * world_pos.x
        + frame.view[1].z * world_pos.y
        + frame.view[2].z * world_pos.z
        + frame.view[3].z;
}

fn frag_cluster_coords(clip_xy: vec2<f32>, view_z: f32) -> vec3<u32> {
    let rel_x = clamp(
        (clip_xy.x - frame.cluster_view_rect.x) / max(frame.cluster_view_rect.z, 1.0),
        0.0,
        0.999999,
    );
    let rel_y = clamp(
        (clip_xy.y - frame.cluster_view_rect.y) / max(frame.cluster_view_rect.w, 1.0),
        0.0,
        0.999999,
    );
    let cx = u32(rel_x * f32(CLUSTER_DIM_X));
    let cy = u32(rel_y * f32(CLUSTER_DIM_Y));
    let z_f = clamp(
        log(max(view_z, frame.cluster_z_params.x)) * frame.cluster_z_params.z
            + frame.cluster_z_params.w,
        0.0,
        f32(CLUSTER_DIM_Z - 1u),
    );
    let cz = u32(z_f);
    return vec3<u32>(cx, cy, cz);
}

fn heatmap_color(cnt: u32) -> vec3<f32> {
    if (cnt == 0u) {
        return vec3<f32>(0.03, 0.06, 0.16);
    }
    if (cnt >= CLUSTER_MAX_LIGHTS) {
        return vec3<f32>(0.95, 0.15, 0.95);
    }
    if (cnt <= 2u) {
        return vec3<f32>(0.04, 0.42, 0.24);
    }
    if (cnt <= 5u) {
        return vec3<f32>(0.30, 0.72, 0.14);
    }
    if (cnt <= 10u) {
        return vec3<f32>(0.88, 0.72, 0.08);
    }
    if (cnt <= 18u) {
        return vec3<f32>(0.96, 0.34, 0.05);
    }
    return vec3<f32>(0.95, 0.08, 0.42);
}

struct LitResult {
    color: vec4<f32>,
    spec: vec3<f32>,
    dir_shadow: f32,
};

fn eval_per_pixel_lights(
    v_color_lin: vec4<f32>,
    t0_rgb: vec3<f32>,
    world_pos: vec3<f32>,
    world_norm: vec3<f32>,
    geom_norm: vec3<f32>,
    view_dir: vec3<f32>,
    eff_roughness: f32,
    metallic: f32,
    ggx_on: bool,
    clip_xy: vec2<f32>,
    view_z: f32,
    light_offset: u32,
    light_count: u32,
    is_foliage: bool,
    is_water: bool,
    can_receive_csm: bool,
    can_receive_spot: bool,
    is_foliage_or_ds: bool,
    ao: f32,
) -> LitResult {
    let diff_src = mat.flags1.x & 0xFu;
    let amb_src = (mat.flags1.x >> 4u) & 0xFu;
    let emis_src = (mat.flags1.x >> 8u) & 0xFu;
    let mat_diff = pick_mat_source(diff_src, mat.mat_diffuse, v_color_lin);
    let mat_amb = pick_mat_source(amb_src, mat.mat_ambient, v_color_lin);
    let mat_amb_ao = mat_amb.rgb * ao;
    let mat_emis = pick_mat_source(emis_src, mat.mat_emissive, v_color_lin);
    let spec_albedo = clamp(t0_rgb * mat_diff.rgb, vec3<f32>(0.0), vec3<f32>(1.0));

    var last_spot_slot: i32 = -1;
    var last_spot_raw_vis: f32 = 1.0;

    if (SHADING_MODE == 1u) {
        var accum = mat_emis.rgb + frame.ambient_color.rgb * mat_amb_ao;
        var spec_accum = vec3<f32>(0.0);
        let count = min(light_count, 8u);
        var applied_dir_shadow = false;
        var primary_dir_shadow = 1.0;
        for (var i = 0u; i < count; i = i + 1u) {
            let l = lights[light_offset + i];
            var dir_shadow = 1.0;
            if (SHADOWS_ON && can_receive_csm && !applied_dir_shadow && u32(l.spot_dir_type.w + 0.5) == 3u) {
                applied_dir_shadow = true;
                let dir_max = max(l.diffuse.r, max(l.diffuse.g, l.diffuse.b));
                let l_len = length(l.pos_dir.xyz);
                let l_vec = select(vec3<f32>(0.0, 0.0, 1.0), -l.pos_dir.xyz / l_len, l_len > 1e-6);
                let faces_dir = dot(world_norm, l_vec) > 0.0;
                if (is_water || (dir_max > 0.002 && faces_dir)) {
                    dir_shadow = sample_csm_shadow(
                        world_pos,
                        world_norm,
                        l.pos_dir.xyz,
                        is_foliage_or_ds,
                    );
                    primary_dir_shadow = dir_shadow;
                }
            }
            let lr = eval_single_light(
                l,
                world_pos,
                world_norm,
                geom_norm,
                view_dir,
                clip_xy,
                mat_diff.rgb,
                mat_amb_ao,
                spec_albedo,
                eff_roughness,
                metallic,
                ggx_on,
                false,
                is_foliage,
                is_foliage_or_ds,
                dir_shadow,
                false,
                &last_spot_slot,
                &last_spot_raw_vis,
            );
            accum = accum + lr.diff;
            spec_accum = spec_accum + lr.spec;
        }
        return LitResult(
            vec4<f32>(max(accum, vec3<f32>(0.0)), clamp(mat_diff.a, 0.0, 1.0)),
            max(spec_accum, vec3<f32>(0.0)),
            primary_dir_shadow,
        );
    }

    // Modern modes (1 = ClusteredForward, 2 = ForwardHemi): hemisphere ambient + global dir lights.
    let hemi_t = clamp(dot(world_norm, frame.hemi_up.xyz) * 0.5 + 0.5, 0.0, 1.0);
    let hemi_amb = mix(frame.ground_ambient.rgb, frame.ambient_color.rgb, hemi_t);
    var accum = mat_emis.rgb + hemi_amb * mat_amb_ao;
    var spec_accum = vec3<f32>(0.0);

    let dir_off = frame.cluster_meta.y;
    let dir_cnt = min(frame.cluster_meta.z, 8u);
    var primary_dir_shadow = 1.0;
    for (var d = 0u; d < dir_cnt; d = d + 1u) {
        let l = lights[dir_off + d];
        var dir_shadow = 1.0;
        if (SHADOWS_ON && d == 0u && can_receive_csm && SHADING_MODE == 2u) {
            let dir_max = max(l.diffuse.r, max(l.diffuse.g, l.diffuse.b));
            let l_len = length(l.pos_dir.xyz);
            let l_vec = select(vec3<f32>(0.0, 0.0, 1.0), -l.pos_dir.xyz / l_len, l_len > 1e-6);
            let ndotl_raw = dot(world_norm, l_vec);
            let receives_dir = is_foliage || ndotl_raw > 0.0;
            if (is_water || (dir_max > 0.002 && receives_dir)) {
                dir_shadow = sample_csm_shadow(
                    world_pos,
                    world_norm,
                    l.pos_dir.xyz,
                    is_foliage_or_ds,
                );
                primary_dir_shadow = dir_shadow;
            }
        }
        let lr = eval_single_light(
            l,
            world_pos,
            world_norm,
            geom_norm,
            view_dir,
            clip_xy,
            mat_diff.rgb,
            mat_amb.rgb,
            spec_albedo,
            eff_roughness,
            metallic,
            ggx_on,
            true,
            is_foliage,
            is_foliage_or_ds,
            dir_shadow,
            false,
            &last_spot_slot,
            &last_spot_raw_vis,
        );
        accum = accum + lr.diff;
        spec_accum = spec_accum + lr.spec;
    }

    let local_off = frame.cluster_meta.w;
    if (SHADING_MODE == 2u) {
        let cc = frag_cluster_coords(clip_xy, view_z);
        let cidx = (cc.z * CLUSTER_DIM_Y + cc.y) * CLUSTER_DIM_X + cc.x;
        let base = frame.cluster_meta.x + cidx * CLUSTER_STRIDE_WORDS;
        let cnt = min(cluster_data[base], CLUSTER_MAX_LIGHTS);
        for (var i = 0u; i < cnt; i = i + 1u) {
            let l_idx = cluster_data[base + 1u + i];
            let l = lights[local_off + l_idx];
            let lr = eval_single_light(
                l,
                world_pos,
                world_norm,
                geom_norm,
                view_dir,
                clip_xy,
                mat_diff.rgb,
                mat_amb_ao,
                spec_albedo,
                eff_roughness,
                metallic,
                ggx_on,
                true,
                is_foliage,
                is_foliage_or_ds,
                1.0,
                can_receive_spot,
                &last_spot_slot,
                &last_spot_raw_vis,
            );
            accum = accum + lr.diff;
            spec_accum = spec_accum + lr.spec;
        }
    } else {
        let cnt = min(frame.cluster_meta.x, 16u);
        for (var i = 0u; i < cnt; i = i + 1u) {
            let lr = eval_single_light(
                lights[local_off + i],
                world_pos,
                world_norm,
                geom_norm,
                view_dir,
                clip_xy,
                mat_diff.rgb,
                mat_amb_ao,
                spec_albedo,
                eff_roughness,
                metallic,
                false,
                true,
                is_foliage,
                is_foliage_or_ds,
                1.0,
                false,
                &last_spot_slot,
                &last_spot_raw_vis,
            );
            accum = accum + lr.diff;
        }
    }
    return LitResult(
        vec4<f32>(max(accum, vec3<f32>(0.0)), clamp(mat_diff.a, 0.0, 1.0)),
        max(spec_accum, vec3<f32>(0.0)),
        primary_dir_shadow,
    );
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Sample active textures in strictly uniform control flow before any discard.
    let t0_raw = textureSample(t_tex0, s_tex0, in.uv0);
    var t1_raw = vec4<f32>(1.0);
    if (mat.stage0_op.x > 1u && mat.stage1_op.x > 1u) {
        var uv1 = in.uv1;
        if (mat.stage1_planar_refl.z > 0.5) {
            let d = frame.cam_world_pos.xyz - in.world_pos;
            let h_floor = 2.2;
            let diff = d.z - h_floor;
            let dz_eff = h_floor + 0.5 * (diff + sqrt(diff * diff + 1.0));
            uv1 = vec2<f32>(
                0.5 - 0.5 * mat.stage1_planar_refl.x * d.x / dz_eff,
                0.5 - 0.5 * mat.stage1_planar_refl.y * d.y / dz_eff,
            );
        }
        t1_raw = textureSample(t_tex1, s_tex1, uv1);
    }

    let has_tex0 = mat.flags2.x;
    let has_tex1 = mat.flags2.y;
    let t0 = select(vec4<f32>(1.0), t0_raw, has_tex0 != 0u);

    let n_len_base = length(in.world_norm);
    var base_world_norm = select(
        vec3<f32>(0.0, 0.0, 1.0),
        in.world_norm / n_len_base,
        n_len_base > 1e-6,
    );
    let pbr_mask = (mat.flags2.z >> 20u) & 0xFu;
    var pbr_rm_sample = vec4<f32>(1.0);
    var pbr_emissive_sample = vec3<f32>(0.0);
    if (HAS_PBR_MAPS) {
        // Deviation DEV-042: sample optional mod sidecar PBR maps and evaluate screen-space
        // cotangent frame in strictly uniform control flow BEFORE any fragment discard.
        let pbr_n_sample = textureSample(t_pbr_normal, s_tex0, in.uv0);
        pbr_rm_sample = textureSample(t_pbr_rm, s_tex0, in.uv0);
        pbr_emissive_sample = textureSample(t_pbr_emissive, s_tex0, in.uv0).rgb;
        let tbn = cotangent_frame(base_world_norm, in.world_pos, in.uv0);
        if ((pbr_mask & 1u) != 0u) {
            let n_ts_raw = pbr_n_sample.xyz * 2.0 - vec3<f32>(1.0);
            let n_ts_len = length(n_ts_raw);
            let n_ts = select(vec3<f32>(0.0, 0.0, 1.0), n_ts_raw / n_ts_len, n_ts_len > 1e-4);
            let pert = tbn * n_ts;
            let p_len = length(pert);
            if (p_len > 1e-6) {
                base_world_norm = pert / p_len;
            }
        }
    }

    // Early discard of fully transparent cutout / lit alpha-blend pixels BEFORE per-pixel lighting
    // and shadow PCF. Compile-time gated by `MAY_DISCARD` so opaque draws retain full TBDR HSR/Early-Z.
    if (MAY_DISCARD && !ALPHA_TO_COVERAGE) {
        let early_alpha_mode = (mat.flags2.z >> 16u) & 0x3u;
        if (early_alpha_mode != 0u) {
            let early_thresh = select(0.002, mat.stage1_planar_refl.w + (0.25 / 255.0), early_alpha_mode == 1u);
            if (t0.a <= early_thresh) {
                discard;
            }
        }
    }

    let is_sky = (mat.flags2.w & SURFACE_IS_SKY) != 0u;
    let is_water = (mat.flags2.w & SURFACE_IS_WATER) != 0u;
    let is_foliage = (mat.flags2.w & SURFACE_IS_FOLIAGE) != 0u;
    let is_foliage_or_ds = (mat.flags2.w & (SURFACE_IS_FOLIAGE | SURFACE_DOUBLE_SIDED)) != 0u;
    let raw_mode = frame.frame_flags.w & 0xFFu;
    let eff_mode = select(raw_mode, 0u, is_sky || mat.flags0.x != 0u);
    let base_receives_shadow = eff_mode != 2u
        && !is_sky
        && mat.flags0.x == 0u
        && (mat.flags2.w & SURFACE_RECEIVES_SHADOW) != 0u;
    let can_receive_csm = SHADOWS_ON && base_receives_shadow && shadow.shadow_meta.z != 0u;
    let can_receive_spot = SHADOWS_ON && SHADING_MODE == 2u && base_receives_shadow && spot_shadow.spot_meta.z != 0u;
    let view_z = select(0.0, frag_view_z(in.world_pos), SHADING_MODE == 2u || DEBUG_VIEW_ON);

    var base_roughness = clamp(mat.pbr_params.x, 0.04, 1.0);
    var metallic = clamp(mat.pbr_params.y, 0.0, 1.0);
    if (HAS_PBR_MAPS) {
        if ((pbr_mask & 2u) != 0u) {
            base_roughness = clamp(pbr_rm_sample.r, 0.04, 1.0);
        }
        if ((pbr_mask & 4u) != 0u) {
            metallic = clamp(pbr_rm_sample.g, 0.0, 1.0);
        }
    }
    let clearcoat = clamp(mat.pbr_params.z, 0.0, 1.0);
    let refl_flags = (frame.frame_flags.w >> 16u) & 0xFFu;
    let post_flags = (frame.frame_flags.w >> 24u) & 0xFFu;
    let ssr_active = (refl_flags & 16u) != 0u;
    let ao_active = (post_flags & POST_FLAG_AO_ACTIVE) != 0u && mat.flags0.x == 0u && !is_sky && eff_mode != 2u;
    var ao = 1.0;
    if (ao_active) {
        let ao_uv = clamp(
            in.clip_pos.xy * vec2<f32>(frame.hud_xform_x.w, frame.hud_xform_y.w),
            vec2<f32>(0.0),
            vec2<f32>(1.0),
        );
        ao = clamp(textureSampleLevel(t_ao, s_env_linear, ao_uv, 0.0).r, 0.28, 1.0);
    }
    let debug_uv = clamp(
        in.clip_pos.xy * vec2<f32>(frame.hud_xform_x.w, frame.hud_xform_y.w),
        vec2<f32>(0.0),
        vec2<f32>(0.999999),
    );
    let debug_view_id = select(
        0u,
        resolve_debug_tile_view(frame.debug_tiles, (frame.frame_flags.w >> 8u) & 0xFFu, debug_uv),
        DEBUG_VIEW_ON,
    );
    let force_puddle_eval = DEBUG_VIEW_ON && (debug_view_id == 5u || debug_view_id == 6u || debug_view_id == 7u);

    var wet_eval = WetSurfaceEval(base_world_norm, base_roughness, 0.0, 1.0, 0.0);
    if ((REFLECTIONS_ON || force_puddle_eval) && mat.flags0.x == 0u && !is_sky) {
        wet_eval = eval_wet_surface(
            in.world_pos,
            base_world_norm,
            base_roughness,
            mat.flags2.w,
            frame.cam_world_pos.xyz,
            frame.frame_meta.y,
            frame.frame_meta.w,
            frame.frame_meta.x,
            refl_flags,
            force_puddle_eval,
        );
    }

    var view_dir = vec3<f32>(0.0, 0.0, 1.0);
    if (REFLECTIONS_ON && mat.flags0.x == 0u && !is_sky) {
        let to_cam = frame.cam_world_pos.xyz - in.world_pos;
        let tc_len = length(to_cam);
        view_dir = select(vec3<f32>(0.0, 0.0, 1.0), to_cam / tc_len, tc_len > 1e-5);
    }
    let ggx_on = REFLECTIONS_ON && ((refl_flags & 8u) != 0u) && mat.flags0.x == 0u && !is_sky;

    var lit_diffuse = in.v_color_lin;
    var lit_spec = vec3<f32>(0.0);
    var primary_dir_shadow = 1.0;
    if (SHADING_MODE != 0u && mat.flags0.z != 0u) {
        let lit = eval_per_pixel_lights(
            in.v_color_lin,
            t0.rgb,
            in.world_pos,
            wet_eval.eff_normal,
            base_world_norm,
            view_dir,
            wet_eval.eff_roughness,
            metallic,
            ggx_on,
            in.clip_pos.xy,
            view_z,
            in.light_offset,
            in.light_count,
            is_foliage,
            is_water,
            can_receive_csm,
            can_receive_spot,
            is_foliage_or_ds,
            ao,
        );
        lit_diffuse = lit.color;
        lit_spec = lit.spec;
        primary_dir_shadow = lit.dir_shadow;
    }

    var cur = run_stage(mat.stage0_op, lit_diffuse, t0, has_tex0, lit_diffuse);
    if (mat.stage0_op.x > 1u && mat.stage1_op.x > 1u) {
        var t1 = select(vec4<f32>(1.0), t1_raw, has_tex1 != 0u);
        if (SHADOWS_ON && is_water && mat.flags0.z != 0u && can_receive_csm && has_tex1 != 0u) {
            t1 = vec4<f32>(t1.rgb * mix(0.68, 1.0, primary_dir_shadow), t1.a);
        }
        // Deviation DEV-040: modulate cabin windshield `glass_env.txr` (`SelectArg1` `2u`) by
        // sRGB height-shaded raindrop beads in `glass.txr` centered at `0.5` linear (`188/255`).
        if (mat.stage1_op.x == 2u
            && (mat.flags2.w & SURFACE_REFRACTIVE_GLASS) != 0u
            && has_tex0 != 0u
            && has_tex1 != 0u
            && (post_flags & POST_FLAG_ATMOS_FOG) != 0u)
        {
            t1 = vec4<f32>(t1.rgb * (t0.rgb * 2.0), t1.a);
        }
        cur = run_stage(mat.stage1_op, cur, t1, has_tex1, lit_diffuse);
    }
    if (SHADING_MODE == 0u && SHADOWS_ON && is_water && mat.flags0.z == 0u && can_receive_csm) {
        let water_csm = sample_csm_shadow(
            in.world_pos,
            base_world_norm,
            shadow.sun_dir.xyz,
            false,
        );
        primary_dir_shadow = water_csm;
        cur = vec4<f32>(cur.rgb * mix(0.45, 1.0, water_csm), cur.a);
    }

    // Wet-road darkening, Fresnel cubemap IBL, and post-combiner analytic GGX specular.
    if (REFLECTIONS_ON && mat.flags0.x == 0u && !is_sky) {
        if (wet_eval.diffuse_scale < 0.999) {
            cur = vec4<f32>(cur.rgb * wet_eval.diffuse_scale, cur.a);
        }
        if ((refl_flags & 1u) != 0u) {
            let surface_class = (mat.flags2.z >> 24u) & 0xFFu;
            let is_glass = (mat.flags2.w & SURFACE_REFRACTIVE_GLASS) != 0u;
            let is_pbr_metallic = HAS_PBR_MAPS && ((pbr_mask & 4u) != 0u) && metallic > 0.25;
            let is_reflective = ((mat.flags2.w & SURFACE_REFLECTIVE) != 0u) || is_pbr_metallic;
            let is_ssr_road = ssr_active
                && (mat.flags0.z != 0u)
                && !is_water
                && (wet_eval.wet_factor > 0.001)
                && (wet_eval.eff_roughness <= SSR_MAX_ROUGHNESS);
            if (is_ssr_road) {
                // Pass 6 SSR adds `mix(env_col, ssr_hit_rgb, confidence) * base_refl_w`;
                // apply diffuse transmission `(1 - base_refl_w)` here and skip cubemap IBL.
                let ndotv = max(dot(wet_eval.eff_normal, view_dir), 0.0);
                let base_refl_w = compute_wet_road_refl_weight(
                    wet_eval.eff_roughness,
                    wet_eval.wet_factor,
                    wet_eval.puddle_mask,
                    ndotv,
                );
                cur = vec4<f32>(cur.rgb * (1.0 - base_refl_w), cur.a);
            } else if (is_water || wet_eval.wet_factor > 0.001 || is_glass || is_reflective || surface_class == SURFACE_CLASS_CAR_PAINT) {
                let env_mip_max = frame.fog_params.w;
                let n_vec = wet_eval.eff_normal;
                let ndotv = max(dot(n_vec, view_dir), 0.0);
                let fresnel_pow = schlick_pow5(1.0 - ndotv);
                let refl_ws = reflect(-view_dir, n_vec);
                // Z-up world direction -> WebGPU Y-up cube lookup vector.
                let refl_cube = vec3<f32>(refl_ws.x, refl_ws.z, refl_ws.y);
                let env_lod = clamp(wet_eval.eff_roughness * env_mip_max, 0.0, env_mip_max);
                let ssr_only = (frame.debug_tiles.z & 1u) != 0u;
                let env_col = select(
                    textureSampleLevel(t_env_cubemap, s_env_linear, refl_cube, env_lod).rgb * ao,
                    vec3<f32>(0.0),
                    ssr_only,
                );

                if (is_water) {
                    let fresnel = 0.02 + 0.98 * fresnel_pow;
                    let ibl_w = clamp(fresnel * 0.85, 0.04, 0.85) * mix(0.45, 1.0, primary_dir_shadow);
                    cur = vec4<f32>(mix(cur.rgb, env_col, ibl_w), cur.a);
                } else if (wet_eval.wet_factor > 0.001) {
                    // Energy-conserving wetness mix with roughness-damped grazing Fresnel so wet
                    // asphalt reflects sky/lamps naturally without blowing out brighter than the sky.
                    let base_refl_w = compute_wet_road_refl_weight(
                        wet_eval.eff_roughness,
                        wet_eval.wet_factor,
                        wet_eval.puddle_mask,
                        ndotv,
                    );
                    let refl_w = clamp(base_refl_w * mix(0.55, 1.0, primary_dir_shadow), 0.0, 0.85);
                    cur = vec4<f32>(mix(cur.rgb, env_col, refl_w), cur.a);
                } else if (is_glass) {
                    let fresnel = 0.04 + 0.96 * fresnel_pow;
                    cur = vec4<f32>(
                        cur.rgb + env_col * (fresnel * (1.0 - wet_eval.eff_roughness * 0.5) * 0.75 * mix(0.65, 1.0, primary_dir_shadow)),
                        cur.a,
                    );
                } else if (is_reflective) {
                    let f0 = mix(vec3<f32>(0.04), max(cur.rgb, vec3<f32>(0.35)), metallic);
                    let f_vec = f0 + (vec3<f32>(1.0) - f0) * fresnel_pow;
                    let rough_atten = (1.0 - wet_eval.eff_roughness) * (1.0 - wet_eval.eff_roughness);
                    cur = vec4<f32>(
                        cur.rgb + env_col * f_vec * (mix(0.35, 0.85, metallic) * rough_atten * mix(0.60, 1.0, primary_dir_shadow)),
                        cur.a,
                    );
                } else {
                    // Authentic matte/satin default truck paint (`roughness = 0.55`, `clearcoat = 0.0`):
                    // soft rough-mip sky bounce only; opt-in `clearcoat > 0.0` adds a sharper lobe.
                    let fresnel = 0.04 + 0.96 * fresnel_pow;
                    let rough_atten = (1.0 - wet_eval.eff_roughness) * (1.0 - wet_eval.eff_roughness);
                    var paint_ibl = env_col * (fresnel * rough_atten * 0.35);
                    if (clearcoat > 0.001 && !ssr_only) {
                        let cc_env = textureSampleLevel(
                            t_env_cubemap,
                            s_env_linear,
                            refl_cube,
                            clamp(0.08 * env_mip_max, 0.0, env_mip_max),
                        ).rgb;
                        paint_ibl = paint_ibl + cc_env * (fresnel * clearcoat * 0.55 * ao);
                    }
                    cur = vec4<f32>(
                        cur.rgb + paint_ibl * mix(0.65, 1.0, primary_dir_shadow),
                        cur.a,
                    );
                }
            }
        }
        cur = vec4<f32>(cur.rgb + lit_spec, cur.a);
    }
    let has_pbr_emissive = HAS_PBR_MAPS && ((pbr_mask & 8u) != 0u);
    if (has_pbr_emissive && mat.flags0.x == 0u && !is_sky) {
        // Deviation DEV-046: `<= 0.0` defaults to `1.0` (preserving Phase 7.3 `emissive_gain == 0.0`
        // materials verbatim) while positive `(0.0..=8.0]` enables smooth dynamic emissive dimming.
        let em_gain = select(clamp(mat.pbr_params.w, 0.0, 8.0), 1.0, mat.pbr_params.w <= 0.0);
        cur = vec4<f32>(cur.rgb + pbr_emissive_sample * em_gain, cur.a);
    }
    if (
        (post_flags & POST_FLAG_BLOOM_ACTIVE) != 0u
            && !has_pbr_emissive
            && mat.flags0.x == 0u
            && !is_sky
            && (mat.flags2.w & SURFACE_EMISSIVE) != 0u
            && (mat.flags2.w & SURFACE_SRGB_ALPHA_BLEND) == 0u
            && mat.pbr_params.w > 1.0
    ) {
        cur = vec4<f32>(cur.rgb * min(mat.pbr_params.w, 8.0), cur.a);
    }

    let alpha_ref = mat.stage1_planar_refl.w;
    if (ALPHA_TO_COVERAGE) {
        // Keep derivatives in strictly uniform control flow (ALPHA_TO_COVERAGE is an override).
        let alpha_fw = fwidth(cur.a);
        let cov = select(
            clamp((cur.a - alpha_ref) / max(alpha_fw, 1e-4) + 0.5, 0.0, 1.0),
            0.0,
            cur.a <= 0.0,
        );
        cur = vec4<f32>(cur.rgb, cov);
    } else if (MAY_DISCARD) {
        let alpha_test = mat.flags2.z & 0xFFu;
        let alpha_func = (mat.flags2.z >> 8u) & 0xFFu;
        if (alpha_test != 0u && !pass_alpha_func(alpha_func, cur.a, alpha_ref)) {
            discard;
        }
    }
    if (FORCE_OPAQUE_ALPHA) {
        cur = vec4<f32>(cur.rgb, 1.0);
    }

    if (frame.frame_flags.y != 0u) {
        if ((post_flags & POST_FLAG_ATMOS_FOG) != 0u) {
            // Deviation DEV-040: per-pixel Euclidean distance + altitude-attenuated fog converging
            // back to exact `fog_color` by `fog_end` so mountain ridges never pop or seam against sky.
            if (!is_sky && mat.flags0.x == 0u && frame.frame_flags.z != 0u) {
                let eye_dist = length(in.world_pos - frame.cam_world_pos.xyz);
                let fog_start = frame.fog_params.x;
                let fog_end = max(frame.fog_params.y, fog_start + 0.001);
                let dist_norm = clamp((eye_dist - fog_start) / (fog_end - fog_start), 0.0, 1.0);
                let rel_z = max(in.world_pos.z - frame.cam_world_pos.z, 0.0);
                let alt_above = max(in.world_pos.z - 180.0, 0.0);
                let height_scale = clamp(
                    exp(-rel_z * 0.0045) * clamp(1.0 - alt_above * 0.0018, 0.45, 1.0),
                    0.35,
                    1.0,
                );
                let eff_height = mix(height_scale, 1.0, smoothstep(0.65, 1.0, dist_norm));
                var fog_f = 1.0;
                if (frame.frame_flags.z == 1u) {
                    fog_f = clamp(exp(-frame.fog_params.z * eye_dist * eff_height), 0.0, 1.0);
                } else if (frame.frame_flags.z == 2u) {
                    let fd = frame.fog_params.z * eye_dist * eff_height;
                    fog_f = clamp(exp(-(fd * fd)), 0.0, 1.0);
                } else {
                    let base_fog = smoothstep(fog_start, fog_end, eye_dist);
                    fog_f = 1.0 - clamp(base_fog * eff_height, 0.0, 1.0);
                }
                let scatter_w = 0.22 * (4.0 * fog_f * (1.0 - fog_f));
                let fog_rgb = mix(frame.fog_color.rgb, frame.ambient_color.rgb, scatter_w);
                cur = vec4<f32>(mix(fog_rgb, cur.rgb, fog_f), cur.a);
            }
        } else {
            cur = vec4<f32>(mix(frame.fog_color.rgb, cur.rgb, in.fog_factor), cur.a);
        }
    }

    // Transient F11 render debug overlays (0 = Off, 1 = LightClusterHeatmap, 2 = LinearDepth, 3 = ShadowCascades, ...).
    if (DEBUG_VIEW_ON) {
        let debug_view = debug_view_id;
        if (debug_view == 1u) {
            if (eff_mode == 1u) {
                let cc = frag_cluster_coords(in.clip_pos.xy, view_z);
                let cidx = (cc.z * CLUSTER_DIM_Y + cc.y) * CLUSTER_DIM_X + cc.x;
                let base = frame.cluster_meta.x + cidx * CLUSTER_STRIDE_WORDS;
                let cnt = min(cluster_data[base], CLUSTER_MAX_LIGHTS);
                var col = mix(cur.rgb * 0.22, heatmap_color(cnt), 0.78);
                let gx = fract(
                    clamp(
                        (in.clip_pos.x - frame.cluster_view_rect.x) / max(frame.cluster_view_rect.z, 1.0),
                        0.0,
                        1.0,
                    ) * f32(CLUSTER_DIM_X),
                );
                let gy = fract(
                    clamp(
                        (in.clip_pos.y - frame.cluster_view_rect.y) / max(frame.cluster_view_rect.w, 1.0),
                        0.0,
                        1.0,
                    ) * f32(CLUSTER_DIM_Y),
                );
                if (gx < 0.02 || gy < 0.02) {
                    col = col * 0.55;
                }
                cur = vec4<f32>(col, cur.a);
            } else {
                cur = vec4<f32>(cur.rgb * 0.25, cur.a);
            }
        } else if (debug_view == 2u && mat.flags0.x == 0u) {
            let z_slice = clamp(
                log(max(view_z, frame.cluster_z_params.x)) * frame.cluster_z_params.z
                    + frame.cluster_z_params.w,
                0.0,
                f32(CLUSTER_DIM_Z),
            );
            var z_norm = z_slice / f32(CLUSTER_DIM_Z);
            if (fract(z_slice) < 0.04) {
                z_norm = z_norm * 0.72;
            }
            cur = vec4<f32>(vec3<f32>(z_norm), cur.a);
        } else if (
            debug_view == 3u
                && mat.flags0.x == 0u
                && !is_sky
                && eff_mode != 2u
                && (mat.flags2.w & SURFACE_RECEIVES_SHADOW) != 0u
        ) {
            var tint = vec3<f32>(0.12, 0.20, 0.45);
            if (SHADOWS_ON && shadow.shadow_meta.z != 0u) {
                let sel = select_csm_cascade(in.world_pos);
                if (sel.w >= 0.0) {
                    let c = u32(sel.w);
                    if (c == 0u) {
                        tint = vec3<f32>(0.15, 0.85, 0.25);
                    } else if (c == 1u) {
                        tint = vec3<f32>(0.95, 0.85, 0.15);
                    } else if (c == 2u) {
                        tint = vec3<f32>(0.98, 0.45, 0.10);
                    } else {
                        tint = vec3<f32>(0.85, 0.18, 0.85);
                    }
                }
            }
            let lum = dot(cur.rgb, vec3<f32>(0.299, 0.587, 0.114));
            cur = vec4<f32>(mix(vec3<f32>(lum * 0.45), tint, 0.72), cur.a);
        } else if (debug_view == 5u && mat.flags0.x == 0u && !is_sky) {
            let lum = dot(cur.rgb, vec3<f32>(0.299, 0.587, 0.114));
            let base_dbg = vec3<f32>(lum * 0.22) + vec3<f32>(0.0, 0.16, 0.08) * wet_eval.wet_factor;
            cur = vec4<f32>(mix(base_dbg, vec3<f32>(0.08, 0.74, 1.0), wet_eval.puddle_mask), cur.a);
        } else if (debug_view == 6u && mat.flags0.x == 0u && !is_sky) {
            cur = vec4<f32>(vec3<f32>(wet_eval.eff_roughness), cur.a);
        } else if (debug_view == 7u && !ssr_active && mat.flags0.x == 0u && !is_sky) {
            cur = vec4<f32>(wet_eval.eff_normal * 0.5 + vec3<f32>(0.5), cur.a);
        } else if (debug_view == 8u && !ssr_active && mat.flags0.x == 0u && !is_sky) {
            let lum = dot(cur.rgb, vec3<f32>(0.299, 0.587, 0.114));
            cur = vec4<f32>(vec3<f32>(0.03, 0.05, 0.12) + vec3<f32>(lum * 0.22), cur.a);
        } else if (debug_view == 9u && mat.flags0.x == 0u && !is_sky) {
            cur = vec4<f32>(vec3<f32>(ao), cur.a);
        }
    }

    if ((mat.flags2.w & SURFACE_SRGB_ALPHA_BLEND) != 0u) {
        // Gentle perceptual alpha curve matching D3D7 sRGB blending over lit/wet roads without
        // crushing low-alpha mist sprites (`RainSpray` alpha ~0.08..0.24) to invisibility.
        cur = vec4<f32>(cur.rgb, cur.a * mix(0.58, 1.0, cur.a));
    }

    return cur;
}
