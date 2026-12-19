// Main 3D linear-HDR scene shader (36-byte Vertex3D, per-pixel 8-light evaluation,
// linear 2-stage combiners without upper [0, 1] clamp, MSAA-only alpha_to_coverage).

override ALPHA_TO_COVERAGE: bool = false;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) color: vec4<f32>,
    @location(3) uv0: vec2<f32>,
    @location(4) uv1: vec2<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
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

fn eval_per_pixel_lights(
    v_color_lin: vec4<f32>,
    world_pos: vec3<f32>,
    world_norm_in: vec3<f32>,
    light_offset: u32,
    light_count: u32,
) -> vec4<f32> {
    let diff_src = mat.flags1.x & 0xFu;
    let amb_src = (mat.flags1.x >> 4u) & 0xFu;
    let emis_src = (mat.flags1.x >> 8u) & 0xFu;
    let mat_diff = pick_mat_source(diff_src, mat.mat_diffuse, v_color_lin);
    let mat_amb = pick_mat_source(amb_src, mat.mat_ambient, v_color_lin);
    let mat_emis = pick_mat_source(emis_src, mat.mat_emissive, v_color_lin);

    let n_len = length(world_norm_in);
    let world_norm = select(vec3<f32>(0.0, 0.0, 1.0), world_norm_in / n_len, n_len > 1e-6);

    var accum = mat_emis.rgb + frame.ambient_color.rgb * mat_amb.rgb;
    let count = min(light_count, 8u);
    for (var i = 0u; i < count; i = i + 1u) {
        let l = lights[light_offset + i];
        let lt = u32(l.spot_dir_type.w + 0.5);
        if (lt == 3u) {
            let dir = l.pos_dir.xyz;
            let l_len = length(dir);
            let l_vec = select(vec3<f32>(0.0, 0.0, 1.0), -dir / l_len, l_len > 1e-6);
            let ndotl = max(dot(world_norm, l_vec), 0.0);
            accum = accum + l.ambient.rgb * mat_amb.rgb + ndotl * l.diffuse.rgb * mat_diff.rgb;
        } else {
            let to_light = l.pos_dir.xyz - world_pos;
            let dist = length(to_light);
            let range = l.atten_range.w;
            if (range <= 0.0 || dist <= range) {
                let l_vec = select(vec3<f32>(0.0, 0.0, 1.0), to_light / dist, dist > 1e-5);
                let denom = l.atten_range.x
                    + l.atten_range.y * dist
                    + l.atten_range.z * dist * dist;
                var att = select(1.0, 1.0 / denom, denom > 1e-6);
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
                        } else {
                            spot = pow(t, falloff);
                        }
                    }
                    att = att * spot;
                }
                let ndotl = max(dot(world_norm, l_vec), 0.0);
                accum = accum + att * (
                    l.ambient.rgb * mat_amb.rgb
                    + ndotl * l.diffuse.rgb * mat_diff.rgb
                );
            }
        }
    }
    return vec4<f32>(max(accum, vec3<f32>(0.0)), clamp(mat_diff.a, 0.0, 1.0));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    // Sample both textures and compute derivatives in strictly uniform control flow before any discard.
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

    let t0_raw = textureSample(t_tex0, s_tex0, in.uv0);
    let t1_raw = textureSample(t_tex1, s_tex1, uv1);

    let has_tex0 = mat.flags2.x;
    let has_tex1 = mat.flags2.y;
    let t0 = select(vec4<f32>(1.0), t0_raw, has_tex0 != 0u);

    var lit_diffuse = in.v_color_lin;
    if (mat.flags0.z != 0u) {
        lit_diffuse = eval_per_pixel_lights(
            in.v_color_lin,
            in.world_pos,
            in.world_norm,
            in.light_offset,
            in.light_count,
        );
    }

    var cur = run_stage(mat.stage0_op, lit_diffuse, t0, has_tex0, lit_diffuse);
    if (mat.stage0_op.x > 1u && mat.stage1_op.x > 1u) {
        let t1 = select(vec4<f32>(1.0), t1_raw, has_tex1 != 0u);
        cur = run_stage(mat.stage1_op, cur, t1, has_tex1, lit_diffuse);
    }

    // Keep derivatives in uniform control flow for MSAA alpha_to_coverage.
    let alpha_fw = fwidth(cur.a);
    let alpha_ref = mat.stage1_planar_refl.w;
    if (ALPHA_TO_COVERAGE) {
        let cov = select(
            clamp((cur.a - alpha_ref) / max(alpha_fw, 1e-4) + 0.5, 0.0, 1.0),
            0.0,
            cur.a <= 0.0,
        );
        cur = vec4<f32>(cur.rgb, cov);
    } else {
        let alpha_test = mat.flags2.z & 0xFFu;
        let alpha_func = (mat.flags2.z >> 8u) & 0xFFu;
        if (alpha_test != 0u && !pass_alpha_func(alpha_func, cur.a, alpha_ref)) {
            discard;
        }
    }

    if (frame.frame_flags.y != 0u) {
        cur = vec4<f32>(mix(frame.fog_color.rgb, cur.rgb, in.fog_factor), cur.a);
    }
    return cur;
}
