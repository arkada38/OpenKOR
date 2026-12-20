// Optional Desktop Depth + Compact Normal/Roughness Prepass shader (`Rgba8Unorm` + `Depth32Float`).
// - Strictly 0 FRAGMENT SSBOs (binds dedicated 1-entry `prepass_frame_bgl` at @group(0)).
// - Exact `@invariant @builtin(position)` and `frame.proj * (frame.view * world_pos)` + `vp_remap`
//   parity with `scene_3d.wgsl` so Pass 5 depth-equal passes with zero z-fighting.
// - Packing: `.xy = oct_encode(eff_normal) * 0.5 + 0.5`, `.z = eff_roughness (<= 0.45)` ONLY for lit
//   SSR-eligible wet roads else positive `1.0` sentinel, `.w = coverage_alpha`.

override ALPHA_TO_COVERAGE: bool = false;
override MAY_DISCARD: bool = false;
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
    @location(0) uv0: vec2<f32>,
    @location(1) world_pos: vec3<f32>,
    @location(2) world_norm: vec3<f32>,
    @location(3) diff_alpha: f32,
};

fn eval_prepass_stage0_uv(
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

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) instance_idx: u32) -> VsOut {
    let obj = objects[instance_idx];
    var out: VsOut;

    let world_pos = obj.world_matrix * vec4<f32>(in.pos, 1.0);
    out.world_pos = world_pos.xyz;
    let view_pos = frame.view * world_pos;
    var clip = frame.proj * view_pos;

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
    out.uv0 = eval_prepass_stage0_uv(in.uv0, mat.flags1.z, trans0, frame.tex_mat0, view_pos.xyz, view_norm);

    let v_alpha = in.color.a * obj.tint_rgba.a;
    if (mat.flags0.z != 0u) {
        let diff_src = mat.flags1.x & 0xFu;
        let use_vtx = (mat.flags0.w != 0u) && (diff_src == 1u) && (mat.flags0.y != 0u);
        out.diff_alpha = clamp(select(mat.mat_diffuse.a, v_alpha, use_vtx), 0.0, 1.0);
    } else {
        out.diff_alpha = v_alpha;
    }

    clip.x = clip.x * frame.vp_remap.x + clip.w * frame.vp_remap.z;
    clip.y = clip.y * frame.vp_remap.y + clip.w * frame.vp_remap.w;
    out.clip_pos = clip;
    return out;
}

fn fetch_alpha_arg(arg: u32, current_a: f32, tex_a: f32, has_tex: u32, diff_a: f32) -> f32 {
    let src = arg & 0x0Fu;
    var val = current_a;
    if (src == 0u) {
        val = diff_a;
    } else if (src == 1u) {
        val = current_a;
    } else if (src == 2u) {
        val = select(current_a, tex_a, has_tex != 0u);
    } else if (src == 3u) {
        val = mat.tex_factor.a;
    } else if (src == 4u) {
        val = 0.0;
    }
    if ((arg & 0x10u) != 0u) {
        val = 1.0 - val;
    }
    return val;
}

fn eval_prepass_alpha_op(op: u32, a1: f32, a2: f32, diff_a: f32, tex_a: f32, fac_a: f32, cur_a: f32) -> f32 {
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

fn pass_prepass_alpha_func(fn_id: u32, a: f32, ref_a: f32) -> bool {
    if (fn_id == 1u) { return false; }
    if (fn_id == 2u) { return a < ref_a; }
    if (fn_id == 3u) { return abs(a - ref_a) < (0.5 / 255.0); }
    if (fn_id == 4u) { return a <= ref_a + (0.5 / 255.0); }
    if (fn_id == 5u) { return a > ref_a + (0.25 / 255.0); }
    if (fn_id == 6u) { return abs(a - ref_a) >= (0.5 / 255.0); }
    if (fn_id == 7u) { return a >= ref_a - (0.25 / 255.0); }
    return true;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let n_len = length(in.world_norm);
    var base_norm = select(vec3<f32>(0.0, 0.0, 1.0), in.world_norm / n_len, n_len > 1e-6);
    var base_roughness = clamp(mat.pbr_params.x, 0.04, 1.0);
    if (HAS_PBR_MAPS) {
        // Sample mod sidecar PBR normal/roughness and compute cotangent frame in strictly uniform
        // control flow BEFORE any cutout discard so Pass 3 and Pass 5 stay identical.
        let pbr_mask = (mat.flags2.z >> 20u) & 0xFu;
        let pbr_n_sample = textureSample(t_pbr_normal, s_tex0, in.uv0);
        let pbr_rm_sample = textureSample(t_pbr_rm, s_tex0, in.uv0);
        let tbn = cotangent_frame(base_norm, in.world_pos, in.uv0);
        if ((pbr_mask & 1u) != 0u) {
            let n_ts_raw = pbr_n_sample.xyz * 2.0 - vec3<f32>(1.0);
            let n_ts_len = length(n_ts_raw);
            let n_ts = select(vec3<f32>(0.0, 0.0, 1.0), n_ts_raw / n_ts_len, n_ts_len > 1e-4);
            let pert = tbn * n_ts;
            let p_len = length(pert);
            if (p_len > 1e-6) {
                base_norm = pert / p_len;
            }
        }
        if ((pbr_mask & 2u) != 0u) {
            base_roughness = clamp(pbr_rm_sample.r, 0.04, 1.0);
        }
    }

    var cov = 1.0;
    if (ALPHA_TO_COVERAGE || MAY_DISCARD) {
        let t0_raw = textureSample(t_tex0, s_tex0, in.uv0);
        let has_tex0 = mat.flags2.x;
        let t0_a = select(1.0, t0_raw.a, has_tex0 != 0u);
        var cur_a = in.diff_alpha;
        if (mat.stage0_op.x > 1u && mat.stage0_op.z > 1u) {
            let a_arg1 = mat.stage0_op.w & 0xFFu;
            let a_arg2 = (mat.stage0_op.w >> 8u) & 0xFFu;
            let aa1 = fetch_alpha_arg(a_arg1, cur_a, t0_a, has_tex0, in.diff_alpha);
            let aa2 = fetch_alpha_arg(a_arg2, cur_a, t0_a, has_tex0, in.diff_alpha);
            let tex_a = select(cur_a, t0_a, has_tex0 != 0u);
            cur_a = eval_prepass_alpha_op(
                mat.stage0_op.z,
                aa1,
                aa2,
                in.diff_alpha,
                tex_a,
                mat.tex_factor.a,
                cur_a,
            );
        }
        let alpha_ref = mat.stage1_planar_refl.w;
        if (ALPHA_TO_COVERAGE) {
            let alpha_fw = fwidth(cur_a);
            cov = select(
                clamp((cur_a - alpha_ref) / max(alpha_fw, 1e-4) + 0.5, 0.0, 1.0),
                0.0,
                cur_a <= 0.0,
            );
        } else if (MAY_DISCARD) {
            let early_alpha_mode = (mat.flags2.z >> 16u) & 0x3u;
            if (early_alpha_mode != 0u) {
                let early_thresh = select(0.002, alpha_ref + (0.25 / 255.0), early_alpha_mode == 1u);
                if (t0_a <= early_thresh) {
                    discard;
                }
            }
            let alpha_test = mat.flags2.z & 0xFFu;
            let alpha_func = (mat.flags2.z >> 8u) & 0xFFu;
            if (alpha_test != 0u && !pass_prepass_alpha_func(alpha_func, cur_a, alpha_ref)) {
                discard;
            }
        }
    }

    let refl_flags = (frame.frame_flags.w >> 16u) & 0xFFu;
    let is_sky = (mat.flags2.w & SURFACE_IS_SKY) != 0u;

    var wet_eval = WetSurfaceEval(base_norm, base_roughness, 0.0, 1.0, 0.0);
    if (mat.flags0.x == 0u && !is_sky) {
        wet_eval = eval_wet_surface(
            in.world_pos,
            base_norm,
            base_roughness,
            mat.flags2.w,
            frame.cam_world_pos.xyz,
            frame.frame_meta.y,
            frame.frame_meta.w,
            frame.frame_meta.x,
            refl_flags,
            false,
        );
    }

    // Strictly lit SSR-eligible wet roads write eff_roughness (<= 0.45); every other surface
    // writes positive 1.0 sentinel so hardware MSAA resolve never suffers signed cancellation
    // and Chrome/Glass/CarPaint/Water/unlit meshes are never double-reflected by Pass 6 SSR.
    let ssr_road_eligible = (mat.flags0.z != 0u)
        && (wet_eval.wet_factor > 0.001)
        && (wet_eval.eff_roughness <= SSR_MAX_ROUGHNESS);
    let out_rough = select(1.0, wet_eval.eff_roughness, ssr_road_eligible);
    let oct_n = oct_encode(wet_eval.eff_normal) * 0.5 + vec2<f32>(0.5);
    return vec4<f32>(oct_n.x, oct_n.y, out_rough, cov);
}
