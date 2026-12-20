// Shared screen-space cotangent frame helper (dpdx/dpdy) for tangent-free normal perturbation
// (mod normal maps in Phase 7) with WebGPU screen-Y-down / OpenGL-convention (+X right, +Y up)
// top-down PNG UV parity and degenerate-UV zero-guard.

fn cotangent_frame(normal_ws: vec3<f32>, pos_ws: vec3<f32>, uv: vec2<f32>) -> mat3x3<f32> {
    let dp1 = dpdx(pos_ws);
    let dp2 = dpdy(pos_ws);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);

    let det = duv1.x * duv2.y - duv1.y * duv2.x;
    let sgn = select(-1.0, 1.0, det >= 0.0);
    let dp1_t = dp1 - normal_ws * dot(dp1, normal_ws);
    let dp2_t = dp2 - normal_ws * dot(dp2, normal_ws);
    // +T = +dP/du (right in PNG), +B = -dP/dv (up in top-down PNG / OpenGL +Y normal map).
    let t_raw = (dp1_t * duv2.y - dp2_t * duv1.y) * sgn;
    let b_raw = (dp1_t * duv2.x - dp2_t * duv1.x) * sgn;

    let t_len2 = dot(t_raw, t_raw);
    let b_len2 = dot(b_raw, b_raw);
    if (abs(det) <= 1e-16 || t_len2 <= 1e-24 || b_len2 <= 1e-24) {
        let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(normal_ws.z) < 0.99);
        let fallback_t = normalize(cross(up, normal_ws));
        let fallback_b = cross(normal_ws, fallback_t);
        return mat3x3<f32>(fallback_t, fallback_b, normal_ws);
    }
    return mat3x3<f32>(t_raw * inverseSqrt(t_len2), b_raw * inverseSqrt(b_len2), normal_ws);
}
