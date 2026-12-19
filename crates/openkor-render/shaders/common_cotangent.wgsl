// Shared screen-space cotangent frame helper (dpdx/dpdy) for tangent-free normal perturbation
// (puddle ripples in Phase 5, normal maps in Phase 7) with degenerate-UV zero-guard.

fn cotangent_frame(normal_ws: vec3<f32>, pos_ws: vec3<f32>, uv: vec2<f32>) -> mat3x3<f32> {
    let dp1 = dpdx(pos_ws);
    let dp2 = dpdy(pos_ws);
    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);

    let dp2perp = cross(dp2, normal_ws);
    let dp1perp = cross(normal_ws, dp1);
    let t = dp2perp * duv1.x + dp1perp * duv2.x;
    let b = dp2perp * duv1.y + dp1perp * duv2.y;

    let max_len2 = max(dot(t, t), dot(b, b));
    if (max_len2 <= 1e-12) {
        let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(normal_ws.z) < 0.99);
        let fallback_t = normalize(cross(up, normal_ws));
        let fallback_b = cross(normal_ws, fallback_t);
        return mat3x3<f32>(fallback_t, fallback_b, normal_ws);
    }
    let invmax = inverseSqrt(max_len2);
    return mat3x3<f32>(t * invmax, b * invmax, normal_ws);
}
