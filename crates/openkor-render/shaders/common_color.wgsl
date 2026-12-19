// Shared sRGB <-> linear color conversions and ResolveLinear tone-mapping helpers.

fn srgb_to_linear_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.04045) {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_ch(rgb.r),
        srgb_to_linear_ch(rgb.g),
        srgb_to_linear_ch(rgb.b),
    );
}

fn linear_to_srgb_ch(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.0031308) {
        return x * 12.92;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn linear_to_srgb(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        linear_to_srgb_ch(rgb.r),
        linear_to_srgb_ch(rgb.g),
        linear_to_srgb_ch(rgb.b),
    );
}

// Phase 2 ResolveLinear shoulder: strictly identity on [0, k] (k = 0.95 -> sRGB 0..249/255),
// C1 rational rolloff above k mapping 1.0 -> 0.975 linear (252/255 sRGB) and compressing HDR > 1.0.
const RESOLVE_LINEAR_K: f32 = 0.95;

fn resolve_linear_ch(x_in: f32) -> f32 {
    let x = clamp(x_in, 0.0, 65504.0);
    if (x <= RESOLVE_LINEAR_K) {
        return x;
    }
    let over = x - RESOLVE_LINEAR_K;
    let span = 1.0 - RESOLVE_LINEAR_K;
    return RESOLVE_LINEAR_K + span * (over / (span + over));
}

fn resolve_linear_shoulder(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        resolve_linear_ch(rgb.r),
        resolve_linear_ch(rgb.g),
        resolve_linear_ch(rgb.b),
    );
}
