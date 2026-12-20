// Depth-aware separable 7-tap bilateral blur for Desktop half-res GTAO (`R8Unorm`).
// Uses dual entry points (`fs_blur_h`, `fs_blur_v`) sharing immutable `GtaoUniforms` (zero UBO hazard).
// Zero SSBOs, zero storage textures; zero weight on sky taps (`depth <= 0.0`).

struct GtaoUniforms {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    dims: vec4<f32>,   // full_w, full_h, ao_w, ao_h
    params: vec4<f32>, // radius_m, fade_start, fade_end, power
};

@group(0) @binding(0) var<uniform> u: GtaoUniforms;
@group(0) @binding(1) var t_ao_src: texture_2d<f32>;
@group(0) @binding(2) var t_depth_1x: texture_depth_2d;

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    return vec4<f32>(pos[idx], 0.0, 1.0);
}

fn linear_view_z(depth: f32) -> f32 {
    let vz = u.inv_proj[2][2] * depth + u.inv_proj[3][2];
    let vw = u.inv_proj[2][3] * depth + u.inv_proj[3][3];
    let denom = select(1e-6, vw, abs(vw) > 1e-6);
    return vz / denom;
}

fn ao_to_full_coord(ao_xy: vec2<i32>, full_dims: vec2<f32>, ao_dims: vec2<f32>, full_max: vec2<i32>) -> vec2<i32> {
    return clamp(
        vec2<i32>((vec2<f32>(ao_xy) + vec2<f32>(0.5)) * (full_dims / ao_dims)),
        vec2<i32>(0),
        full_max,
    );
}

fn run_bilateral_blur(pos_xy: vec2<f32>, axis: vec2<i32>) -> vec4<f32> {
    let full_dims = max(u.dims.xy, vec2<f32>(1.0));
    let ao_dims = max(u.dims.zw, vec2<f32>(1.0));
    let full_max = vec2<i32>(max(i32(full_dims.x) - 1, 0), max(i32(full_dims.y) - 1, 0));
    let ao_max = vec2<i32>(max(i32(ao_dims.x) - 1, 0), max(i32(ao_dims.y) - 1, 0));
    let center_xy = clamp(vec2<i32>(pos_xy), vec2<i32>(0), ao_max);

    let center_full = ao_to_full_coord(center_xy, full_dims, ao_dims, full_max);
    let center_depth = textureLoad(t_depth_1x, center_full, 0);
    let center_ao = textureLoad(t_ao_src, center_xy, 0).r;
    if (center_depth <= 0.0) {
        return vec4<f32>(1.0, 1.0, 1.0, 1.0);
    }
    let center_vz = max(linear_view_z(center_depth), 0.1);
    let inv_depth_sigma = 1.0 / max(center_vz * 0.045, 0.12);

    var offsets = array<i32, 5>(-2, -1, 0, 1, 2);
    var spatial_w = array<f32, 5>(0.12, 0.22, 0.32, 0.22, 0.12);

    var ao_sum = 0.0;
    var w_sum = 0.0;
    for (var k = 0u; k < 5u; k = k + 1u) {
        let tap_xy = clamp(center_xy + axis * offsets[k], vec2<i32>(0), ao_max);
        let tap_full = ao_to_full_coord(tap_xy, full_dims, ao_dims, full_max);
        let tap_depth = textureLoad(t_depth_1x, tap_full, 0);
        if (tap_depth <= 0.0) {
            continue;
        }
        let tap_vz = linear_view_z(tap_depth);
        let dz = abs(tap_vz - center_vz) * inv_depth_sigma;
        let depth_w = exp(-dz * dz);
        let w = spatial_w[k] * depth_w;
        ao_sum = ao_sum + textureLoad(t_ao_src, tap_xy, 0).r * w;
        w_sum = w_sum + w;
    }

    let out_ao = select(center_ao, ao_sum / w_sum, w_sum > 1e-4);
    return vec4<f32>(out_ao, out_ao, out_ao, 1.0);
}

@fragment
fn fs_blur_h(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return run_bilateral_blur(pos.xy, vec2<i32>(1, 0));
}

@fragment
fn fs_blur_v(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    return run_bilateral_blur(pos.xy, vec2<i32>(0, 1));
}
