// Single-pass MSAA Depth32Float -> 1x Depth32Float resolve (Reversed-Z max = nearest surface).
// Uses `textureNumSamples(t_depth_ms)` so one pipeline handles both 2x and 4x MSAA without
// duplicating PSOs or probing unsupported Depth32Float multisample resolve.

@group(0) @binding(0) var t_depth_ms: texture_depth_multisampled_2d;

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    return vec4<f32>(pos[idx], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @builtin(frag_depth) f32 {
    let xy = vec2<i32>(pos.xy);
    let sample_count = textureNumSamples(t_depth_ms);
    var max_d = 0.0;
    for (var s = 0u; s < sample_count; s = s + 1u) {
        max_d = max(max_d, textureLoad(t_depth_ms, xy, i32(s)));
    }
    return max_d;
}
