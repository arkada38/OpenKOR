// Fullscreen-triangle scissored clear shader (color-only, depth-only, or color+depth).

struct ClearUniforms {
    color: vec4<f32>,
    depth_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: ClearUniforms;

@vertex
fn vs_main(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = pos[idx];
    return vec4<f32>(p.x, p.y, u.depth_pad.x, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return u.color;
}
