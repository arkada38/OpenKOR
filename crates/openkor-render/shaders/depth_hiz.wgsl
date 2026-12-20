// Render-pass conservative Max-Z (Reversed-Z closest surface) Hi-Z depth pyramid downsampler.
// - Zero SSBOs, zero storage textures, core WebGPU `R32Float` render attachment.
// - `fs_from_depth`: downsamples full-res `Depth32Float` (`t_src_depth`) -> Hi-Z mip 0 (`1/2` res).
// - `fs_from_hiz`: downsamples Hi-Z mip `k - 1` (`t_src_hiz`) -> Hi-Z mip `k`.

@group(0) @binding(0) var t_src_depth: texture_depth_2d;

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
fn fs_from_depth(@builtin(position) pos: vec4<f32>) -> @location(0) f32 {
    let px = vec2<i32>(pos.xy);
    let src_dims = vec2<i32>(textureDimensions(t_src_depth, 0));
    let dst_dims = max(src_dims >> vec2<u32>(1u), vec2<i32>(1));
    let max_xy = max(src_dims - vec2<i32>(1), vec2<i32>(0));
    let b = px * 2;

    let d00 = textureLoad(t_src_depth, min(b + vec2<i32>(0, 0), max_xy), 0);
    let d10 = textureLoad(t_src_depth, min(b + vec2<i32>(1, 0), max_xy), 0);
    let d01 = textureLoad(t_src_depth, min(b + vec2<i32>(0, 1), max_xy), 0);
    let d11 = textureLoad(t_src_depth, min(b + vec2<i32>(1, 1), max_xy), 0);
    var m = max(max(d00, d10), max(d01, d11));

    let extra_x = (src_dims.x & 1) != 0 && px.x == dst_dims.x - 1;
    let extra_y = (src_dims.y & 1) != 0 && px.y == dst_dims.y - 1;
    if (extra_x) {
        m = max(m, textureLoad(t_src_depth, min(b + vec2<i32>(2, 0), max_xy), 0));
        m = max(m, textureLoad(t_src_depth, min(b + vec2<i32>(2, 1), max_xy), 0));
    }
    if (extra_y) {
        m = max(m, textureLoad(t_src_depth, min(b + vec2<i32>(0, 2), max_xy), 0));
        m = max(m, textureLoad(t_src_depth, min(b + vec2<i32>(1, 2), max_xy), 0));
        if (extra_x) {
            m = max(m, textureLoad(t_src_depth, min(b + vec2<i32>(2, 2), max_xy), 0));
        }
    }
    return m;
}
