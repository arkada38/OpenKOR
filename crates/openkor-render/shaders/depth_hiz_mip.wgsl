// Render-pass conservative Max-Z (Reversed-Z closest surface) Hi-Z mip-to-mip downsampler.
// Reads previous `R32Float` Hi-Z mip via `textureLoad` and outputs the 2x2 (plus odd border) max.

@group(0) @binding(0) var t_src_hiz: texture_2d<f32>;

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
fn fs_from_hiz(@builtin(position) pos: vec4<f32>) -> @location(0) f32 {
    let px = vec2<i32>(pos.xy);
    let src_dims = vec2<i32>(textureDimensions(t_src_hiz, 0));
    let dst_dims = max(src_dims >> vec2<u32>(1u), vec2<i32>(1));
    let max_xy = max(src_dims - vec2<i32>(1), vec2<i32>(0));
    let b = px * 2;

    let d00 = textureLoad(t_src_hiz, min(b + vec2<i32>(0, 0), max_xy), 0).r;
    let d10 = textureLoad(t_src_hiz, min(b + vec2<i32>(1, 0), max_xy), 0).r;
    let d01 = textureLoad(t_src_hiz, min(b + vec2<i32>(0, 1), max_xy), 0).r;
    let d11 = textureLoad(t_src_hiz, min(b + vec2<i32>(1, 1), max_xy), 0).r;
    var m = max(max(d00, d10), max(d01, d11));

    let extra_x = (src_dims.x & 1) != 0 && px.x == dst_dims.x - 1;
    let extra_y = (src_dims.y & 1) != 0 && px.y == dst_dims.y - 1;
    if (extra_x) {
        m = max(m, textureLoad(t_src_hiz, min(b + vec2<i32>(2, 0), max_xy), 0).r);
        m = max(m, textureLoad(t_src_hiz, min(b + vec2<i32>(2, 1), max_xy), 0).r);
    }
    if (extra_y) {
        m = max(m, textureLoad(t_src_hiz, min(b + vec2<i32>(0, 2), max_xy), 0).r);
        m = max(m, textureLoad(t_src_hiz, min(b + vec2<i32>(1, 2), max_xy), 0).r);
        if (extra_x) {
            m = max(m, textureLoad(t_src_hiz, min(b + vec2<i32>(2, 2), max_xy), 0).r);
        }
    }
    return m;
}
