// Shared multi-view debug tile decoder (`1x1`, `2x1`, `2x2` grid up to 4 active views).
// `debug_tiles.x` = tile_count (`0..=4`), `debug_tiles.y` = 4 packed `u8` RenderDebugView IDs.
fn resolve_debug_tile_view(debug_tiles: vec4<u32>, fallback_view: u32, uv: vec2<f32>) -> u32 {
    let count = debug_tiles.x;
    if (count == 0u) {
        return fallback_view;
    }
    var tile_idx = 0u;
    if (count == 2u) {
        tile_idx = select(0u, 1u, uv.x >= 0.5);
    } else if (count >= 3u) {
        tile_idx = select(0u, 1u, uv.x >= 0.5) + select(0u, 2u, uv.y >= 0.5);
    }
    if (tile_idx >= count) {
        return 0u;
    }
    return (debug_tiles.y >> (tile_idx * 8u)) & 0xFFu;
}
