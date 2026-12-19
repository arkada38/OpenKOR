// Corner linearized depth preview for the spotlight shadow atlas (`RenderDebugView::ShadowAtlas`).
// Zero samplers, zero SSBOs: directly binds the existing `SpotShadowUniforms` UBO at @binding(0)
// and `t_spot_shadow_atlas: texture_depth_2d` at @binding(1) via clamped `textureLoad`.

struct SpotShadowSlot {
    light_view_proj: mat4x4<f32>,
    uv_rect: vec4<f32>,
    bias_params: vec4<f32>,
};

struct SpotShadowUniforms {
    slots: array<SpotShadowSlot, 16>,
    spot_meta: vec4<u32>, // (active_slot_mask, filter_mode, atlas_enabled, grid_cols | (grid_rows << 8))
};

@group(0) @binding(0) var<uniform> spot_shadow: SpotShadowUniforms;
@group(0) @binding(1) var t_spot_shadow_atlas: texture_depth_2d;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = select(-1.0, 3.0, vid == 1u);
    let y = select(-1.0, 3.0, vid == 2u);
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let uv = clamp(in.uv, vec2<f32>(0.0), vec2<f32>(0.999999));
    let outer_border = uv.x < 0.012 || uv.x > 0.988 || uv.y < 0.012 || uv.y > 0.988;
    if (outer_border) {
        return vec4<f32>(0.04, 0.05, 0.07, 1.0);
    }

    let grid_cols = max(spot_shadow.spot_meta.w & 0xFFu, 1u);
    let grid_rows = max((spot_shadow.spot_meta.w >> 8u) & 0xFFu, 1u);
    let grid_f = vec2<f32>(f32(grid_cols), f32(grid_rows));
    let grid_pos = uv * grid_f;
    let col = min(u32(grid_pos.x), grid_cols - 1u);
    let row = min(u32(grid_pos.y), grid_rows - 1u);
    let slot_idx = row * grid_cols + col;
    let cell_uv = fract(grid_pos);
    let is_active = slot_idx < 16u && ((spot_shadow.spot_meta.x & (1u << slot_idx)) != 0u);

    let cell_border =
        cell_uv.x < 0.018 || cell_uv.x > 0.982 || cell_uv.y < 0.018 || cell_uv.y > 0.982;
    if (cell_border) {
        let border_col = select(vec3<f32>(0.16, 0.18, 0.23), vec3<f32>(0.18, 0.90, 0.34), is_active);
        return vec4<f32>(border_col, 1.0);
    }

    let dims = vec2<i32>(textureDimensions(t_spot_shadow_atlas));
    let max_coord = max(dims - vec2<i32>(1), vec2<i32>(0));
    let coord = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), max_coord);
    let depth = textureLoad(t_spot_shadow_atlas, coord, 0);
    let lin = pow(clamp(1.0 - depth, 0.0, 1.0), 0.35);

    let active_col = vec3<f32>(lin * 0.92 + 0.05, lin * 0.95 + 0.05, lin * 0.88 + 0.07);
    let inactive_col = vec3<f32>(0.05, 0.06, 0.08);
    return vec4<f32>(select(inactive_col, active_col, is_active), 1.0);
}
