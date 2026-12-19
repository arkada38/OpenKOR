// dev_menu 2D R8 glyph-atlas triangle overlay shader.

struct OverlayUniforms {
    screen_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: OverlayUniforms;
@group(1) @binding(0) var t_atlas: texture_2d<f32>;
@group(1) @binding(1) var s_atlas: sampler;

struct VsIn {
    @location(0) pos: vec2<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    let sw = max(u.screen_size.x, 1.0);
    let sh = max(u.screen_size.y, 1.0);
    let ndc_x = (in.pos.x / sw) * 2.0 - 1.0;
    let ndc_y = 1.0 - (in.pos.y / sh) * 2.0;
    out.pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = in.uv;
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let cov = textureSample(t_atlas, s_atlas, in.uv).r;
    return vec4<f32>(in.color.rgb, in.color.a * cov);
}
