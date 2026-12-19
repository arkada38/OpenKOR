// Shared GpuLight layout (96 bytes, 16-byte aligned) used by both `light_cull.wgsl`
// and `scene_3d.wgsl`.
struct GpuLight {
    pos_dir: vec4<f32>,       // offset 0  (xyz = world position for Point/Spot or direction for Directional; w = spot shadow_slot as f32, -1.0 = unshadowed)
    diffuse: vec4<f32>,       // offset 16 (linear HDR RGB, w = alpha)
    ambient: vec4<f32>,       // offset 32 (linear RGB; w = spot shadow_strength in [0..1])
    atten_range: vec4<f32>,   // offset 48 (c, l, q, range)
    spot_dir_type: vec4<f32>, // offset 64 (nx, ny, nz, light_type: 1=Point, 2=Spot, 3=Directional)
    spot_params: vec4<f32>,   // offset 80 (cos_half_theta, cos_half_phi, falloff, grazing_lift)
};
