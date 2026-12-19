// Analytical 3D frustum-cluster light culling compute shader (no depth prepass, zero atomics,
// zero workgroup shared memory, Vulkan 1.1 mobile-safe: 4x4x4 = 64 <= 128 invocations, <= 2 SSBOs).

const CLUSTER_DIM_X: u32 = 16u;
const CLUSTER_DIM_Y: u32 = 8u;
const CLUSTER_DIM_Z: u32 = 24u;
const CLUSTER_STRIDE_WORDS: u32 = 64u;
const CLUSTER_MAX_LIGHTS: u32 = 63u;

struct ClusterCullUniforms {
    view: mat4x4<f32>,    // offset 0
    proj_xy: vec4<f32>,   // offset 64 (eff_p00, eff_p11, eff_p20, eff_p21 with vp_remap folded)
    z_params: vec4<f32>,  // offset 80 (z_near, z_far, inv_cluster_z, log_ratio)
    counts: vec4<u32>,    // offset 96 (local_light_offset, local_light_count, cluster_base_word, pad)
};

@group(0) @binding(0) var<uniform> cull: ClusterCullUniforms;
@group(0) @binding(1) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(2) var<storage, read_write> cluster_data: array<u32>;

@compute @workgroup_size(4, 4, 4)
fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= CLUSTER_DIM_X || gid.y >= CLUSTER_DIM_Y || gid.z >= CLUSTER_DIM_Z) {
        return;
    }

    // Screen tiles: X runs left-to-right [-1, +1]; Y runs top-down so NDC Y runs [+1, -1].
    let ndc_x_0 = (f32(gid.x) / f32(CLUSTER_DIM_X)) * 2.0 - 1.0;
    let ndc_x_1 = (f32(gid.x + 1u) / f32(CLUSTER_DIM_X)) * 2.0 - 1.0;
    let ndc_y_top = 1.0 - (f32(gid.y) / f32(CLUSTER_DIM_Y)) * 2.0;
    let ndc_y_bot = 1.0 - (f32(gid.y + 1u) / f32(CLUSTER_DIM_Y)) * 2.0;

    let p00 = select(1.0, cull.proj_xy.x, abs(cull.proj_xy.x) > 1e-6);
    let p11 = select(1.0, cull.proj_xy.y, abs(cull.proj_xy.y) > 1e-6);
    let p20 = cull.proj_xy.z;
    let p21 = cull.proj_xy.w;

    // Using min/max across endpoints handles negative p00 (rear-view mirrors) and off-center proj.
    let rx_a = (ndc_x_0 - p20) / p00;
    let rx_b = (ndc_x_1 - p20) / p00;
    let min_rx = min(rx_a, rx_b);
    let max_rx = max(rx_a, rx_b);

    let ry_a = (ndc_y_bot - p21) / p11;
    let ry_b = (ndc_y_top - p21) / p11;
    let min_ry = min(ry_a, ry_b);
    let max_ry = max(ry_a, ry_b);

    let z_near = cull.z_params.x;
    let inv_cz = cull.z_params.z;
    let log_ratio = cull.z_params.w;
    let z_min = z_near * exp(f32(gid.z) * inv_cz * log_ratio);
    let z_max = z_near * exp(f32(gid.z + 1u) * inv_cz * log_ratio);

    let aabb_min = vec3<f32>(
        min(min_rx * z_min, min_rx * z_max),
        min(min_ry * z_min, min_ry * z_max),
        z_min,
    );
    let aabb_max = vec3<f32>(
        max(max_rx * z_min, max_rx * z_max),
        max(max_ry * z_min, max_ry * z_max),
        z_max,
    );
    let c_center = 0.5 * (aabb_min + aabb_max);
    let c_radius = length(0.5 * (aabb_max - aabb_min));

    let view_mat3 = mat3x3<f32>(cull.view[0].xyz, cull.view[1].xyz, cull.view[2].xyz);
    let cluster_idx = (gid.z * CLUSTER_DIM_Y + gid.y) * CLUSTER_DIM_X + gid.x;
    let base = cull.counts.z + cluster_idx * CLUSTER_STRIDE_WORDS;

    let light_offset = cull.counts.x;
    let light_count = cull.counts.y;
    var written: u32 = 0u;

    for (var i: u32 = 0u; i < light_count; i = i + 1u) {
        if (written >= CLUSTER_MAX_LIGHTS) {
            break;
        }
        let l = lights[light_offset + i];
        let range = l.atten_range.w;
        if (range <= 0.0) {
            continue;
        }
        let l_pos_vs = (cull.view * vec4<f32>(l.pos_dir.xyz, 1.0)).xyz;
        let closest = clamp(l_pos_vs, aabb_min, aabb_max);
        let diff = l_pos_vs - closest;
        if (dot(diff, diff) > range * range) {
            continue;
        }

        // Apex-safe conservative spot-cone vs cluster bounding-sphere test.
        let lt = u32(l.spot_dir_type.w + 0.5);
        if (lt == 2u) {
            let cos_phi = l.spot_params.y;
            if (cos_phi > 1e-4) {
                let s_raw = view_mat3 * l.spot_dir_type.xyz;
                let s_len = length(s_raw);
                if (s_len > 1e-6) {
                    let s_dir = s_raw / s_len;
                    let v = c_center - l_pos_vs;
                    let v1 = dot(v, s_dir);
                    if (v1 < -c_radius || v1 > range + c_radius) {
                        continue;
                    }
                    let sin_phi = sqrt(max(1.0 - cos_phi * cos_phi, 0.0));
                    let perp = sqrt(max(dot(v, v) - v1 * v1, 0.0));
                    let d_closest = cos_phi * perp - v1 * sin_phi;
                    if (d_closest > c_radius) {
                        continue;
                    }
                }
            }
        }

        written = written + 1u;
        cluster_data[base + written] = i;
    }

    cluster_data[base] = written;
}
