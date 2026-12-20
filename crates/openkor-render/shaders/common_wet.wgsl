// Shared Phase 5 wet-road, procedural puddle, raindrop ripple, Fresnel reflection weight,
// and octahedral unit-normal encoding helpers shared across `prepass.wgsl`, `scene_3d.wgsl`,
// `ssr.wgsl`, and `ssr_composite.wgsl`.

const WET_FLAG_WET_SURFACE: u32 = 32u; // SurfaceFlags::WET_SURFACE (1 << 5)
const WET_FLAG_IS_WATER: u32 = 2048u;  // SurfaceFlags::IS_WATER    (1 << 11)
const SSR_MAX_ROUGHNESS: f32 = 0.45;

fn hash21(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    let q = p3 + dot(p3, p3.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn value_noise_2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn puddle_noise(world_xy: vec2<f32>) -> f32 {
    let n0 = value_noise_2d(world_xy * 0.11);
    let n1 = value_noise_2d(world_xy * 0.27 + vec2<f32>(17.3, 9.1));
    return n0 * 0.65 + n1 * 0.35;
}

fn eval_puddle_mask(world_pos: vec3<f32>, cam_world_pos: vec3<f32>, wetness: f32) -> f32 {
    let cam_dist = length(world_pos - cam_world_pos);
    let puddle_fade = 1.0 - smoothstep(100.0, 160.0, cam_dist);
    if (puddle_fade <= 0.001 || wetness <= 0.001) {
        return 0.0;
    }
    let n = puddle_noise(world_pos.xy);
    let lo = 0.46 - 0.18 * wetness;
    let hi = 0.66 - 0.16 * wetness;
    return smoothstep(lo, hi, n) * smoothstep(0.15, 0.55, wetness) * puddle_fade;
}

fn rain_ripple_layer(world_xy: vec2<f32>, time_s: f32, scale: f32) -> vec2<f32> {
    let p = world_xy * scale;
    let cell = floor(p);
    let local = fract(p) - vec2<f32>(0.5);
    let rnd = hash21(cell);
    let rnd2 = hash21(cell + vec2<f32>(41.7, 13.9));
    let offset = (vec2<f32>(rnd, rnd2) - vec2<f32>(0.5)) * 0.45;
    let delta = local - offset;
    let dist = length(delta);
    let phase = fract(time_s * 1.35 + rnd);
    let radius = phase * 0.45;
    let ring = dist - radius;
    let env = exp(-ring * ring * 180.0) * (1.0 - phase) * smoothstep(0.0, 0.05, phase);
    let wave = cos(ring * 42.0) * env;
    let dir = select(vec2<f32>(0.0), delta / dist, dist > 1e-4);
    return dir * wave;
}

struct WetSurfaceEval {
    eff_normal: vec3<f32>,
    eff_roughness: f32,
    puddle_mask: f32,
    diffuse_scale: f32,
    wet_factor: f32,
};

fn eval_wet_surface(
    world_pos: vec3<f32>,
    base_norm: vec3<f32>,
    base_roughness: f32,
    surface_flags: u32,
    cam_world_pos: vec3<f32>,
    wetness: f32,
    rain: f32,
    time_s: f32,
    refl_flags: u32,
    force_puddle_eval: bool,
) -> WetSurfaceEval {
    let is_wet_road = ((surface_flags & WET_FLAG_WET_SURFACE) != 0u)
        && ((surface_flags & WET_FLAG_IS_WATER) == 0u)
        && (base_norm.z > 0.75);
    if (!is_wet_road || wetness <= 0.001) {
        return WetSurfaceEval(base_norm, base_roughness, 0.0, 1.0, 0.0);
    }
    let puddles_allowed = ((refl_flags & 2u) != 0u) || force_puddle_eval;
    var puddle_mask = 0.0;
    if (puddles_allowed) {
        puddle_mask = eval_puddle_mask(world_pos, cam_world_pos, wetness);
    }
    // Conservative wet darkening accounting for retail `root_palette_grey` rain darkening:
    // ~0.72 on damp asphalt, ~0.55 inside standing puddles.
    let diffuse_scale = mix(1.0, 0.72, wetness) * mix(1.0, 0.76, puddle_mask);
    let damp_rough = mix(base_roughness, 0.30, wetness);
    let eff_roughness = mix(damp_rough, 0.05, puddle_mask);

    var eff_normal = base_norm;
    if (((refl_flags & 4u) != 0u) && rain > 0.01 && puddle_mask > 0.15) {
        let cam_dist = length(world_pos - cam_world_pos);
        let ripple_fade = 1.0 - smoothstep(35.0, 75.0, cam_dist);
        if (ripple_fade > 0.001) {
            let r0 = rain_ripple_layer(world_pos.xy, time_s, 0.85);
            let r1 = rain_ripple_layer(world_pos.xy + vec2<f32>(3.7, 5.1), time_s * 1.17 + 0.43, 1.35);
            let pert = (r0 + r1 * 0.7) * (0.075 * rain * puddle_mask * ripple_fade);
            eff_normal = normalize(base_norm + vec3<f32>(pert.x, pert.y, 0.0));
        }
    }
    return WetSurfaceEval(eff_normal, eff_roughness, puddle_mask, diffuse_scale, wetness);
}

fn schlick_pow5(x: f32) -> f32 {
    let x2 = x * x;
    return x2 * x2 * x;
}

// Energy-conserving roughness-damped grazing Fresnel weight shared between Pass 5 diffuse
// transmission `(1 - refl_w)` and Pass 6 SSR + cubemap fallback reflection addition.
// Standing rain puddles lift effective F0 so cars, buildings, and lights read clearly even from
// elevated 25-40 deg chase cameras while damp non-puddle asphalt stays subtle and dry roads 0%.
fn compute_wet_road_refl_weight(
    eff_roughness: f32,
    wet_factor: f32,
    puddle_mask: f32,
    ndotv: f32,
) -> f32 {
    let one_m = 1.0 - clamp(ndotv, 0.0, 1.0);
    let pow3 = one_m * one_m * one_m;
    let fresnel_pow = mix(schlick_pow5(one_m), pow3, 0.45 + 0.40 * puddle_mask);
    let f0 = mix(0.04, 0.34, puddle_mask);
    let f_max = max(1.0 - eff_roughness, f0);
    let fresnel = f0 + (f_max - f0) * fresnel_pow;
    let wet_strength = mix(0.42 * wet_factor, 0.92, puddle_mask);
    return clamp(fresnel * wet_strength, 0.0, 0.85);
}

fn oct_sign_not_zero(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(select(-1.0, 1.0, v.x >= 0.0), select(-1.0, 1.0, v.y >= 0.0));
}

fn oct_encode(n_in: vec3<f32>) -> vec2<f32> {
    let l1 = abs(n_in.x) + abs(n_in.y) + abs(n_in.z);
    let n = select(vec3<f32>(0.0, 0.0, 1.0), n_in / l1, l1 > 1e-6);
    var p = n.xy;
    if (n.z < 0.0) {
        p = (vec2<f32>(1.0) - abs(p.yx)) * oct_sign_not_zero(p);
    }
    return clamp(p, vec2<f32>(-1.0), vec2<f32>(1.0));
}

fn oct_decode(e: vec2<f32>) -> vec3<f32> {
    var v = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    if (v.z < 0.0) {
        let folded = (vec2<f32>(1.0) - abs(v.yx)) * oct_sign_not_zero(v.xy);
        v.x = folded.x;
        v.y = folded.y;
    }
    let len = length(v);
    return select(vec3<f32>(0.0, 0.0, 1.0), v / len, len > 1e-6);
}
