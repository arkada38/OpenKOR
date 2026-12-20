//! Pure-Rust Cascaded Shadow Maps (CSM) math, texel snapping, inward-normal orthographic frustum
//! plane extraction, `is_night`-aware Sun/Moon strength, and staggered far-cascade matrix caching.
//!
//! Coordinate conventions:
//! - OpenKOR world is Z-up; `light_dir` points **from light toward ground** (`z <= 0`).
//! - Light-view reference up is `(0, 0, 1)`, falling back to `(0, 1, 0)` when `abs(light_dir.z) > 0.99`.
//! - Column-major `light_view_proj` maps world points into clip `x ∈ [-1, 1]`, `y ∈ [-1, 1]`,
//!   `z ∈ [0, 1]` (standard `[0, 1]` depth: `0.0` closest to light, `1.0` farthest).
//! - Orthographic near pullback is always `>= 500 m` so tall cliffs/bridges/buildings stay inside
//!   `z_ndc >= 0.0` even on GPUs lacking `DEPTH_CLIP_CONTROL`.

use openkor_math::{Mat3x4, Plane, Vec3, safe_sqrt};

use crate::types::ShadowQuality;

/// Maximum number of CSM cascades supported by `ShadowUniforms` and `Texture2DArray`.
pub const MAX_CSM_CASCADES: usize = 4;

/// Practical split lambda blending logarithmic and uniform splits (`0.78` for crisp near cascades).
pub const CSM_SPLIT_LAMBDA: f32 = 0.78;

/// Minimum cascade near plane distance in meters.
pub const CSM_NEAR_PLANE: f32 = 0.5;

/// Minimum orthographic near-plane pullback behind the cascade sphere (meters) so tall casters
/// behind the camera/light never clip or warp when `!supports_depth_clip_control`.
pub const CSM_MIN_NEAR_PULLBACK: f64 = 500.0;

/// Radius quantization step (meters) for rotation-invariant bounding-sphere stabilization.
const CSM_RADIUS_QUANTUM: f64 = 0.25;

/// Camera jump threshold (meters) that invalidates staggered far-cascade caches.
const CSM_TELEPORT_INVALIDATE_DIST: f64 = 25.0;

/// Minimum dot product between consecutive camera forward vectors before invalidating staggered
/// far-cascade caches (catches sudden camera flips / rear-look switches).
const CSM_ANGLE_CUT_DOT_THRESHOLD: f64 = 0.5;

/// Default texel-scaled normal-offset bias multiplier.
pub const CSM_NORMAL_BIAS_SCALE: f32 = 2.0;

/// Bias scale clamp applied on `IS_FOLIAGE | DOUBLE_SIDED` surfaces to preserve canopy detail.
pub const CSM_FOLIAGE_BIAS_SCALE: f32 = 0.25;

/// GPU-ready `336`-byte CSM shadow uniform payload (`@group(0) @binding(3)` in `common_frame.wgsl`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CsmShadowUniforms {
    /// Column-major world-to-light-clip matrices (`x, y ∈ [-1, 1]`, `z ∈ [0, 1]`).
    pub light_view_proj: [[f32; 16]; MAX_CSM_CASCADES],
    /// World-space texel width per cascade (meters) for normal-offset bias & PCF radius.
    pub cascade_texel_size: [f32; MAX_CSM_CASCADES],
    /// `xyz = main_cam_world_pos`, `w = fade_start` (world-space distance from main camera).
    pub shadow_cam_pos: [f32; 4],
    /// `[strength, fade_end, normal_bias_scale, foliage_bias_scale]`.
    pub shadow_params: [f32; 4],
    /// `[cascade_count, filter_mode, csm_enabled, pad]`.
    pub shadow_meta: [u32; 4],
    /// Normalized directional light-to-ground vector (`xyz`, `z <= 0`, `w = 0.0`) for unlit water CSM.
    pub sun_dir: [f32; 4],
}

impl Default for CsmShadowUniforms {
    fn default() -> Self {
        let id = [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ];
        Self {
            light_view_proj: [id; MAX_CSM_CASCADES],
            cascade_texel_size: [1.0; MAX_CSM_CASCADES],
            shadow_cam_pos: [0.0, 0.0, 0.0, 100.0],
            shadow_params: [0.0, 120.0, CSM_NORMAL_BIAS_SCALE, CSM_FOLIAGE_BIAS_SCALE],
            shadow_meta: [0, 0, 0, 0],
            sun_dir: [0.0, 0.0, -1.0, 0.0],
        }
    }
}

/// Camera pose and projection parameters extracted from the main camera for CSM planning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CsmCameraBasis {
    pub world_pos: Vec3,
    pub right: Vec3,
    pub forward: Vec3,
    pub up: Vec3,
    pub tan_half_x: f32,
    pub tan_half_y: f32,
}

impl CsmCameraBasis {
    /// Extracts main-camera world basis and half-FOV tangents from `openkor-scene`'s retail
    /// camera matrices (`cam_view_mat`: `+X = right, +Y = forward, +Z = up`; `proj_4x4[0] = 1/tan_x`,
    /// `proj_4x4[5] = 1/tan_y`).
    #[must_use]
    pub fn from_scene_camera(cam_view_mat: &Mat3x4, proj_4x4: &[f32; 16]) -> Self {
        let inv = cam_view_mat.inverse();
        let m = &inv.m;
        let world_pos = Vec3::new(m[9], m[10], m[11]);
        let right = normalize_vec3(Vec3::new(m[0], m[1], m[2]), Vec3::new(1.0, 0.0, 0.0));
        let forward = normalize_vec3(Vec3::new(m[3], m[4], m[5]), Vec3::new(0.0, 1.0, 0.0));
        let up = normalize_vec3(Vec3::new(m[6], m[7], m[8]), Vec3::new(0.0, 0.0, 1.0));
        let tan_half_x = (1.0 / proj_4x4[0].abs().max(1e-3)).clamp(0.1, 4.0);
        let tan_half_y = (1.0 / proj_4x4[5].abs().max(1e-3)).clamp(0.1, 4.0);
        Self {
            world_pos,
            right,
            forward,
            up,
            tan_half_x,
            tan_half_y,
        }
    }
}

/// Per-frame inputs to [`CsmCascadeCache::plan_frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CsmPlanInput {
    pub quality: ShadowQuality,
    /// Effective shadow map resolution (already clamped to `max_texture_dimension_2d`).
    pub map_resolution: u32,
    pub camera: CsmCameraBasis,
    /// Downward directional light vector (`from light toward ground`, `z <= 0`).
    pub light_dir: Vec3,
    /// `true` during nighttime moonlit phase (drives moon max strength `0.55` + cache invalidation).
    pub is_night: bool,
    /// Live CSM shadow strength (`0.0..=1.0`, from [`compute_csm_strength`]).
    pub strength: f32,
    /// Active main-camera fog end distance in meters (caps effective shadow reach to `fog_end * 0.95`).
    pub fog_end: f32,
}

/// Scheduled per-cascade render parameters returned by [`CsmCascadeCache::plan_frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CsmCascadeTask {
    pub layer: u8,
    pub light_view_proj: [f32; 16],
    pub texel_size: f32,
    pub ortho_planes: [Plane; 6],
    /// `true` if this cascade must render depth this frame; `false` if staggered-cached.
    pub render_this_frame: bool,
}

/// Complete per-frame CSM schedule and uniform buffer payload.
#[derive(Debug, Clone, PartialEq)]
pub struct CsmFramePlan {
    pub active_cascades: usize,
    pub cascades: [CsmCascadeTask; MAX_CSM_CASCADES],
    pub uniforms: CsmShadowUniforms,
}

impl CsmFramePlan {
    /// Returns `true` when CSM shadows are active and `uniforms.shadow_meta[2] != 0`.
    #[inline]
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.uniforms.shadow_meta[2] != 0 && self.active_cascades > 0
    }
}

#[derive(Debug, Clone, Copy)]
struct CachedCascade {
    light_view_proj: [f32; 16],
    texel_size: f32,
    ortho_planes: [Plane; 6],
    valid: bool,
}

impl Default for CachedCascade {
    fn default() -> Self {
        let id = [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0,
        ];
        let zero_plane = Plane::new(Vec3::new(0.0, 0.0, 1.0), 0.0);
        Self {
            light_view_proj: id,
            texel_size: 1.0,
            ortho_planes: [zero_plane; 6],
            valid: false,
        }
    }
}

/// Minimum dot product between previous and current sun/moon directions before invalidating
/// staggered far-cascade caches (~5.7 degrees; catches `F11` time-of-day jumps without triggering
/// on normal real-time sun progression).
const CSM_LIGHT_DIR_INVALIDATE_DOT: f64 = 0.995;

/// Hysteresis recenter distance (meters) for the local texel-snap world anchor, minimizing
/// sun-rotation lever-arm drift in towns far from world origin (e.g. `> 2000 m`).
const CSM_LOCAL_ANCHOR_RECENTER_M: f64 = 80.0;

/// Coarse quantization step (meters) for `fog_cap` so smooth weather-fog transitions never
/// rescale cascade `texel_world_size` on every frame.
const CSM_FOG_CAP_QUANTUM_M: f32 = 16.0;

/// Stateful per-session CSM cascade cache supporting staggered far-cascade updates and automatic
/// invalidation on teleports, sharp camera angle cuts, day/night flips, sun direction jumps, and
/// quality changes.
#[derive(Debug, Clone, Default)]
pub struct CsmCascadeCache {
    cascades: [CachedCascade; MAX_CSM_CASCADES],
    last_cam_pos: Option<Vec3>,
    last_cam_fwd: Option<Vec3>,
    last_light_dir: Option<Vec3>,
    last_is_night: Option<bool>,
    last_quality: ShadowQuality,
    snap_anchor: Option<Vec3>,
    frame_counter: u64,
}

impl CsmCascadeCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Forces all cascades to render fresh depth on the next active frame (call on `reset()`,
    /// world load, teleport, or shadow target reallocation).
    pub fn invalidate(&mut self) {
        for c in &mut self.cascades {
            c.valid = false;
        }
        self.last_cam_pos = None;
        self.last_cam_fwd = None;
        self.last_light_dir = None;
        self.last_is_night = None;
        self.snap_anchor = None;
    }

    /// Computes this frame's CSM cascade matrices, ortho culling planes, staggered render mask,
    /// and GPU `CsmShadowUniforms`.
    #[must_use]
    pub fn plan_frame(&mut self, input: &CsmPlanInput) -> CsmFramePlan {
        let cur_light_dir = normalize_vec3(input.light_dir, Vec3::new(0.0, 0.0, -1.0));
        let should_invalidate = input.quality != self.last_quality
            || self.last_is_night != Some(input.is_night)
            || self.last_cam_pos.is_some_and(|p| {
                (input.camera.world_pos - p).length() > CSM_TELEPORT_INVALIDATE_DIST
            })
            || self.last_cam_fwd.is_some_and(|f| {
                f64::from(f.x) * f64::from(input.camera.forward.x)
                    + f64::from(f.y) * f64::from(input.camera.forward.y)
                    + f64::from(f.z) * f64::from(input.camera.forward.z)
                    < CSM_ANGLE_CUT_DOT_THRESHOLD
            })
            || self.last_light_dir.is_some_and(|l| {
                f64::from(l.x) * f64::from(cur_light_dir.x)
                    + f64::from(l.y) * f64::from(cur_light_dir.y)
                    + f64::from(l.z) * f64::from(cur_light_dir.z)
                    < CSM_LIGHT_DIR_INVALIDATE_DOT
            });

        if should_invalidate {
            for c in &mut self.cascades {
                c.valid = false;
            }
            self.snap_anchor = None;
        }
        let snap_anchor = match self.snap_anchor {
            Some(a) if (input.camera.world_pos - a).length() <= CSM_LOCAL_ANCHOR_RECENTER_M => a,
            _ => {
                let a = input.camera.world_pos;
                self.snap_anchor = Some(a);
                a
            }
        };

        self.last_quality = input.quality;
        self.last_is_night = Some(input.is_night);
        self.last_cam_pos = Some(input.camera.world_pos);
        self.last_cam_fwd = Some(input.camera.forward);
        self.last_light_dir = Some(cur_light_dir);
        self.frame_counter = self.frame_counter.wrapping_add(1);

        let default_task = CsmCascadeTask {
            layer: 0,
            light_view_proj: CsmShadowUniforms::default().light_view_proj[0],
            texel_size: 1.0,
            ortho_planes: [Plane::new(Vec3::new(0.0, 0.0, 1.0), 0.0); 6],
            render_this_frame: false,
        };

        let cascade_count = (input.quality.cascade_count() as usize).min(MAX_CSM_CASCADES);
        let strength = if input.strength.is_finite() {
            input.strength.clamp(0.0, 1.0)
        } else {
            0.0
        };

        if !input.quality.is_enabled()
            || cascade_count == 0
            || input.map_resolution == 0
            || strength <= 0.01
        {
            for c in &mut self.cascades {
                c.valid = false;
            }
            return CsmFramePlan {
                active_cascades: 0,
                cascades: [default_task; MAX_CSM_CASCADES],
                uniforms: CsmShadowUniforms::default(),
            };
        }
        let map_res = input.map_resolution;

        let fog_cap = if input.fog_end.is_finite() && input.fog_end > 1.0 {
            let raw = (input.fog_end * 0.95).max(30.0);
            (raw / CSM_FOG_CAP_QUANTUM_M).ceil() * CSM_FOG_CAP_QUANTUM_M
        } else {
            input.quality.max_distance()
        };
        let effective_far = input.quality.max_distance().min(fog_cap).max(20.0);
        let splits = compute_practical_splits(
            CSM_NEAR_PLANE,
            effective_far,
            cascade_count,
            CSM_SPLIT_LAMBDA,
        );

        let mut tasks = [default_task; MAX_CSM_CASCADES];
        let mut uniforms = CsmShadowUniforms {
            shadow_cam_pos: [
                input.camera.world_pos.x,
                input.camera.world_pos.y,
                input.camera.world_pos.z,
                effective_far * 0.85,
            ],
            shadow_params: [
                strength,
                effective_far,
                CSM_NORMAL_BIAS_SCALE,
                CSM_FOLIAGE_BIAS_SCALE,
            ],
            shadow_meta: [cascade_count as u32, input.quality.filter_mode(), 1, 0],
            sun_dir: [cur_light_dir.x, cur_light_dir.y, cur_light_dir.z, 0.0],
            ..CsmShadowUniforms::default()
        };

        for c in 0..cascade_count {
            let is_last = c + 1 == cascade_count;
            let skip_staggered = is_last
                && input.quality.stagger_last_cascade()
                && self.cascades[c].valid
                && (self.frame_counter & 1) == 1;

            if skip_staggered {
                let cached = self.cascades[c];
                uniforms.light_view_proj[c] = cached.light_view_proj;
                uniforms.cascade_texel_size[c] = cached.texel_size;
                tasks[c] = CsmCascadeTask {
                    layer: c as u8,
                    light_view_proj: cached.light_view_proj,
                    texel_size: cached.texel_size,
                    ortho_planes: cached.ortho_planes,
                    render_this_frame: false,
                };
            } else {
                let slice_near = splits[c];
                let slice_far = splits[c + 1];
                let built = build_texel_snapped_cascade_anchored(
                    &input.camera,
                    input.light_dir,
                    slice_near,
                    slice_far,
                    map_res,
                    snap_anchor,
                );
                self.cascades[c] = CachedCascade {
                    light_view_proj: built.light_view_proj,
                    texel_size: built.texel_size,
                    ortho_planes: built.ortho_planes,
                    valid: true,
                };
                uniforms.light_view_proj[c] = built.light_view_proj;
                uniforms.cascade_texel_size[c] = built.texel_size;
                tasks[c] = CsmCascadeTask {
                    layer: c as u8,
                    light_view_proj: built.light_view_proj,
                    texel_size: built.texel_size,
                    ortho_planes: built.ortho_planes,
                    render_this_frame: true,
                };
            }
        }

        CsmFramePlan {
            active_cascades: cascade_count,
            cascades: tasks,
            uniforms,
        }
    }
}

/// Computes live sun/moon CSM shadow strength (`0.0..=1.0`) from `caster_dir` (already pointing
/// downward both day and night from `build_live_weather_params`), `is_night`, and weather
/// `stillness` (`0.0` clear .. `1.0` heavy overcast/storm).
///
/// - Daytime sun caps at `1.0`; nighttime moon caps at `0.55`.
/// - Smoothly fades to `0.0` near the horizon (`-caster_dir.z ∈ [0.04, 0.18]`).
/// - Attenuates smoothly in overcast/storm conditions: daytime `1.0 - 0.55 * stillness`,
///   nighttime moon fades to `0.0` across heavy overcast/storm (`stillness ∈ [0.35, 0.68]`).
#[must_use]
pub fn compute_csm_strength(caster_dir: Vec3, is_night: bool, stillness: f32) -> f32 {
    if !caster_dir.z.is_finite() {
        return 0.0;
    }
    let max_strength = if is_night { 0.55_f32 } else { 1.0_f32 };
    let elev_fade = smoothstep(0.04, 0.18, -caster_dir.z);
    let s = if stillness.is_finite() {
        stillness.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let weather_fade = if is_night {
        // Thick nighttime rain/storm clouds block direct moonlight completely (`stillness >= 0.68`).
        1.0 - smoothstep(0.35, 0.68, s)
    } else {
        1.0 - 0.55 * s
    };
    (max_strength * elev_fade * weather_fade).clamp(0.0, 1.0)
}

/// Computes live CSM shadow strength modulated by the actual directional light's luminance.
///
/// When thick storm clouds or deep overcast suppress the sun/moon sRGB diffuse to near zero
/// (`srgb_lum <= 0.06`, linear `< 0.002`), strength smoothly fades to `0.0` so CSM depth passes
/// and per-pixel PCF are skipped completely with zero visual change.
#[must_use]
pub fn compute_csm_strength_for_light(
    caster_dir: Vec3,
    is_night: bool,
    stillness: f32,
    dir_diffuse_rgb: [f32; 3],
) -> f32 {
    let base = compute_csm_strength(caster_dir, is_night, stillness);
    if base <= 0.0 {
        return 0.0;
    }
    let lum = 0.2126 * dir_diffuse_rgb[0].max(0.0)
        + 0.7152 * dir_diffuse_rgb[1].max(0.0)
        + 0.0722 * dir_diffuse_rgb[2].max(0.0);
    let lum_fade = smoothstep(0.06, 0.14, lum);
    (base * lum_fade).clamp(0.0, 1.0)
}

/// Computes `cascade_count + 1` monotonically increasing practical split distances (`near..=far`).
#[must_use]
pub fn compute_practical_splits(
    near: f32,
    far: f32,
    cascade_count: usize,
    lambda: f32,
) -> [f32; MAX_CSM_CASCADES + 1] {
    let n = cascade_count.clamp(1, MAX_CSM_CASCADES);
    let near = near.max(0.1);
    let far = far.max(near + 1.0);
    let lam = lambda.clamp(0.0, 1.0);
    let mut out = [far; MAX_CSM_CASCADES + 1];
    out[0] = near;
    let ratio = f64::from(far) / f64::from(near);
    let range = f64::from(far) - f64::from(near);
    for i in 1..=n {
        let p = (i as f64) / (n as f64);
        let log_split = f64::from(near) * ratio.powf(p);
        let uni_split = f64::from(near) + range * p;
        let d = (f64::from(lam) * log_split + (1.0 - f64::from(lam)) * uni_split) as f32;
        out[i] = d.max(out[i - 1] + 0.5).min(far);
    }
    out[n] = far;
    out
}

/// Output of building a single texel-snapped orthographic cascade.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BuiltCascade {
    pub light_view_proj: [f32; 16],
    pub texel_size: f32,
    pub ortho_planes: [Plane; 6],
    pub sphere_center: Vec3,
    pub sphere_radius: f32,
}

/// Builds a rotation-invariant, texel-snapped orthographic cascade (`[0, 1]` depth) covering
/// camera slice `[slice_near, slice_far]` with generous near pullback (`>= 500 m`).
#[must_use]
pub fn build_texel_snapped_cascade(
    cam: &CsmCameraBasis,
    light_dir: Vec3,
    slice_near: f32,
    slice_far: f32,
    map_res: u32,
) -> BuiltCascade {
    build_texel_snapped_cascade_anchored(cam, light_dir, slice_near, slice_far, map_res, Vec3::ZERO)
}

fn build_texel_snapped_cascade_anchored(
    cam: &CsmCameraBasis,
    light_dir: Vec3,
    slice_near: f32,
    slice_far: f32,
    map_res: u32,
    snap_anchor: Vec3,
) -> BuiltCascade {
    // Pure analytic f64 sphere center & radius: strictly invariant to camera world position and
    // rotation so `f32` corner rounding never flips `r` across a `CSM_RADIUS_QUANTUM` step.
    let near_d = f64::from(slice_near.max(0.05));
    let far_d = f64::from(slice_far.max(slice_near + 0.05));
    let mid_d = 0.5 * (near_d + far_d);
    let half_len = 0.5 * (far_d - near_d);
    let tx = f64::from(cam.tan_half_x);
    let ty = f64::from(cam.tan_half_y);
    let raw_radius = safe_sqrt(half_len * half_len + far_d * far_d * (tx * tx + ty * ty));
    let r = ((raw_radius / CSM_RADIUS_QUANTUM).ceil() * CSM_RADIUS_QUANTUM).max(1.0);
    let center = cam.world_pos + cam.forward * (mid_d as f32);

    let (right, up, fwd) = light_view_basis(light_dir);
    let map_res_f = f64::from(map_res.max(1));
    let texel_world_size = (2.0 * r) / map_res_f;

    let ax = dot64(snap_anchor, right);
    let ay = dot64(snap_anchor, up);
    let dx = dot64(center, right) - ax;
    let dy = dot64(center, up) - ay;
    let cz = dot64(center, fwd);

    // Snap orthographic center to exact texel grid increments relative to `snap_anchor` in
    // light-view XY space (exact texel snapping during translation + ~30x lower sun-rotation
    // lever-arm drift in towns far from world origin).
    let cx_snap = ax + (dx / texel_world_size).floor() * texel_world_size;
    let cy_snap = ay + (dy / texel_world_size).floor() * texel_world_size;

    // Generous near pullback prevents behind-near casters from clipping or warping without
    // DEPTH_CLIP_CONTROL while retaining sub-millimeter linear Depth32Float precision.
    let near_pullback = CSM_MIN_NEAR_PULLBACK.max(r * 2.0);
    let z_min = cz - r - near_pullback;
    let z_max = cz + r + 50.0;
    let z_span = (z_max - z_min).max(1.0);

    let inv_r = 1.0 / r;
    let inv_zs = 1.0 / z_span;

    // Column-major 4x4 matrix mapping world -> NDC (x, y in [-1, 1], z in [0, 1]).
    let light_view_proj = [
        // col 0
        (f64::from(right.x) * inv_r) as f32,
        (f64::from(up.x) * inv_r) as f32,
        (f64::from(fwd.x) * inv_zs) as f32,
        0.0,
        // col 1
        (f64::from(right.y) * inv_r) as f32,
        (f64::from(up.y) * inv_r) as f32,
        (f64::from(fwd.y) * inv_zs) as f32,
        0.0,
        // col 2
        (f64::from(right.z) * inv_r) as f32,
        (f64::from(up.z) * inv_r) as f32,
        (f64::from(fwd.z) * inv_zs) as f32,
        0.0,
        // col 3
        (-cx_snap * inv_r) as f32,
        (-cy_snap * inv_r) as f32,
        (-z_min * inv_zs) as f32,
        1.0,
    ];

    let ortho_planes = extract_ortho_frustum_planes(&light_view_proj);
    BuiltCascade {
        light_view_proj,
        texel_size: texel_world_size as f32,
        ortho_planes,
        sphere_center: center,
        sphere_radius: r as f32,
    }
}

/// Extracts 6 normalized inward-facing frustum planes (`normal.dot(p) + d >= 0` for inside) from
/// a column-major `[0, 1]`-depth view-projection matrix (`[left, right, bottom, top, near, far]`).
#[must_use]
pub fn extract_ortho_frustum_planes(vp: &[f32; 16]) -> [Plane; 6] {
    let row = |r: usize| -> [f64; 4] {
        [
            f64::from(vp[r]),
            f64::from(vp[4 + r]),
            f64::from(vp[8 + r]),
            f64::from(vp[12 + r]),
        ]
    };
    let r0 = row(0);
    let r1 = row(1);
    let r2 = row(2);
    let r3 = row(3);

    let mk_plane = |a: [f64; 4]| -> Plane {
        let len = safe_sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
        if len <= 1e-12 || !len.is_finite() {
            return Plane::new(Vec3::new(0.0, 0.0, 1.0), 0.0);
        }
        Plane::new(
            Vec3::new(
                (a[0] / len) as f32,
                (a[1] / len) as f32,
                (a[2] / len) as f32,
            ),
            (a[3] / len) as f32,
        )
    };
    let add = |u: [f64; 4], v: [f64; 4]| [u[0] + v[0], u[1] + v[1], u[2] + v[2], u[3] + v[3]];
    let sub = |u: [f64; 4], v: [f64; 4]| [u[0] - v[0], u[1] - v[1], u[2] - v[2], u[3] - v[3]];

    [
        mk_plane(add(r3, r0)), // Left:   x >= -w
        mk_plane(sub(r3, r0)), // Right:  x <= +w
        mk_plane(add(r3, r1)), // Bottom: y >= -w
        mk_plane(sub(r3, r1)), // Top:    y <= +w
        mk_plane(r2),          // Near:   z >= 0
        mk_plane(sub(r3, r2)), // Far:    z <= +w
    ]
}

/// Computes orthonormal left-handed light-view basis `(right, up, fwd)` matching OpenKOR's D3D7
/// main camera handedness (`det = -1`) so front/back triangle winding is identical between shadow
/// and main passes (`fwd` points from light toward ground, switching reference up near zenith).
#[must_use]
pub fn light_view_basis(light_dir: Vec3) -> (Vec3, Vec3, Vec3) {
    let fwd = normalize_vec3(light_dir, Vec3::new(0.0, 0.0, -1.0));
    let ref_up = if fwd.z.abs() > 0.99 {
        Vec3::new(0.0, 1.0, 0.0)
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    let right = normalize_vec3(cross_vec3(fwd, ref_up), Vec3::new(1.0, 0.0, 0.0));
    let up = normalize_vec3(cross_vec3(right, fwd), Vec3::new(0.0, 1.0, 0.0));
    (right, up, fwd)
}

/// Computes horizontal light yaw (`atan2(-light_dir.x, -light_dir.y)` or matching `PlacePlants`)
/// so upright billboard foliage/tree shadow quads face perpendicular to the horizontal light ray.
#[must_use]
pub fn light_horizontal_right(light_dir: Vec3) -> Vec3 {
    let horiz = Vec3::new(light_dir.x, light_dir.y, 0.0);
    let len = safe_sqrt(
        f64::from(horiz.x) * f64::from(horiz.x) + f64::from(horiz.y) * f64::from(horiz.y),
    );
    if len <= 1e-5 {
        Vec3::new(1.0, 0.0, 0.0)
    } else {
        // cross(horiz, Z_UP) = (horiz.y, -horiz.x, 0)
        Vec3::new(
            (f64::from(horiz.y) / len) as f32,
            (-f64::from(horiz.x) / len) as f32,
            0.0,
        )
    }
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = (edge1 - edge0).max(1e-6);
    let t = ((x - edge0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn dot64(a: Vec3, b: Vec3) -> f64 {
    f64::from(a.x) * f64::from(b.x)
        + f64::from(a.y) * f64::from(b.y)
        + f64::from(a.z) * f64::from(b.z)
}

fn cross_vec3(a: Vec3, b: Vec3) -> Vec3 {
    Vec3::new(
        (f64::from(a.y) * f64::from(b.z) - f64::from(a.z) * f64::from(b.y)) as f32,
        (f64::from(a.z) * f64::from(b.x) - f64::from(a.x) * f64::from(b.z)) as f32,
        (f64::from(a.x) * f64::from(b.y) - f64::from(a.y) * f64::from(b.x)) as f32,
    )
}

fn normalize_vec3(v: Vec3, fallback: Vec3) -> Vec3 {
    let len = safe_sqrt(dot64(v, v));
    if len <= 1e-9 || !len.is_finite() {
        fallback
    } else {
        Vec3::new(
            (f64::from(v.x) / len) as f32,
            (f64::from(v.y) / len) as f32,
            (f64::from(v.z) / len) as f32,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use openkor_scene::{BoundingSphere, sphere_intersects_ortho_planes};

    fn mul_vp(vp: &[f32; 16], p: Vec3) -> [f32; 4] {
        let x = f64::from(p.x);
        let y = f64::from(p.y);
        let z = f64::from(p.z);
        [
            (f64::from(vp[0]) * x + f64::from(vp[4]) * y + f64::from(vp[8]) * z + f64::from(vp[12]))
                as f32,
            (f64::from(vp[1]) * x + f64::from(vp[5]) * y + f64::from(vp[9]) * z + f64::from(vp[13]))
                as f32,
            (f64::from(vp[2]) * x
                + f64::from(vp[6]) * y
                + f64::from(vp[10]) * z
                + f64::from(vp[14])) as f32,
            (f64::from(vp[3]) * x
                + f64::from(vp[7]) * y
                + f64::from(vp[11]) * z
                + f64::from(vp[15])) as f32,
        ]
    }

    fn test_cam(pos: Vec3, yaw_rad: f32) -> CsmCameraBasis {
        let (s, c) = yaw_rad.sin_cos();
        CsmCameraBasis {
            world_pos: pos,
            right: Vec3::new(c, -s, 0.0),
            forward: Vec3::new(s, c, 0.0),
            up: Vec3::new(0.0, 0.0, 1.0),
            tan_half_x: 0.75,
            tan_half_y: 0.5625,
        }
    }

    #[test]
    fn practical_splits_are_strictly_monotonic_and_bounded() {
        for count in 2..=4 {
            let splits = compute_practical_splits(0.5, 260.0, count, CSM_SPLIT_LAMBDA);
            assert!((splits[0] - 0.5).abs() < 1e-4);
            assert!((splits[count] - 260.0).abs() < 1e-4);
            for i in 1..=count {
                assert!(
                    splits[i] > splits[i - 1],
                    "splits must be strictly increasing"
                );
            }
        }
    }

    #[test]
    fn texel_snapped_cascade_is_rotation_invariant_snaps_to_texels_and_pulls_near_back() {
        let light = normalize_vec3(Vec3::new(0.4, 0.3, -0.85), Vec3::new(0.0, 0.0, -1.0));
        let c0 = build_texel_snapped_cascade(&test_cam(Vec3::ZERO, 0.0), light, 0.5, 45.0, 1024);
        let c1 = build_texel_snapped_cascade(&test_cam(Vec3::ZERO, 0.7), light, 0.5, 45.0, 1024);
        let c2 = build_texel_snapped_cascade(&test_cam(Vec3::ZERO, 2.1), light, 0.5, 45.0, 1024);

        // Bounding sphere radius & texel size must stay identical under pure camera yaw rotation!
        assert!(
            (c0.texel_size - c1.texel_size).abs() < 1e-5
                && (c0.texel_size - c2.texel_size).abs() < 1e-5,
            "texel size must be rotation-invariant: {} vs {} vs {}",
            c0.texel_size,
            c1.texel_size,
            c2.texel_size
        );

        // Moving camera by a tiny sub-texel offset must snap world origin to exact texel-grid step.
        let p_world = Vec3::new(10.0, 20.0, 5.0);
        let ndc0 = mul_vp(&c0.light_view_proj, p_world);
        let tiny_cam = test_cam(Vec3::new(0.01, 0.01, 0.0), 0.0);
        let c_tiny = build_texel_snapped_cascade(&tiny_cam, light, 0.5, 45.0, 1024);
        let ndc_tiny = mul_vp(&c_tiny.light_view_proj, p_world);
        let du_texels = ((ndc_tiny[0] - ndc0[0]) * 0.5 * 1024.0).abs();
        let dv_texels = ((ndc_tiny[1] - ndc0[1]) * 0.5 * 1024.0).abs();
        assert!(
            (du_texels - du_texels.round()).abs() < 1e-3
                && (dv_texels - dv_texels.round()).abs() < 1e-3,
            "projected point must shift by whole texel increments (du={du_texels}, dv={dv_texels})"
        );

        // Tall caster 400 m upwind toward the light must still map inside z_ndc in [0, 1]!
        let tall_upwind = c0.sphere_center - light * 400.0;
        let ndc_tall = mul_vp(&c0.light_view_proj, tall_upwind);
        assert!(
            ndc_tall[2] >= 0.0 && ndc_tall[2] <= 1.0,
            "tall upwind caster 400 m behind sphere must stay in [0, 1] depth, got {}",
            ndc_tall[2]
        );
    }

    #[test]
    fn zenith_light_uses_safe_up_vector_and_ortho_planes_match_ndc_bounds() {
        let zenith = Vec3::new(0.0, 0.0, -1.0);
        let (r, u, f) = light_view_basis(zenith);
        assert!(r.x.is_finite() && u.y.is_finite() && f.z.is_finite());
        assert!((dot64(r, u)).abs() < 1e-5 && (dot64(r, f)).abs() < 1e-5);

        let c = build_texel_snapped_cascade(&test_cam(Vec3::ZERO, 0.0), zenith, 0.5, 50.0, 1024);
        // Sphere center must pass all 6 inward-normal planes.
        assert!(sphere_intersects_ortho_planes(
            &c.ortho_planes,
            BoundingSphere::new(c.sphere_center, 1.0)
        ));
        // Point far outside +X, -X, +Y, -Y, far-Z, and beyond near-pullback must fail.
        for outside in [
            c.sphere_center + Vec3::new(c.sphere_radius + 50.0, 0.0, 0.0),
            c.sphere_center - Vec3::new(c.sphere_radius + 50.0, 0.0, 0.0),
            c.sphere_center + Vec3::new(0.0, c.sphere_radius + 50.0, 0.0),
            c.sphere_center - Vec3::new(0.0, c.sphere_radius + 50.0, 0.0),
            c.sphere_center + Vec3::new(0.0, 0.0, 800.0),
            c.sphere_center - Vec3::new(0.0, 0.0, 300.0),
        ] {
            assert!(
                !sphere_intersects_ortho_planes(&c.ortho_planes, BoundingSphere::new(outside, 1.0)),
                "point {outside:?} should be outside ortho frustum planes"
            );
        }
    }

    #[test]
    fn csm_strength_handles_day_night_horizon_and_overcast() {
        let high_sun = normalize_vec3(Vec3::new(0.3, 0.2, -0.9), Vec3::new(0.0, 0.0, -1.0));
        assert!((compute_csm_strength(high_sun, false, 0.0) - 1.0).abs() < 1e-4);
        assert!((compute_csm_strength(high_sun, true, 0.0) - 0.55).abs() < 1e-4);

        // Overcast stillness = 1.0 reduces strength by 55% (factor 0.45).
        assert!((compute_csm_strength(high_sun, false, 1.0) - 0.45).abs() < 1e-4);

        // Below horizon threshold (-z <= 0.04) fades cleanly to 0.
        let horizon = normalize_vec3(Vec3::new(1.0, 0.0, -0.02), Vec3::new(1.0, 0.0, 0.0));
        assert_eq!(compute_csm_strength(horizon, false, 0.0), 0.0);
        let mid_dusk = normalize_vec3(Vec3::new(1.0, 0.0, -0.11), Vec3::new(1.0, 0.0, 0.0));
        let dusk_s = compute_csm_strength(mid_dusk, false, 0.0);
        assert!(dusk_s > 0.1 && dusk_s < 0.9, "mid-dusk fade={dusk_s}");

        // Zero / storm-occluded directional light luminance drops CSM strength cleanly to 0,
        // while clear moonlight/daylight preserves full strength.
        assert_eq!(
            compute_csm_strength_for_light(high_sun, true, 1.0, [0.0, 0.0, 0.0]),
            0.0
        );
        assert_eq!(
            compute_csm_strength_for_light(high_sun, false, 1.0, [0.01, 0.01, 0.01]),
            0.0
        );
        assert!(
            (compute_csm_strength_for_light(high_sun, true, 0.0, [0.18, 0.22, 0.28]) - 0.55).abs()
                < 1e-4
        );
        // Heavy nighttime storm overcast (`stillness >= 0.68`) drops moon CSM cleanly to 0.
        assert_eq!(
            compute_csm_strength_for_light(high_sun, true, 0.72, [0.18, 0.22, 0.28]),
            0.0
        );
        assert!(
            (compute_csm_strength_for_light(high_sun, false, 0.0, [0.95, 0.92, 0.88]) - 1.0).abs()
                < 1e-4
        );
    }

    #[test]
    fn staggered_cache_reuses_last_matrix_and_invalidates_on_teleport_angle_cut_and_flip() {
        let mut cache = CsmCascadeCache::new();
        let light = normalize_vec3(Vec3::new(0.3, 0.2, -0.9), Vec3::new(0.0, 0.0, -1.0));
        let mut inp = CsmPlanInput {
            quality: ShadowQuality::High,
            map_resolution: 2048,
            camera: test_cam(Vec3::ZERO, 0.0),
            light_dir: light,
            is_night: false,
            strength: 1.0,
            fog_end: 500.0,
        };

        // Frame 1 (cold cache): all 3 cascades render.
        let p1 = cache.plan_frame(&inp);
        assert!(p1.is_enabled());
        assert_eq!(p1.active_cascades, 3);
        assert!(p1.cascades[0].render_this_frame);
        assert!(p1.cascades[1].render_this_frame);
        assert!(p1.cascades[2].render_this_frame);

        // Advance smoothly by 1 m; verify staggered skip reuses cached matrix on odd frame.
        inp.camera = test_cam(Vec3::new(0.0, 1.0, 0.0), 0.0);
        let p2 = cache.plan_frame(&inp);
        let p3 = cache.plan_frame(&inp);
        // Exactly one of p2 / p3 has frame_counter odd and skips cascade 2, reusing last rendered VP!
        let (rendered, skipped) = if !p2.cascades[2].render_this_frame {
            (&p1, &p2)
        } else {
            (&p2, &p3)
        };
        assert!(
            !skipped.cascades[2].render_this_frame,
            "staggered last cascade must skip on odd frames"
        );
        assert_eq!(
            skipped.uniforms.light_view_proj[2], rendered.uniforms.light_view_proj[2],
            "skipped cascade must upload its last rendered cached view_proj"
        );

        // Teleport > 25 m forces immediate full refresh even on an odd frame!
        inp.camera = test_cam(Vec3::new(0.0, 100.0, 0.0), 0.0);
        let p_tp = cache.plan_frame(&inp);
        assert!(
            p_tp.cascades[2].render_this_frame,
            "teleport must invalidate cache"
        );

        // Sharp 180-degree angle cut forces immediate full refresh!
        inp.camera = test_cam(Vec3::new(0.0, 100.0, 0.0), core::f32::consts::PI);
        let p_cut = cache.plan_frame(&inp);
        assert!(
            p_cut.cascades[2].render_this_frame,
            "angle cut must invalidate cache"
        );

        // Day -> Night flip forces immediate full refresh!
        inp.is_night = true;
        let p_night = cache.plan_frame(&inp);
        assert!(
            p_night.cascades[2].render_this_frame,
            "is_night flip must invalidate cache"
        );

        // Sudden daytime sun-direction jump (e.g. F11 SetTimeOfDay) invalidates far cascade even
        // when `is_night` stays false and `frame_counter` is odd.
        inp.is_night = false;
        let _ = cache.plan_frame(&inp);
        let p_steady = cache.plan_frame(&inp);
        let was_skipped = !p_steady.cascades[2].render_this_frame;
        if !was_skipped {
            let _ = cache.plan_frame(&inp);
        }
        inp.light_dir = Vec3::new(-0.55, -0.25, -0.75).normalized();
        let p_sun_jump = cache.plan_frame(&inp);
        assert!(
            p_sun_jump.cascades[2].render_this_frame,
            "sudden sun direction jump must invalidate staggered far cascade"
        );

        // Zero map_resolution (unallocated targets) disables CSM cleanly instead of running at 1x1.
        inp.map_resolution = 0;
        let p_zero_res = cache.plan_frame(&inp);
        assert!(!p_zero_res.is_enabled());
        assert_eq!(p_zero_res.active_cascades, 0);
        assert_eq!(p_zero_res.uniforms.shadow_meta[2], 0);
    }

    #[test]
    fn csm_analytic_radius_and_local_anchor_prevent_far_from_origin_shimmer() {
        let mut cache = CsmCascadeCache::new();
        let town_pos = Vec3::new(3000.0, -2500.0, 10.0);
        let tower_pos = Vec3::new(3012.0, -2492.0, 18.0);
        let mut inp = CsmPlanInput {
            quality: ShadowQuality::High,
            map_resolution: 2048,
            camera: test_cam(town_pos, 0.2),
            light_dir: Vec3::new(0.4, 0.3, -0.866).normalized(),
            is_night: false,
            strength: 1.0,
            fog_end: 215.0,
        };
        let p0 = cache.plan_frame(&inp);
        // Driving past the tower with slight yaw + tiny fog drift keeps texel_size bit-identical.
        inp.camera = test_cam(town_pos + Vec3::new(2.5, 4.0, 0.0), 0.35);
        inp.fog_end = 216.2;
        let p1 = cache.plan_frame(&inp);
        assert_eq!(
            p0.uniforms.cascade_texel_size[0], p1.uniforms.cascade_texel_size[0],
            "analytic radius + quantized fog_cap must keep cascade 0 texel size bit-identical"
        );
        // Tiny real-time sun step (0.0002 rad) at 3900 m from origin must NOT shift tower shadow UV
        // by multiple texels (local snap_anchor cancels the 3900 m world-origin lever arm).
        let proj_u = |m: &[f32; 16], p: Vec3| -> f64 {
            let ndc_x = f64::from(m[0]) * f64::from(p.x)
                + f64::from(m[4]) * f64::from(p.y)
                + f64::from(m[8]) * f64::from(p.z)
                + f64::from(m[12]);
            (ndc_x * 0.5 + 0.5) * 2048.0
        };
        let u0 = proj_u(&p1.uniforms.light_view_proj[0], tower_pos);
        inp.light_dir = Vec3::new(0.4002, 0.2998, -0.866).normalized();
        let p2 = cache.plan_frame(&inp);
        let u2 = proj_u(&p2.uniforms.light_view_proj[0], tower_pos);
        let anchored_shift = (u2 - u0).abs();
        assert!(
            anchored_shift < 1.0,
            "local snap anchor must keep tower UV shift < 1 texel on 0.00056 rad sun step (got {anchored_shift:.4}; unanchored at 3900 m would jump ~70 texels)"
        );
    }
}
