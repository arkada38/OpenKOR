//! Pure-Rust dynamic environment cubemap probe (`EnvProbe`) math and amortized face scheduler.
//!
//! Coordinate convention:
//! - HT2 world space is right-handed Z-up (`X = right/east`, `Y = forward/north`, `Z = up`).
//! - WebGPU / Vulkan / Metal / DX12 cube textures use left-handed Y-up face sampling (`+X, -X,
//!   +Y, -Y, +Z, -Z`). Swizzling world reflection vectors via `d_cube = (d_ws.x, d_ws.z, d_ws.y)`
//!   (`det = -1`) maps every WebGPU cube face cleanly to a right-handed (`det = +1`) HT2 camera
//!   basis `(right, fwd, up)`, preserving standard `FrontFace::Ccw` triangle winding with zero
//!   face flips or culling inversion.

use openkor_math::{Mat3x4, Plane, Vec3};
use openkor_scene::{PortalViewState, VisibilityCamera, build_d3d_camera_matrices};

use crate::scene_submit::build_perspective_proj;
use crate::shadows::extract_ortho_frustum_planes;
use crate::types::ReflectionQuality;

/// Number of faces in a dynamic environment cubemap.
pub const ENV_PROBE_FACE_COUNT: usize = 6;

/// Probe near clip distance in meters (skips tiny near-camera geometry).
pub const ENV_PROBE_NEAR_Z: f64 = 0.5;

/// Probe far clip distance in meters (sky dome clears depth, rooms cap at 400 m).
pub const ENV_PROBE_FAR_Z: f64 = 650.0;

/// World displacement (meters) that triggers a synchronous 6-face cubemap rebuild (teleports).
pub const ENV_PROBE_TELEPORT_DIST_M: f64 = 18.0;

/// Minimum `stillness` jump that triggers a synchronous 6-face rebuild (dev weather switches).
pub const ENV_PROBE_STILLNESS_JUMP: f32 = 0.35;

/// Minimum linear distance from probe origin for small room clutter culling (`15 m`).
pub const ENV_PROBE_MIN_CLUTTER_DIST_M: f64 = 15.0;

/// Maximum room distance from probe origin (`250 m`; beyond this rooms are sub-pixel in `64²–128²`
/// cubemaps while the sky dome and atmospheric fog still cover the horizon smoothly).
pub const ENV_PROBE_MAX_ROOM_DIST_M: f64 = 250.0;

/// Right-handed (`det = +1`) HT2 Z-up camera basis `(right, fwd, up)` for cube face `face` (`0..6`)
/// matching WebGPU cube sampling under the `d_cube = (d_ws.x, d_ws.z, d_ws.y)` lookup swizzle.
#[inline]
#[must_use]
pub const fn env_probe_face_basis(face: usize) -> (Vec3, Vec3, Vec3) {
    match face {
        // Face 0: +X_cube = +X_ws (`+u = -Y_ws`, `+v_down = -Z_ws` -> `up = +Z_ws`)
        0 => (
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ),
        // Face 1: -X_cube = -X_ws (`+u = +Y_ws`, `+v_down = -Z_ws` -> `up = +Z_ws`)
        1 => (
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ),
        // Face 2: +Y_cube = +Z_ws (sky: `+u = +X_ws`, `+v_down = +Y_ws` -> `up = -Y_ws`)
        2 => (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
            Vec3::new(0.0, -1.0, 0.0),
        ),
        // Face 3: -Y_cube = -Z_ws (ground: `+u = +X_ws`, `+v_down = -Y_ws` -> `up = +Y_ws`)
        3 => (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 0.0, -1.0),
            Vec3::new(0.0, 1.0, 0.0),
        ),
        // Face 4: +Z_cube = +Y_ws (north: `+u = +X_ws`, `+v_down = -Z_ws` -> `up = +Z_ws`)
        4 => (
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ),
        // Face 5: -Z_cube = -Y_ws (south: `+u = -X_ws`, `+v_down = -Z_ws` -> `up = +Z_ws`)
        _ => (
            Vec3::new(-1.0, 0.0, 0.0),
            Vec3::new(0.0, -1.0, 0.0),
            Vec3::new(0.0, 0.0, 1.0),
        ),
    }
}

/// Builds the HT2 `VisibilityCamera` and 6 inward-normal frustum planes for cubemap `face` (`0..6`).
#[must_use]
pub fn build_env_probe_face_camera(
    origin: Vec3,
    face: usize,
    resolution: u32,
    fog_start: f64,
    fog_end: f64,
    fog_palette_idx: i32,
    ambient: [f64; 3],
) -> (VisibilityCamera, [Plane; 6]) {
    let (right, fwd, up) = env_probe_face_basis(face);
    // Camera world matrix: columns `(right, fwd, up, origin)`; view matrix is its rigid inverse.
    let cam_world = Mat3x4 {
        m: [
            right.x, right.y, right.z, fwd.x, fwd.y, fwd.z, up.x, up.y, up.z, origin.x, origin.y,
            origin.z,
        ],
    };
    let view_mat = cam_world.inverse();
    // `build_perspective_proj(fov_h, fov_w, ...)` computes `sx = 2 / fov_h`, so exact 90° FOV
    // (`tan(45°) = 1`, `sx = 1.0`, `sy = 1.0`) uses `(2.0, 2.0)` at `aspect = 1.0`.
    let proj_mat = build_perspective_proj(2.0, 2.0, false, Some(1.0));
    let res_i = resolution.max(1) as i32;
    let camera = VisibilityCamera {
        view_mat,
        proj_mat,
        viewport_width: res_i,
        viewport_height: res_i,
        near_z: ENV_PROBE_NEAR_Z,
        far_z: ENV_PROBE_FAR_Z,
        has_d3d_device: true,
        fog_start,
        fog_end,
        fog_palette_idx,
        ambient,
        ..VisibilityCamera::default()
    };
    let (view_4x4, _) =
        build_d3d_camera_matrices(&camera.view_mat, &camera.proj_mat, camera.near_z, None);
    let root_view = PortalViewState::from_camera(&camera);
    let dev_vp = root_view.to_device_viewport(&root_view, [0, 0, res_i, res_i]);
    let vp_4x4 = crate::shaders::mul_mat4_col_major(&dev_vp.proj_4x4, &view_4x4);
    let frustum_planes = extract_ortho_frustum_planes(&vp_4x4);
    (camera, frustum_planes)
}

/// One scheduled cubemap face render task for the current frame.
#[derive(Debug, Clone)]
pub struct EnvProbeFaceTask {
    pub face: u32,
    pub camera: VisibilityCamera,
    pub frustum_planes: [Plane; 6],
}

/// Per-frame environment cubemap update plan produced by [`EnvProbeCache`].
#[derive(Debug, Clone, Default)]
pub struct EnvProbeFramePlan {
    pub resolution: u32,
    pub origin: Vec3,
    pub tasks: Vec<EnvProbeFaceTask>,
    pub sync_all_faces: bool,
}

impl EnvProbeFramePlan {
    #[inline]
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.resolution > 0
    }
}

/// Stationary frame threshold before throttling steady-state `EnvProbe` updates to 1 rotating face
/// every `ENV_PROBE_IDLE_CADENCE` frames (saves GPU/CPU heat when parked at 120 Hz).
const ENV_PROBE_IDLE_THRESHOLD: u32 = 8;
const ENV_PROBE_IDLE_CADENCE: u32 = 4;

/// Deterministic scheduler for the single dynamic player-centered environment cubemap probe.
#[derive(Debug, Clone, Default)]
pub struct EnvProbeCache {
    next_bg_slot: usize,
    ground_countdown: u32,
    forward_turn: bool,
    stationary_frames: u32,
    initialized: bool,
    last_quality: ReflectionQuality,
    last_resolution: u32,
    last_origin: Option<Vec3>,
    last_cam_fwd: Option<Vec3>,
    last_ambient: Option<[f64; 3]>,
    last_is_night: Option<bool>,
    last_stillness: Option<f32>,
}

impl EnvProbeCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Forces all 6 faces to render synchronously on the next enabled frame.
    pub fn invalidate(&mut self) {
        self.initialized = false;
        self.next_bg_slot = 0;
        self.ground_countdown = 0;
        self.forward_turn = false;
        self.stationary_frames = 0;
        self.last_origin = None;
        self.last_cam_fwd = None;
        self.last_ambient = None;
        self.last_is_night = None;
        self.last_stillness = None;
    }

    /// Marks the probe stale for smooth amortized refresh (waking from idle and restarting the
    /// rotating face cursor without triggering a synchronous 6-face hitch on cluster streaming).
    pub fn mark_stale_amortized(&mut self) {
        if self.initialized {
            self.stationary_frames = 0;
            self.next_bg_slot = 0;
            self.forward_turn = true;
        }
    }

    /// Schedules either `0` faces (`Off`), `6` faces synchronously (startup, invalidation,
    /// quality change, `> 18 m` teleport, or abrupt day/night/stillness shift), or `1` amortized
    /// face/frame during normal driving:
    /// - `Medium` / `High` / `Ultra`: alternates between the primary forward horizontal face facing
    ///   `cam_fwd` and `1` rotating sky/side/back face (plus periodic ground face on `High`/`Ultra`)
    ///   so forward reflections stay fresh while bounding steady-state cubemap work to `1` face/frame.
    /// - `Low`: amortizes `1` face/frame across the 5 upper/horizontal faces (skipping the unused
    ///   straight-down ground face during steady driving).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn plan_frame(
        &mut self,
        quality: ReflectionQuality,
        max_texture_dimension_2d: u32,
        origin: Vec3,
        cam_fwd: Vec3,
        is_night: bool,
        stillness: f32,
        fog_start: f64,
        fog_end: f64,
        fog_palette_idx: i32,
        ambient: [f64; 3],
    ) -> EnvProbeFramePlan {
        let req_res = quality.cubemap_resolution();
        if req_res == 0 || max_texture_dimension_2d == 0 {
            self.last_quality = quality;
            self.last_resolution = 0;
            self.initialized = false;
            return EnvProbeFramePlan::default();
        }
        let max_pow2 = max_texture_dimension_2d.max(16);
        let resolution = req_res.min(max_pow2);

        let origin_safe = if origin.x.is_finite() && origin.y.is_finite() && origin.z.is_finite() {
            origin
        } else {
            Vec3::ZERO
        };
        let stillness_safe = if stillness.is_finite() {
            stillness.clamp(0.0, 1.0)
        } else {
            0.0
        };

        let teleported = self.last_origin.is_some_and(|prev| {
            let d2 = (origin_safe - prev).length_sq();
            !d2.is_finite() || d2 > ENV_PROBE_TELEPORT_DIST_M * ENV_PROBE_TELEPORT_DIST_M
        });
        let weather_jumped = self.last_is_night.is_some_and(|n| n != is_night)
            || self
                .last_stillness
                .is_some_and(|s| (stillness_safe - s).abs() > ENV_PROBE_STILLNESS_JUMP);
        let quality_changed = quality != self.last_quality || resolution != self.last_resolution;

        let horiz_len = (f64::from(cam_fwd.x) * f64::from(cam_fwd.x)
            + f64::from(cam_fwd.y) * f64::from(cam_fwd.y))
        .sqrt();
        let (fx, fy) = if horiz_len > 1e-4 && horiz_len.is_finite() {
            (
                f64::from(cam_fwd.x) / horiz_len,
                f64::from(cam_fwd.y) / horiz_len,
            )
        } else {
            (0.0, 1.0)
        };
        let cam_fwd_norm = Vec3::new(fx as f32, fy as f32, 0.0);

        let moved = self.last_origin.is_none_or(|prev| {
            let d2 = (origin_safe - prev).length_sq();
            !d2.is_finite() || d2 > 0.05 * 0.05
        });
        let rotated = self.last_cam_fwd.is_none_or(|prev| {
            let dot = f64::from(prev.x) * fx + f64::from(prev.y) * fy;
            !dot.is_finite() || dot < 0.9999
        });
        let ambient_shifted = self.last_ambient.is_none_or(|prev| {
            (prev[0] - ambient[0]).abs() > 0.005
                || (prev[1] - ambient[1]).abs() > 0.005
                || (prev[2] - ambient[2]).abs() > 0.005
        });

        let sync_all = !self.initialized || quality_changed || teleported || weather_jumped;
        let faces: Vec<usize> = if sync_all {
            self.next_bg_slot = 0;
            self.ground_countdown = 12;
            self.forward_turn = true;
            self.stationary_frames = 0;
            (0..ENV_PROBE_FACE_COUNT).collect()
        } else {
            // Useful sky + horizon faces (excludes `-Z_ws` straight-down ground face `3`).
            const UPPER_FACES: [usize; 5] = [0, 1, 2, 4, 5];
            const HORIZ_FACES: [usize; 4] = [0, 1, 4, 5];

            if moved || rotated || ambient_shifted {
                self.stationary_frames = 0;
            } else {
                self.stationary_frames = self.stationary_frames.saturating_add(1);
            }

            if self.stationary_frames >= ENV_PROBE_IDLE_THRESHOLD {
                if self
                    .stationary_frames
                    .is_multiple_of(ENV_PROBE_IDLE_CADENCE)
                {
                    let f = UPPER_FACES[self.next_bg_slot % UPPER_FACES.len()];
                    self.next_bg_slot = (self.next_bg_slot + 1) % UPPER_FACES.len();
                    vec![f]
                } else {
                    Vec::new()
                }
            } else {
                let mut out = Vec::with_capacity(1);
                match quality {
                    ReflectionQuality::Off => {}
                    ReflectionQuality::Low => {
                        let f = UPPER_FACES[self.next_bg_slot % UPPER_FACES.len()];
                        self.next_bg_slot = (self.next_bg_slot + 1) % UPPER_FACES.len();
                        out.push(f);
                    }
                    ReflectionQuality::Medium
                    | ReflectionQuality::High
                    | ReflectionQuality::Ultra => {
                        let mut best_face = 4usize;
                        let mut best_dot = f64::NEG_INFINITY;
                        for &hf in &HORIZ_FACES {
                            let (_, fwd, _) = env_probe_face_basis(hf);
                            let d = f64::from(fwd.x) * fx + f64::from(fwd.y) * fy;
                            if d > best_dot {
                                best_dot = d;
                                best_face = hf;
                            }
                        }
                        if self.forward_turn {
                            out.push(best_face);
                        } else if matches!(
                            quality,
                            ReflectionQuality::High | ReflectionQuality::Ultra
                        ) && self.ground_countdown == 0
                        {
                            self.ground_countdown = 12;
                            out.push(3);
                        } else {
                            if matches!(quality, ReflectionQuality::High | ReflectionQuality::Ultra)
                            {
                                self.ground_countdown = self.ground_countdown.saturating_sub(1);
                            }
                            let bg_pool: Vec<usize> = UPPER_FACES
                                .into_iter()
                                .filter(|&f| f != best_face)
                                .collect();
                            let bg = bg_pool[self.next_bg_slot % bg_pool.len()];
                            self.next_bg_slot = (self.next_bg_slot + 1) % bg_pool.len();
                            out.push(bg);
                        }
                        self.forward_turn = !self.forward_turn;
                    }
                }
                out
            }
        };

        let mut tasks = Vec::with_capacity(faces.len());
        for f in faces {
            let (camera, frustum_planes) = build_env_probe_face_camera(
                origin_safe,
                f,
                resolution,
                fog_start,
                fog_end,
                fog_palette_idx,
                ambient,
            );
            tasks.push(EnvProbeFaceTask {
                face: f as u32,
                camera,
                frustum_planes,
            });
        }

        self.initialized = true;
        self.last_quality = quality;
        self.last_resolution = resolution;
        self.last_origin = Some(origin_safe);
        self.last_cam_fwd = Some(cam_fwd_norm);
        self.last_ambient = Some(ambient);
        self.last_is_night = Some(is_night);
        self.last_stillness = Some(stillness_safe);

        EnvProbeFramePlan {
            resolution,
            origin: origin_safe,
            tasks,
            sync_all_faces: sync_all,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_six_face_bases_are_orthonormal_right_handed_and_match_webgpu_swizzle() {
        // Expected WebGPU cube sampling axes after `d_cube = (d_ws.x, d_ws.z, d_ws.y)`:
        // Each face's `(fwd_ws, right_ws, up_ws)` must satisfy `right x fwd = up` (`det = +1`)
        // and map an off-axis point `fwd + 0.3 * right + 0.2 * up` into the expected WebGPU
        // `(sc, tc)` quadrant `(u > 0.5, v < 0.5)` (`v = 0` is top = `+up`).
        for face in 0..ENV_PROBE_FACE_COUNT {
            let (right, fwd, up) = env_probe_face_basis(face);
            assert!((right.length() - 1.0).abs() < 1e-6);
            assert!((fwd.length() - 1.0).abs() < 1e-6);
            assert!((up.length() - 1.0).abs() < 1e-6);
            assert!(right.dot(fwd).abs() < 1e-6);
            assert!(right.dot(up).abs() < 1e-6);
            assert!(fwd.dot(up).abs() < 1e-6);
            let cross = right.cross(fwd);
            assert!(
                (cross - up).length() < 1e-6,
                "face {face} must be right-handed (det = +1): right x fwd = {cross:?}, up = {up:?}"
            );

            // Verify WebGPU Table 15.1 cube lookup for off-axis direction `fwd + 0.3*right + 0.2*up`.
            let d_ws = fwd + right * 0.3 + up * 0.2;
            let cx = d_ws.x;
            let cy = d_ws.z;
            let cz = d_ws.y;
            let (maj, sc, tc) = match face {
                0 => (cx, -cz, -cy),
                1 => (-cx, cz, -cy),
                2 => (cy, cx, cz),
                3 => (-cy, cx, -cz),
                4 => (cz, cx, -cy),
                _ => (-cz, -cx, -cy),
            };
            assert!(maj > 0.9, "face {face} major axis mismatch: {maj}");
            let u = 0.5 * (sc / maj) + 0.5;
            let v = 0.5 * (tc / maj) + 0.5;
            assert!(
                (u - 0.65).abs() < 1e-5,
                "face {face} u={u} expected 0.65 (+right)"
            );
            assert!(
                (v - 0.40).abs() < 1e-5,
                "face {face} v={v} expected 0.40 (+up -> top)"
            );
        }
    }

    #[test]
    fn env_probe_cache_amortizes_steady_driving_and_syncs_on_teleport_weather_and_invalidate() {
        let mut cache = EnvProbeCache::new();
        let amb = [0.4, 0.45, 0.5];
        let fwd_y = Vec3::new(0.0, 1.0, 0.0);
        let fwd_diag = Vec3::new(0.707, 0.707, 0.0);

        // Off produces 0 faces.
        let p_off = cache.plan_frame(
            ReflectionQuality::Off,
            2048,
            Vec3::ZERO,
            fwd_y,
            false,
            0.0,
            100.0,
            600.0,
            8,
            amb,
        );
        assert!(!p_off.is_enabled());
        assert!(p_off.tasks.is_empty());

        // Frame 0 on High schedules all 6 faces synchronously at 128x128.
        let p0 = cache.plan_frame(
            ReflectionQuality::High,
            2048,
            Vec3::ZERO,
            fwd_y,
            false,
            0.0,
            100.0,
            600.0,
            8,
            amb,
        );
        assert!(p0.sync_all_faces);
        assert_eq!(p0.resolution, 128);
        assert_eq!(p0.tasks.len(), 6);

        // Steady driving on High facing +Y alternates forward face 4 (even frames) and 1 rotating
        // sky/side/back face (odd frames), strictly 1 face/frame.
        let mut fwd_seen = Vec::new();
        let mut bg_seen = Vec::new();
        for step in 0..8 {
            let p = cache.plan_frame(
                ReflectionQuality::High,
                2048,
                Vec3::new(0.0, (step + 1) as f32, 0.0),
                fwd_y,
                false,
                0.0,
                100.0,
                600.0,
                8,
                amb,
            );
            assert!(!p.sync_all_faces);
            assert_eq!(p.tasks.len(), 1);
            if step % 2 == 0 {
                fwd_seen.push(p.tasks[0].face);
            } else {
                bg_seen.push(p.tasks[0].face);
            }
        }
        assert_eq!(fwd_seen, vec![4, 4, 4, 4]);
        assert_eq!(bg_seen, vec![0, 1, 2, 5]);

        // Diagonal look (+X, +Y) stays bounded to 1 face/frame.
        let p_diag = cache.plan_frame(
            ReflectionQuality::High,
            2048,
            Vec3::new(0.0, 9.0, 0.0),
            fwd_diag,
            false,
            0.0,
            100.0,
            600.0,
            8,
            amb,
        );
        assert!(!p_diag.sync_all_faces);
        assert_eq!(p_diag.tasks.len(), 1);

        // Amortized stale refresh (cluster streaming) does NOT trigger a 6-face hitch.
        cache.mark_stale_amortized();
        let p_stream = cache.plan_frame(
            ReflectionQuality::High,
            2048,
            Vec3::new(0.0, 9.5, 0.0),
            fwd_y,
            false,
            0.0,
            100.0,
            600.0,
            8,
            amb,
        );
        assert!(!p_stream.sync_all_faces);
        assert_eq!(p_stream.tasks.len(), 1);
        assert_eq!(p_stream.tasks[0].face, 4);

        // Teleport > 18 m triggers synchronous 6-face rebuild.
        let p_tp = cache.plan_frame(
            ReflectionQuality::High,
            2048,
            Vec3::new(0.0, 60.0, 0.0),
            fwd_y,
            false,
            0.0,
            100.0,
            600.0,
            8,
            amb,
        );
        assert!(p_tp.sync_all_faces);
        assert_eq!(p_tp.tasks.len(), 6);

        // Day -> Night flip triggers synchronous 6-face rebuild.
        let p_night = cache.plan_frame(
            ReflectionQuality::High,
            2048,
            Vec3::new(0.0, 61.0, 0.0),
            fwd_y,
            true,
            0.0,
            100.0,
            600.0,
            8,
            amb,
        );
        assert!(p_night.sync_all_faces);
        assert_eq!(p_night.tasks.len(), 6);

        // Low amortizes 1 face/frame over the 5 sky+horizon faces (skipping ground face 3).
        cache.invalidate();
        let p_low0 = cache.plan_frame(
            ReflectionQuality::Low,
            2048,
            Vec3::new(0.0, 61.0, 0.0),
            fwd_y,
            true,
            0.0,
            100.0,
            600.0,
            8,
            amb,
        );
        assert!(p_low0.sync_all_faces);
        assert_eq!(p_low0.resolution, 64);
        assert_eq!(p_low0.tasks.len(), 6);
        let mut low_cycle = Vec::new();
        for step in 0..5 {
            let p = cache.plan_frame(
                ReflectionQuality::Low,
                2048,
                Vec3::new(0.0, 61.0 + step as f32 * 0.5, 0.0),
                fwd_y,
                true,
                0.0,
                100.0,
                600.0,
                8,
                amb,
            );
            assert!(!p.sync_all_faces);
            assert_eq!(p.tasks.len(), 1);
            low_cycle.push(p.tasks[0].face);
        }
        assert_eq!(low_cycle, vec![0, 1, 2, 4, 5]);

        // Stationary camera throttling: after `ENV_PROBE_IDLE_THRESHOLD` identical stationary
        // frames, cadence drops to 1 rotating face every `ENV_PROBE_IDLE_CADENCE` frames and
        // wakes immediately on movement.
        let mut idle_cache = EnvProbeCache::new();
        let pos = Vec3::new(10.0, 20.0, 2.0);
        let p_init = idle_cache.plan_frame(
            ReflectionQuality::High,
            2048,
            pos,
            fwd_y,
            false,
            0.0,
            100.0,
            600.0,
            8,
            amb,
        );
        assert_eq!(p_init.tasks.len(), 6);
        let mut idle_zero_frames = 0usize;
        let mut idle_one_frames = 0usize;
        for _ in 0..(ENV_PROBE_IDLE_THRESHOLD + ENV_PROBE_IDLE_CADENCE * 2) {
            let p = idle_cache.plan_frame(
                ReflectionQuality::High,
                2048,
                pos,
                fwd_y,
                false,
                0.0,
                100.0,
                600.0,
                8,
                amb,
            );
            if p.tasks.is_empty() {
                idle_zero_frames += 1;
            } else if p.tasks.len() == 1 {
                idle_one_frames += 1;
            }
        }
        assert!(
            idle_zero_frames >= 4,
            "stationary camera must skip idle frames"
        );
        assert!(
            idle_one_frames >= 2,
            "stationary camera must still trickle 1 rotating face"
        );
        let p_wake = idle_cache.plan_frame(
            ReflectionQuality::High,
            2048,
            Vec3::new(10.0, 20.5, 2.0),
            fwd_y,
            false,
            0.0,
            100.0,
            600.0,
            8,
            amb,
        );
        assert_eq!(
            p_wake.tasks.len(),
            1,
            "moving camera must resume steady 1-face/frame EnvProbe cadence immediately"
        );
    }
}
