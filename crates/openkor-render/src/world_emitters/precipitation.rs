use crate::engine::RenderEngine;
use crate::formats_upload::SceneAssetBank;
use crate::types::{BlendFactor, CullMode, Draw3DState, RenderError, TexAddress, Vertex3D};
use openkor_math::Vec3;
use openkor_scene::{
    ClusterId, PortalViewState, SceneGraph, build_d3d_camera_matrices, compile_fog_ambient,
};
use openkor_vfs::Vfs;

use super::{DetRng, WorldEmitterCamera, build_named_material_draw_state};

// ============================================================================
// PrecipitationVisuals (`CRain`, `CSnow`, `CDrops` — `src/truck/effects.cpp`)
// ============================================================================

/// Live per-frame inputs driving [`PrecipitationVisuals`] (`CRain`, `CSnow`, `CDrops`).
#[derive(Debug, Clone, Copy)]
pub struct PrecipitationLiveInput {
    /// Elapsed visual time delta in seconds (clamped internally to `[0.0, 0.1]`).
    pub dt_secs: f32,
    /// Retail `WeatherRuntime::wave_value(0.0)` in `[0.0, 1.0]` (`>= 0.7` = precipitating).
    pub weather_wave: f32,
    /// True when the player is inside a tunnel / roof (`clear_windscreen_rain`).
    pub under_roof: bool,
    /// Wind/lamp lateral rain drift scalar (`WeatherRuntime` `lamp_level`).
    pub wind_y: f32,
    /// Player vehicle horizontal speed in m/s (offsets spawn origin forward by `0.3 * speed`).
    pub vehicle_speed_mps: f32,
    /// Current root palette entry `8` RGB (used by retail HSL tinting for rain/splashes).
    pub fog_palette_rgb: [u8; 3],
    /// Current daylight brightness in `[0.0, 1.0]` (`WeatherRuntime::brightness`, used for snow night darkening).
    pub brightness: f32,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct FallingDrop {
    pos: Vec3,
    vel: Vec3,
    life: f32,
    pub(super) is_snow: bool,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct SurfaceSplash {
    pub(super) pos: Vec3,
    age: f32,
    size: f32,
    is_water: bool,
}

#[derive(Debug, Clone, Copy)]
struct CachedSurfaceHit {
    pos: Vec3,
    is_water: bool,
}

/// Retail `Eff_PaletteColor` RGB->HSL->RGB helper (`src/truck/effects.cpp:3762-3791`).
#[must_use]
pub fn rgb_to_hsl_mod(
    rgb: [u8; 3],
    sat_mul: f32,
    sat_add: f32,
    lum_mul: f32,
    lum_add: f32,
) -> [f32; 4] {
    let r = f32::from(rgb[0]) / 255.0;
    let g = f32::from(rgb[1]) / 255.0;
    let b = f32::from(rgb[2]) / 255.0;
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let d = max - min;
    let l0 = 0.5 * (max + min);
    let s0 = if d <= 1e-5 {
        0.0
    } else if l0 < 0.5 {
        d / (max + min).max(1e-5)
    } else {
        d / (2.0 - max - min).max(1e-5)
    };
    let h = if d <= 1e-5 {
        0.0
    } else if (max - r).abs() <= 1e-5 {
        ((g - b) / d + if g < b { 6.0 } else { 0.0 }) / 6.0
    } else if (max - g).abs() <= 1e-5 {
        ((b - r) / d + 2.0) / 6.0
    } else {
        ((r - g) / d + 4.0) / 6.0
    };
    let s = (s0 * sat_mul + sat_add).clamp(0.0, 1.0);
    let l = (l0 * lum_mul + lum_add).clamp(0.0, 1.0);
    let hue_to_rgb = |p: f32, q: f32, mut t: f32| {
        if t < 0.0 {
            t += 1.0;
        }
        if t > 1.0 {
            t -= 1.0;
        }
        if t < 1.0 / 6.0 {
            p + (q - p) * 6.0 * t
        } else if t < 0.5 {
            q
        } else if t < 2.0 / 3.0 {
            p + (q - p) * (2.0 / 3.0 - t) * 6.0
        } else {
            p
        }
    };
    let (rr, gg, bb) = if s <= 1e-5 {
        (l, l, l)
    } else {
        let q = if l < 0.5 {
            l * (1.0 + s)
        } else {
            l + s - l * s
        };
        let p = 2.0 * l - q;
        (
            hue_to_rgb(p, q, h + 1.0 / 3.0),
            hue_to_rgb(p, q, h),
            hue_to_rgb(p, q, h - 1.0 / 3.0),
        )
    };
    [
        rr.clamp(0.0, 1.0),
        gg.clamp(0.0, 1.0),
        bb.clamp(0.0, 1.0),
        1.0,
    ]
}

/// Stationary fading ground snow flake (`CDrops` / `DropEmitterSnow`–).
#[derive(Debug, Clone, Copy)]
pub(super) struct GroundSnowFlake {
    pub(super) pos: Vec3,
    pub(super) phase: f32,
}

/// Pure-Rust port of retail `CRain` (`txr\rain.txr`), `CSnow` (`txr\snow.txr`), `CDrops` ground
/// snow (`DropEmitterSnow`), and `CDrops` road/asphalt & water splashes (`txr\drop.txr`).
pub struct PrecipitationVisuals {
    pub(super) falling: Vec<FallingDrop>,
    pub(super) splashes: Vec<SurfaceSplash>,
    pub(super) ground_snow: Vec<GroundSnowFlake>,
    hit_ring: Vec<CachedSurfaceHit>,
    hit_cursor: usize,
    fall_emit_accum: f32,
    splash_emit_accum: f32,
    pub(super) ground_snow_accum: f32,
    splash_probe_accum: f32,
    rng: DetRng,
    last_cam_pos: Option<Vec3>,
    scratch_rain: Vec<Vertex3D>,
    pub(super) scratch_snow: Vec<Vertex3D>,
    scratch_drops: Vec<Vertex3D>,
}

impl Default for PrecipitationVisuals {
    fn default() -> Self {
        Self::new()
    }
}

impl PrecipitationVisuals {
    const MAX_FALLING: usize = 2000;
    const MAX_SPLASHES: usize = 900;
    const MAX_GROUND_SNOW: usize = 256;
    const HIT_RING_CAP: usize = 64;
    const SPLASH_MAX_AGE: f32 = 0.15;
    const RAIN_SPLASH_Z_OFFSET: f32 = 0.02;
    const GROUND_SNOW_SIZE: f32 = 0.19;
    const GROUND_SNOW_Z_OFFSET: f32 = 0.25;
    const GROUND_SNOW_ALPHA_SCALE: f32 = 191.25 / 255.0;

    #[must_use]
    pub fn new() -> Self {
        Self {
            falling: Vec::with_capacity(Self::MAX_FALLING),
            splashes: Vec::with_capacity(Self::MAX_SPLASHES),
            ground_snow: Vec::with_capacity(Self::MAX_GROUND_SNOW),
            hit_ring: Vec::with_capacity(Self::HIT_RING_CAP),
            hit_cursor: 0,
            fall_emit_accum: 0.0,
            splash_emit_accum: 0.0,
            ground_snow_accum: 0.0,
            // Seed full 60 Hz burst so frame 1 / headless single-frame renders populate hits immediately.
            splash_probe_accum: 10.0,
            rng: DetRng::new(0x5241_494E),
            last_cam_pos: None,
            scratch_rain: Vec::new(),
            scratch_snow: Vec::new(),
            scratch_drops: Vec::new(),
        }
    }

    /// Clears all live particles and cached surface hits (call on world unload / new game).
    pub fn reset(&mut self) {
        self.falling.clear();
        self.splashes.clear();
        self.ground_snow.clear();
        self.hit_ring.clear();
        self.hit_cursor = 0;
        self.fall_emit_accum = 0.0;
        self.splash_emit_accum = 0.0;
        self.ground_snow_accum = 0.0;
        self.splash_probe_accum = 10.0;
        self.last_cam_pos = None;
    }

    /// Consumes a `dt`-scaled splash/snow surface-raycast probe budget bounded to the retail
    /// 60 Hz burst (`10` rain / `6` snow probes per 1/60 s), keeping raycast CPU cost invariant
    /// across 60, 144, 240, and 600+ FPS.
    pub(super) fn take_splash_probe_count(&mut self, dt: f32, is_rain: bool) -> usize {
        if dt <= 0.0 || !dt.is_finite() {
            return 0;
        }
        let burst = if is_rain { 10.0_f32 } else { 6.0_f32 };
        self.splash_probe_accum = (self.splash_probe_accum + dt * (burst * 60.0)).min(burst);
        let probes = self.splash_probe_accum.floor() as usize;
        self.splash_probe_accum -= probes as f32;
        probes
    }

    #[inline]
    fn rand01(&mut self) -> f32 {
        (self.rng.next_i32() as f32) * (1.0 / 32767.0)
    }

    /// Steps and submits `CRain`, `CSnow`, and `CDrops` surface splashes into `engine`.
    ///
    /// `sample_surface(x, y, ref_z)` performs a read-only vertical surface probe returning
    /// `Some((surface_z, is_water))` for asphalt/ground/sea hits.
    #[allow(clippy::too_many_arguments)]
    pub fn step_and_render<F>(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        common_cluster: ClusterId,
        ctx: &WorldEmitterCamera<'_>,
        input: &PrecipitationLiveInput,
        vfs: Option<&dyn Vfs>,
        mut sample_surface: F,
    ) -> Result<usize, RenderError>
    where
        F: FnMut(f32, f32, f32) -> Option<(f32, bool)>,
    {
        let cam_pos = ctx.camera_world_pos;
        if let Some(prev) = self.last_cam_pos
            && (cam_pos - prev).length() > 80.0
        {
            self.reset();
        }
        self.last_cam_pos = Some(cam_pos);

        let dt = input.dt_secs.clamp(0.0, 0.1);
        let precipitating = input.weather_wave >= 0.7 && !input.under_roof;
        let is_rain = precipitating && cam_pos.z > 0.0 && cam_pos.z < 475.0;
        let is_snow = precipitating && cam_pos.z >= 470.0 && cam_pos.z < 580.0;

        // Camera horizontal forward axis from `view_mat` rows (Z-up world).
        let vm = &ctx.camera.view_mat.m;
        let cam_fwd = Vec3::new(vm[1], vm[4], vm[7]).normalized();
        let mut fwd_xy = Vec3::new(cam_fwd.x, cam_fwd.y, 0.0);
        if fwd_xy.length() < 1e-4 {
            fwd_xy = Vec3::new(-ctx.camera_yaw.sin(), ctx.camera_yaw.cos(), 0.0);
        } else {
            fwd_xy = fwd_xy.normalized();
        }
        let right_xy = Vec3::new(fwd_xy.y, -fwd_xy.x, 0.0);

        // 1. Advance existing falling rain / snow particles (`Fx_EmitterStep`).
        let floor_z = cam_pos.z - 12.0;
        let wind_vec = Vec3::new(0.0, input.wind_y, 0.0);
        self.falling.retain_mut(|p| {
            let grav = if p.is_snow { 0.0 } else { -0.8 };
            p.vel.z += grav * dt;
            p.pos += p.vel * dt;
            p.life -= 0.06 * dt;
            p.life > 0.0 && p.pos.z > floor_z
        });

        // 2. Spawn new falling streaks inside the forward camera wedge (`CRain` / `CSnow`).
        if (is_rain || is_snow) && dt > 0.0 {
            let intensity = ((input.weather_wave - 0.7) * 3.333_333_3).clamp(0.5, 1.0);
            let rate = if is_snow { 95.0 } else { 1800.0 } * intensity;
            self.fall_emit_accum = (self.fall_emit_accum + dt * rate).min(360.0);
            let spawn_n = self.fall_emit_accum as usize;
            self.fall_emit_accum -= spawn_n as f32;

            let origin = cam_pos + fwd_xy * (0.3 * input.vehicle_speed_mps.abs().min(50.0));
            let spread = if is_snow { 30.0 } else { 15.0 };
            let spawn_h = if is_snow { 7.0 } else { 10.0 };
            let half_fov_tan = 0.92_f32;
            for _ in 0..spawn_n {
                if self.falling.len() >= Self::MAX_FALLING {
                    break;
                }
                let depth = 2.2 + self.rand01() * spread;
                let lateral = (self.rand01() * 2.0 - 1.0) * depth * half_fov_tan;
                let z_jitter = self.rand01() * spawn_h;
                let pos =
                    origin + fwd_xy * depth + right_xy * lateral + Vec3::new(0.0, 0.0, z_jitter);
                let vel = if is_snow {
                    Vec3::new(
                        (self.rand01() - 0.5) * 1.4,
                        (self.rand01() - 0.5) * 1.4 + wind_vec.y * 0.2,
                        -7.0 * (1.0 + 0.5 * self.rand01()),
                    )
                } else {
                    Vec3::new(
                        wind_vec.x * 0.2,
                        wind_vec.y * 0.2,
                        -30.0 * (1.0 + 0.5 * self.rand01()),
                    )
                };
                self.falling.push(FallingDrop {
                    pos,
                    vel,
                    life: 1.0,
                    is_snow,
                });
            }
        }

        // 3. Advance existing road/water splashes (`CDrops`) and stationary ground snow (`DropEmitterSnow`).
        self.splashes.retain_mut(|s| {
            s.age += dt;
            s.age < Self::SPLASH_MAX_AGE
        });
        self.ground_snow.retain_mut(|g| {
            g.phase -= dt;
            g.phase > 0.0 && (g.pos - cam_pos).length() <= 100.0
        });
        if !is_snow {
            self.ground_snow_accum = 0.0;
        }

        // 4. Probe road/asphalt & water surfaces in the forward FOV wedge for rain splashes or ground snow.
        if (is_rain || is_snow) && dt > 0.0 {
            let base_dist = 4.5 + 0.1 * input.vehicle_speed_mps.abs().min(50.0);
            let probes = self.take_splash_probe_count(dt, is_rain);
            for _ in 0..probes {
                let dist = base_dist + self.rand01() * 44.0;
                let lateral = (self.rand01() * 2.0 - 1.0) * dist * 0.65;
                let probe_xy = cam_pos + fwd_xy * dist + right_xy * lateral;
                if let Some((gz, is_water)) = sample_surface(probe_xy.x, probe_xy.y, cam_pos.z) {
                    let hit = CachedSurfaceHit {
                        pos: Vec3::new(probe_xy.x, probe_xy.y, gz),
                        is_water,
                    };
                    if self.hit_ring.len() < Self::HIT_RING_CAP {
                        self.hit_ring.push(hit);
                    } else {
                        self.hit_ring[self.hit_cursor] = hit;
                        self.hit_cursor = (self.hit_cursor + 1) % Self::HIT_RING_CAP;
                    }
                }
            }
            // Drop stale ring entries that fell behind or > 95 m away (`g_es64c1f8 = 100.0`).
            self.hit_ring.retain(|h| {
                (h.pos - cam_pos).length() <= 95.0 && (h.pos - cam_pos).dot(fwd_xy) > 1.0
            });

            if !self.hit_ring.is_empty() {
                let intensity = ((input.weather_wave - 0.7) * 3.333_333_3).clamp(0.5, 1.0);
                let ring_len = self.hit_ring.len();
                if is_rain {
                    self.splash_emit_accum =
                        (self.splash_emit_accum + dt * 420.0 * intensity).min(96.0);
                    let spawn_n = self.splash_emit_accum as usize;
                    self.splash_emit_accum -= spawn_n as f32;
                    for _ in 0..spawn_n {
                        if self.splashes.len() >= Self::MAX_SPLASHES {
                            break;
                        }
                        let idx = (self.rng.next_i32() as usize) % ring_len;
                        let base = self.hit_ring[idx];
                        let jx = (self.rand01() - 0.5) * 1.4;
                        let jy = (self.rand01() - 0.5) * 1.4;
                        let age = self.rand01() * 0.03;
                        self.splashes.push(SurfaceSplash {
                            pos: Vec3::new(
                                base.pos.x + jx,
                                base.pos.y + jy,
                                base.pos.z + Self::RAIN_SPLASH_Z_OFFSET,
                            ),
                            age,
                            size: if base.is_water { 0.375 } else { 0.25 },
                            is_water: base.is_water,
                        });
                    }
                }
                if is_snow {
                    // Retail `DropEmitterSnow` (`mSpawnInterval = 0.01 s` = constant 100 flakes/s).
                    self.ground_snow_accum = (self.ground_snow_accum + dt * 100.0).min(32.0);
                    let spawn_n = self.ground_snow_accum as usize;
                    self.ground_snow_accum -= spawn_n as f32;
                    for _ in 0..spawn_n {
                        if self.ground_snow.len() >= Self::MAX_GROUND_SNOW {
                            break;
                        }
                        let idx = (self.rng.next_i32() as usize) % ring_len;
                        let base = self.hit_ring[idx];
                        let jx = self.rand01() - 0.5;
                        let jy = self.rand01() - 0.5;
                        self.ground_snow.push(GroundSnowFlake {
                            pos: Vec3::new(
                                base.pos.x + jx,
                                base.pos.y + jy,
                                base.pos.z + Self::GROUND_SNOW_Z_OFFSET,
                            ),
                            phase: 1.0,
                        });
                    }
                }
            }
        }

        self.render_only(engine, assets, graph, common_cluster, ctx, input, vfs)
    }

    /// Renders currently active falling rain/snow and surface splashes into `ctx` without
    /// stepping simulation state (used for both main pass and rear-view / side mirror passes).
    #[allow(clippy::too_many_arguments)]
    pub fn render_only(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        common_cluster: ClusterId,
        ctx: &WorldEmitterCamera<'_>,
        input: &PrecipitationLiveInput,
        vfs: Option<&dyn Vfs>,
    ) -> Result<usize, RenderError> {
        if self.falling.is_empty() && self.splashes.is_empty() && self.ground_snow.is_empty() {
            return Ok(0);
        }

        let cam_pos = ctx.camera_world_pos;
        let wind_vec = Vec3::new(0.0, input.wind_y, 0.0);
        let vm = &ctx.camera.view_mat.m;
        let cam_right = Vec3::new(vm[0], vm[3], vm[6]).normalized();
        let cam_fwd = Vec3::new(vm[1], vm[4], vm[7]).normalized();
        let right_xy = {
            let r = Vec3::new(cam_fwd.y, -cam_fwd.x, 0.0);
            if r.length_sq() > 1e-6 {
                r.normalized()
            } else {
                cam_right
            }
        };

        // 5. Build retail triangle buffers (`Fx_SmokeSheets`, `Shafts_Draw`, `Sprites_Draw`).
        self.scratch_rain.clear();
        self.scratch_snow.clear();
        self.scratch_drops.clear();

        // Retail `CRain` (`s*=0.5, l+=0.425`), `CSnow` (`clamp(brightness*1.25, 0.25, 0.76)` with
        // unattenuated texture alpha via vertex alpha `1.0`), and `CDrops` (`s*=0.5, l+=0.17` road / `+0.305` water).
        let rain_color = rgb_to_hsl_mod(input.fog_palette_rgb, 0.5, 0.0, 1.0, 0.425);
        let snow_gv = (input.brightness * 1.25).clamp(0.25, 0.76);
        let snow_color = [snow_gv, snow_gv, snow_gv, 1.0];
        let road_drop_color = rgb_to_hsl_mod(input.fog_palette_rgb, 0.5, 0.0, 1.0, 0.17);
        let water_drop_color = rgb_to_hsl_mod(input.fog_palette_rgb, 0.5, 0.0, 1.0, 0.305);

        for p in &self.falling {
            let d = (p.pos - cam_pos).dot(cam_fwd) as f32;
            if d <= 2.0 {
                continue;
            }
            if p.is_snow {
                // Retail `Shafts_Draw` (`effects.cpp:7066-7106`): world-vertical `+Z`,
                // top = `p + (0,0,0.05*k)`, base = `p + (0,0,-0.05) ± right_xy*(0.05*k)`.
                let k = (d * 0.1 + 0.2) * 0.05;
                let v0 = Vec3::new(p.pos.x, p.pos.y, p.pos.z + k);
                let base = Vec3::new(p.pos.x, p.pos.y, p.pos.z - 0.05);
                let v1 = base + right_xy * k;
                let v2 = base - right_xy * k;
                self.scratch_snow.push(Vertex3D::from_f32_color(
                    [v0.x, v0.y, v0.z],
                    [0.0, 0.0, 1.0],
                    snow_color,
                    [0.5, 0.0],
                    [0.0, 0.0],
                ));
                self.scratch_snow.push(Vertex3D::from_f32_color(
                    [v1.x, v1.y, v1.z],
                    [0.0, 0.0, 1.0],
                    snow_color,
                    [1.0, 1.0],
                    [0.0, 0.0],
                ));
                self.scratch_snow.push(Vertex3D::from_f32_color(
                    [v2.x, v2.y, v2.z],
                    [0.0, 0.0, 1.0],
                    snow_color,
                    [0.0, 1.0],
                    [0.0, 0.0],
                ));
            } else {
                // Exact retail `Fx_SmokeSheets` (`effects.cpp:7762-7804`).
                let t = d * 0.025 + 0.25;
                let u = d * 0.5 + 8.0;
                let v0 = Vec3::new(p.pos.x, p.pos.y, p.pos.z + 0.1 * u);
                let base = Vec3::new(
                    p.pos.x + wind_vec.x * 0.025,
                    p.pos.y + wind_vec.y * 0.025,
                    p.pos.z - 0.1,
                );
                let half = cam_right * (0.1 * t);
                let v1 = base + half;
                let v2 = base - half;
                self.scratch_rain.push(Vertex3D::from_f32_color(
                    [v0.x, v0.y, v0.z],
                    [0.0, 0.0, 1.0],
                    rain_color,
                    [0.5, 0.0],
                    [0.0, 0.0],
                ));
                self.scratch_rain.push(Vertex3D::from_f32_color(
                    [v1.x, v1.y, v1.z],
                    [0.0, 0.0, 1.0],
                    rain_color,
                    [1.0, 1.0],
                    [0.0, 0.0],
                ));
                self.scratch_rain.push(Vertex3D::from_f32_color(
                    [v2.x, v2.y, v2.z],
                    [0.0, 0.0, 1.0],
                    rain_color,
                    [0.0, 1.0],
                    [0.0, 0.0],
                ));
            }
        }

        // 5b. Retail 4th precipitation pool: stationary fading ground snow (`DropEmitterSnow`).
        let ground_snow_off = -right_xy * (0.5 * Self::GROUND_SNOW_SIZE);
        for g in &self.ground_snow {
            let d = (g.pos - cam_pos).dot(cam_fwd);
            if d <= 0.5 {
                continue;
            }
            let alpha = (g.phase * Self::GROUND_SNOW_ALPHA_SCALE).clamp(0.0, 1.0);
            let col = [snow_gv, snow_gv, snow_gv, alpha];
            let v0 = Vec3::new(g.pos.x, g.pos.y, g.pos.z + Self::GROUND_SNOW_SIZE);
            let v1 = g.pos + ground_snow_off;
            let v2 = g.pos - ground_snow_off;
            self.scratch_snow.push(Vertex3D::from_f32_color(
                [v0.x, v0.y, v0.z],
                [0.0, 0.0, 1.0],
                col,
                [0.0, 0.0],
                [0.0, 0.0],
            ));
            self.scratch_snow.push(Vertex3D::from_f32_color(
                [v1.x, v1.y, v1.z],
                [0.0, 0.0, 1.0],
                col,
                [0.5, 1.0],
                [0.0, 0.0],
            ));
            self.scratch_snow.push(Vertex3D::from_f32_color(
                [v2.x, v2.y, v2.z],
                [0.0, 0.0, 1.0],
                col,
                [1.0, 0.0],
                [0.0, 0.0],
            ));
        }

        for s in &self.splashes {
            let d = (s.pos - cam_pos).dot(cam_fwd);
            if d <= 1.2 {
                continue;
            }
            // Exact retail `Sprites_Draw` (`effects.cpp:6392-6428`): 2-phase UV flip at 0.075 s.
            let k = s.size;
            let h = k * 0.5;
            let col = if s.is_water {
                water_drop_color
            } else {
                road_drop_color
            };
            let v0 = Vec3::new(s.pos.x, s.pos.y, s.pos.z + k);
            let v1 = s.pos + cam_right * h;
            let v2 = s.pos - cam_right * h;
            let top_uv = if s.age <= 0.075 {
                [1.0, 1.0]
            } else {
                [0.0, 0.0]
            };
            self.scratch_drops.push(Vertex3D::from_f32_color(
                [v0.x, v0.y, v0.z],
                [0.0, 0.0, 1.0],
                col,
                top_uv,
                [0.0, 0.0],
            ));
            self.scratch_drops.push(Vertex3D::from_f32_color(
                [v1.x, v1.y, v1.z],
                [0.0, 0.0, 1.0],
                col,
                [1.0, 0.0],
                [0.0, 0.0],
            ));
            self.scratch_drops.push(Vertex3D::from_f32_color(
                [v2.x, v2.y, v2.z],
                [0.0, 0.0, 1.0],
                col,
                [0.0, 1.0],
                [0.0, 0.0],
            ));
        }

        let root_view = PortalViewState::from_camera(ctx.camera);
        let dev_vp = root_view.to_device_viewport(&root_view, ctx.params.win_rect);
        let (view_4x4, _) = build_d3d_camera_matrices(
            &ctx.camera.view_mat,
            &ctx.camera.proj_mat,
            ctx.camera.near_z,
            None,
        );
        let pal = assets.palette_for_cluster(common_cluster);
        let fog_amb = compile_fog_ambient(&ctx.fog_scope, &pal);

        let mut total_tris = 0usize;
        let passes: [(&str, &[Vertex3D]); 3] = [
            ("rain", &self.scratch_rain),
            ("snow", &self.scratch_snow),
            ("drop", &self.scratch_drops),
        ];
        for (mat_name, verts) in passes {
            if verts.len() < 3 {
                continue;
            }
            let mut st = build_named_material_draw_state(
                engine,
                assets,
                graph,
                common_cluster,
                mat_name,
                false,
                [1.0, 1.0, 1.0, 1.0],
                CullMode::None,
                &dev_vp,
                view_4x4,
                &fog_amb,
                &[],
                &ctx.params,
                vfs,
            );
            // Retail `Sky_Construct` / `Effects_Construct`: ARGB4444 alpha-blended, no depth write.
            Self::configure_pass_draw_state(
                mat_name,
                &mut st,
                !ctx.params.fog_override_disabled && fog_amb.fog_enable,
            );
            engine.draw_3d(&st, verts, None)?;
            total_tris += verts.len() / 3;
        }
        Ok(total_tris)
    }

    pub(super) fn configure_pass_draw_state(
        mat_name: &str,
        st: &mut Draw3DState,
        fog_enable: bool,
    ) {
        st.alpha_blend_enable = true;
        st.src_blend = BlendFactor::SrcAlpha;
        st.dst_blend = BlendFactor::InvSrcAlpha;
        st.z_enable = true;
        st.z_write_enable = false;
        st.color_key_enable = false;
        st.fog_enable = fog_enable;
        // Falling snow emits vertex alpha 1.0 (matching retail `BlockSnow` texture-only alpha)
        // while ground snow fades via `phase * 191.25 / 255.0` (`BlockDropStreak` `MODULATE`).
        // Gate strictly on a valid stage-0 texture (`has_tex == 0` aliases `TEXTURE` to `DIFFUSE`
        // in `shaders.rs`, which would otherwise square vertex alpha).
        if mat_name == "snow" && st.stages[0].texture.is_valid() {
            st.stages[0].alpha_op = 4; // MODULATE
            st.stages[0].alpha_arg1 = 2; // TEXTURE
            st.stages[0].alpha_arg2 = 0; // DIFFUSE
        }
    }
}

// ============================================================================
// WindParticlesVisuals (`Weather_LampRain`, `Debris2` leaves, `Effect59e9a0` wind dust)
// ============================================================================

/// Live per-frame inputs driving [`WindParticlesVisuals`] (`Weather_LampRain` / `Fx_Burst` /
/// `Puff_CircleStep`, `src/truck/effects.cpp:9424-9509, 10455-10527`, `world_objects.cpp:343, 1270, 3812`).
#[derive(Debug, Clone, Copy)]
pub struct WindParticlesLiveInput {
    pub dt_secs: f32,
    /// Retail `WeatherObjLayout::lampLevel` (`0.0..=18.0`, gusts 3x every 3rd half-second).
    pub wind_y: f32,
    /// Retail `weather.wave_value(0.0)` (`>= 0.7` = rain/wet wind, `< 0.7` = dry wind).
    pub weather_wave: f32,
    /// True when the player is under a tunnel/roof (`clear_windscreen_rain`).
    pub under_roof: bool,
    /// Suppresses leaves in desert/Almazny (`aa`, `tr`), Alpine snow (`db`, `ac`), or snow altitude (`>= 470 m`).
    pub suppress_leaves: bool,
    /// True when graphics/detail settings allow ambient wind particles (`dtl > 20 && grf > 20`).
    pub enabled: bool,
    /// World-space anchor around the player vehicle.
    pub anchor_pos: Vec3,
    /// Player vehicle velocity (added to wind dust billows, matching `Fb_NewPuff`).
    pub player_vel: Vec3,
    /// Heading yaw (`rad`) orienting the ±60 deg forward spawn wedge.
    pub heading_yaw: f32,
    /// Daylight brightness scalar (`0.15..=1.0`, scales `DustColor` & leaf shading by `brightness * 0.75`).
    pub brightness: f32,
}

#[derive(Debug, Clone, Copy)]
struct WindLeafParticle {
    pos: Vec3,
    vel: Vec3,
    spawn_z: f32,
    size: f32,
    age: f32,
    ttl: f32,
    orbit_ang: f32,
    orbit_rate: f32,
    uv_ang: f32,
    uv_rate: f32,
    variant: u8,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct WindDustPuff {
    pos: Vec3,
    vel: Vec3,
    size: f32,
    age: f32,
    ttl: f32,
    orbit_ang: f32,
    orbit_rate: f32,
    pub(super) uv_ang: f32,
    pub(super) uv_rate: f32,
    tint_idx: u8,
}

const WIND_LEAF_MATERIALS: [&str; 4] = ["leave01", "leave02", "leave03", "leave04"];
/// Retail `DustColor` palette entries 252..254 (`world_objects.cpp:1621`).
const WIND_DUST_TINTS: [[f32; 3]; 3] = [
    [189.0 / 255.0, 164.0 / 255.0, 109.0 / 255.0],
    [179.0 / 255.0, 164.0 / 255.0, 134.0 / 255.0],
    [178.0 / 255.0, 152.0 / 255.0, 106.0 / 255.0],
];

/// Pure-Rust ambient wind-blown leaves (`leave01..04`) and dust/mist billows (`dust02`) renderer.
#[derive(Debug, Clone)]
pub struct WindParticlesVisuals {
    leaves: Vec<WindLeafParticle>,
    pub(super) puffs: Vec<WindDustPuff>,
    rng: DetRng,
    spawn_accum: f32,
    scratch_leaf_verts: [Vec<Vertex3D>; 4],
    scratch_puff_verts: Vec<Vertex3D>,
}

impl Default for WindParticlesVisuals {
    fn default() -> Self {
        Self {
            leaves: Vec::with_capacity(256),
            puffs: Vec::with_capacity(128),
            rng: DetRng::new(0x6C65_6166),
            spawn_accum: 0.0,
            scratch_leaf_verts: core::array::from_fn(|_| Vec::new()),
            scratch_puff_verts: Vec::new(),
        }
    }
}

impl WindParticlesVisuals {
    const MAX_LEAVES: usize = 256;
    const MAX_PUFFS: usize = 128;

    fn rand01(&mut self) -> f32 {
        (self.rng.next_i32() as f32) * (1.0 / 32768.0)
    }

    /// Clears all active leaves and wind dust puffs (used on return-to-menu / world reload).
    pub fn reset(&mut self) {
        self.leaves.clear();
        self.puffs.clear();
        self.spawn_accum = 0.0;
    }

    /// Returns `(active_leaves, active_puffs)` counts for diagnostics and unit tests.
    #[must_use]
    pub fn active_counts(&self) -> (usize, usize) {
        (self.leaves.len(), self.puffs.len())
    }

    /// Advances retail `Weather_LampRain` + `Puff_CircleStep` wind particle physics.
    pub fn step(&mut self, input: &WindParticlesLiveInput) {
        let dt = input.dt_secs.clamp(0.0, 0.1);
        if dt <= 0.0 {
            return;
        }

        // 1. Advance existing leaves (`Puff_CircleStep`, drag 3.0 m/s^2, helical flutter, floor clamp).
        let mut i = 0;
        while i < self.leaves.len() {
            let p = &mut self.leaves[i];
            p.age += dt;
            let spd = p.vel.length() as f32;
            let new_spd = spd - 3.0 * dt;
            if p.age >= p.ttl || new_spd <= 0.05 {
                self.leaves.swap_remove(i);
                continue;
            }
            let dir = p.vel * (1.0 / spd);
            p.vel = dir * new_spd;
            p.orbit_ang += p.orbit_rate * dt;
            p.uv_ang += p.uv_rate * dt;
            let z_axis = Vec3::new(0.0, 0.0, 1.0);
            let side_raw = z_axis.cross(p.vel);
            let side = if side_raw.length_sq() > 1e-5 {
                side_raw.normalized()
            } else {
                Vec3::new(1.0, 0.0, 0.0)
            };
            let swirl_r = new_spd * 0.025;
            let swirl =
                (side * p.orbit_ang.cos() + z_axis * p.orbit_ang.sin()) * (swirl_r * dt * 15.0);
            p.pos = p.pos + p.vel * dt + swirl;
            if p.pos.z < p.spawn_z + 0.25 {
                p.pos.z = p.spawn_z + 0.25;
            }
            i += 1;
        }

        // 2. Advance existing wind dust / wet mist billows (`Effect59e9a0` + `Puff_CircleStep`).
        let mut j = 0;
        while j < self.puffs.len() {
            let p = &mut self.puffs[j];
            p.age += dt;
            let spd = p.vel.length() as f32;
            let new_spd = (spd - 3.0 * dt).max(0.0);
            if p.age >= p.ttl || spd <= 0.05 {
                self.puffs.swap_remove(j);
                continue;
            }
            p.vel *= new_spd / spd;
            p.orbit_ang += p.orbit_rate * dt;
            p.uv_ang += p.uv_rate * dt;
            let z_axis = Vec3::new(0.0, 0.0, 1.0);
            let side_raw = z_axis.cross(p.vel);
            let side = if side_raw.length_sq() > 1e-5 {
                side_raw.normalized()
            } else {
                Vec3::new(1.0, 0.0, 0.0)
            };
            let swirl_r = new_spd * 0.025;
            p.pos = p.pos
                + p.vel * dt
                + (side * p.orbit_ang.cos() + z_axis * p.orbit_ang.sin()) * (swirl_r * dt * 8.0);
            j += 1;
        }

        if !input.enabled || input.under_roof {
            return;
        }

        // 3. Rate-limit spawning to ~30 Hz retail cadence (`Weather_LampRain`, `effects.cpp:9424-9509`).
        self.spawn_accum = (self.spawn_accum + dt).min(0.15);
        const SPAWN_STEP: f32 = 1.0 / 30.0;
        while self.spawn_accum >= SPAWN_STEP {
            self.spawn_accum -= SPAWN_STEP;
            let w = input.wind_y;
            let dry = input.weather_wave < 0.7;
            if dry && w > 5.0 {
                let r = ((w - 5.0) * (1.0 / 13.0)).clamp(0.0, 1.0);
                if self.rand01() > r * 0.5 {
                    let cnt = ((1.0 - 3.0) * r + 3.0).round().clamp(1.0, 3.0) as usize;
                    let base_sz = (0.25 - 0.20) * r + 0.20;
                    self.spawn_burst(input, 42.0, cnt, base_sz, true, 2.0 * std::f32::consts::TAU);
                }
            } else if !dry && w > 2.0 {
                let r = ((w - 2.0) * 0.5).clamp(0.0, 1.0);
                if self.rand01() > r * 0.5 {
                    let cnt = ((1.0 - 3.0) * r + 3.0).round().clamp(1.0, 3.0) as usize;
                    let base_sz = (0.15 - 0.075) * r + 0.075;
                    self.spawn_burst(input, 10.0, cnt, base_sz, false, std::f32::consts::TAU);
                }
            }
        }
    }

    fn spawn_burst(
        &mut self,
        input: &WindParticlesLiveInput,
        range: f32,
        count: usize,
        base_sz: f32,
        allow_leaves: bool,
        orbit_scale: f32,
    ) {
        // Sample spawn anchor uniformly inside retail's equilateral ±60 deg forward triangle
        // `(b, b + rot(-60)*fwd*range, b + rot(+60)*fwd*range)` (`effects.cpp:8385-8388`):
        // forward depth `range * cos(60 deg) = 0.5 * range`, half-width `range * sin(60 deg)`.
        let fwd = Vec3::new(-input.heading_yaw.sin(), input.heading_yaw.cos(), 0.0);
        let right = Vec3::new(fwd.y, -fwd.x, 0.0);
        let forward_d = range * 0.5;
        let half_w = range * 0.866_025_4;
        let u = self.rand01().sqrt();
        let v = self.rand01() * 2.0 - 1.0;
        let base_pos = input.anchor_pos
            + fwd * (u * forward_d)
            + right * (u * v * half_w)
            + Vec3::new(0.0, 0.0, 0.35);

        let wind_dir = Vec3::new(0.0, input.wind_y, 0.0);
        let lift_z = if allow_leaves { 0.25 } else { 0.10 };

        for _ in 0..count {
            let sz = base_sz * (0.9 + self.rand01() * 0.2);
            let jitter = Vec3::new(
                (self.rand01() - 0.5) * 2.0,
                (self.rand01() - 0.5) * 2.0,
                self.rand01() * 0.8,
            );
            let vel_mul = if allow_leaves {
                1.0 + self.rand01()
            } else {
                1.0 + 1.5 * self.rand01()
            };
            let spread = Vec3::new(
                (self.rand01() - 0.5) * 2.5,
                (self.rand01() - 0.5) * 2.5,
                lift_z + self.rand01() * 0.5,
            );
            let e_vel = wind_dir * vel_mul + spread;
            let orbit_rate = (self.rand01() - self.rand01()) * orbit_scale;

            if allow_leaves && !input.suppress_leaves && self.leaves.len() < Self::MAX_LEAVES {
                let spawn_p = base_pos + jitter;
                let variant = (self.rng.next_i32() as usize % WIND_LEAF_MATERIALS.len()) as u8;
                let uv_rate = (1.0 + self.rand01()) * std::f32::consts::PI;
                let uv_ang = self.rand01() * std::f32::consts::TAU;
                let orbit_ang = self.rand01() * std::f32::consts::TAU;
                self.leaves.push(WindLeafParticle {
                    pos: spawn_p,
                    vel: e_vel,
                    spawn_z: input.anchor_pos.z,
                    size: sz,
                    age: 0.0,
                    ttl: 4.0,
                    orbit_ang,
                    orbit_rate,
                    uv_ang,
                    uv_rate,
                    variant,
                });
            }

            // 25% chance (`rand01() > 0.75`) to emit a giant sweeping `dust02` haze billow (`Fb_NewPuff`).
            if self.rand01() > 0.75 && self.puffs.len() < Self::MAX_PUFFS {
                let tint_idx = (self.rng.next_i32() as usize % WIND_DUST_TINTS.len()) as u8;
                let orbit_ang = self.rand01() * std::f32::consts::TAU;
                let uv_ang = self.rand01() * std::f32::consts::TAU;
                let uv_rate = (self.rand01() - 0.5) * std::f32::consts::PI;
                self.puffs.push(WindDustPuff {
                    pos: base_pos + jitter,
                    vel: input.player_vel + e_vel,
                    size: sz * 75.0,
                    age: 0.0,
                    ttl: 4.0,
                    orbit_ang,
                    orbit_rate,
                    uv_ang,
                    uv_rate,
                    tint_idx,
                });
            }
        }
    }

    /// Steps wind particle physics and renders all active leaves & dust billows.
    #[allow(clippy::too_many_arguments)]
    pub fn step_and_render(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        common_cluster: ClusterId,
        ctx: &WorldEmitterCamera<'_>,
        input: &WindParticlesLiveInput,
        vfs: Option<&dyn Vfs>,
    ) -> Result<usize, RenderError> {
        self.step(input);
        self.render_only(
            engine,
            assets,
            graph,
            common_cluster,
            ctx,
            input.brightness,
            vfs,
        )
    }

    /// Renders active wind leaves (`leave01..04`) and dust billows (`dust02`) without advancing
    /// physics (used for rear/side mirror reflections).
    #[allow(clippy::too_many_arguments)]
    pub fn render_only(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        common_cluster: ClusterId,
        ctx: &WorldEmitterCamera<'_>,
        brightness: f32,
        vfs: Option<&dyn Vfs>,
    ) -> Result<usize, RenderError> {
        if self.leaves.is_empty() && self.puffs.is_empty() {
            return Ok(0);
        }
        let inv_v = ctx.camera.view_mat.inverse();
        let cam_right = Vec3::new(inv_v.m[0], inv_v.m[1], inv_v.m[2]).normalized();
        let cam_up = Vec3::new(inv_v.m[6], inv_v.m[7], inv_v.m[8]).normalized();

        for bucket in &mut self.scratch_leaf_verts {
            bucket.clear();
        }
        self.scratch_puff_verts.clear();

        let shade = (brightness.clamp(0.15, 1.0) * 0.75).clamp(0.12, 0.85);

        // 1. Build 3D-rotated camera-facing leaf quads (`leave01..04`, retail `Worobj_59e8f0`:
        //    opaque `alpha = 1.0` tinted by `Fx_Scale75()`) with clamped `[0, 1]` UVs.
        for lf in &self.leaves {
            let quad = Self::build_leaf_quad(
                lf.pos,
                cam_right,
                cam_up,
                lf.size,
                lf.uv_ang,
                [shade, shade, shade, 1.0],
            );
            let b = &mut self.scratch_leaf_verts[(lf.variant as usize) % WIND_LEAF_MATERIALS.len()];
            b.extend_from_slice(&quad);
        }

        // 2. Build giant subtle `dust02` haze billows (`Effect_DrawTinted`: constant 14% alpha,
        //    `Puff_CircleStep` UV rotation).
        for pf in &self.puffs {
            let tint = WIND_DUST_TINTS[(pf.tint_idx as usize) % WIND_DUST_TINTS.len()];
            let col = [tint[0] * shade, tint[1] * shade, tint[2] * shade, 0.14];
            let quad = Self::build_leaf_quad(pf.pos, cam_right, cam_up, pf.size, pf.uv_ang, col);
            self.scratch_puff_verts.extend_from_slice(&quad);
        }

        let root_view = PortalViewState::from_camera(ctx.camera);
        let dev_vp = root_view.to_device_viewport(&root_view, ctx.params.win_rect);
        let (view_4x4, _) = build_d3d_camera_matrices(
            &ctx.camera.view_mat,
            &ctx.camera.proj_mat,
            ctx.camera.near_z,
            None,
        );
        let pal = assets.palette_for_cluster(common_cluster);
        let fog_amb = compile_fog_ambient(&ctx.fog_scope, &pal);

        let mut total_tris = 0usize;
        for (idx, mat_name) in WIND_LEAF_MATERIALS.iter().enumerate() {
            let verts = &self.scratch_leaf_verts[idx];
            if verts.len() < 3 {
                continue;
            }
            let mut st = build_named_material_draw_state(
                engine,
                assets,
                graph,
                common_cluster,
                mat_name,
                false,
                [1.0, 1.0, 1.0, 1.0],
                CullMode::None,
                &dev_vp,
                view_4x4,
                &fog_amb,
                &[],
                &ctx.params,
                vfs,
            );
            st.stages[0].address_u = TexAddress::Clamp;
            st.stages[0].address_v = TexAddress::Clamp;
            st.alpha_blend_enable = true;
            st.src_blend = BlendFactor::SrcAlpha;
            st.dst_blend = BlendFactor::InvSrcAlpha;
            st.z_enable = true;
            st.z_write_enable = false;
            st.fog_enable = !ctx.params.fog_override_disabled && fog_amb.fog_enable;
            engine.draw_3d(&st, verts, None)?;
            total_tris += verts.len() / 3;
        }
        if self.scratch_puff_verts.len() >= 3 {
            let mut st = build_named_material_draw_state(
                engine,
                assets,
                graph,
                common_cluster,
                "dust02",
                false,
                [1.0, 1.0, 1.0, 1.0],
                CullMode::None,
                &dev_vp,
                view_4x4,
                &fog_amb,
                &[],
                &ctx.params,
                vfs,
            );
            st.stages[0].address_u = TexAddress::Clamp;
            st.stages[0].address_v = TexAddress::Clamp;
            st.alpha_blend_enable = true;
            st.src_blend = BlendFactor::SrcAlpha;
            st.dst_blend = BlendFactor::InvSrcAlpha;
            st.z_enable = true;
            st.z_write_enable = false;
            st.fog_enable = !ctx.params.fog_override_disabled && fog_amb.fog_enable;
            engine.draw_3d(&st, &self.scratch_puff_verts, None)?;
            total_tris += self.scratch_puff_verts.len() / 3;
        }
        Ok(total_tris)
    }

    /// Builds a 2-triangle billboard quad rotated in 3D around the camera view axis with fixed
    /// `[0.0, 1.0]` UVs so spinning `leave01..04` sprites never sample outside `[0, 1]`.
    pub(super) fn build_leaf_quad(
        pos: Vec3,
        cam_right: Vec3,
        cam_up: Vec3,
        size: f32,
        angle: f32,
        col: [f32; 4],
    ) -> [Vertex3D; 6] {
        let half = size * 0.5;
        let (s, c) = angle.sin_cos();
        let rx = (cam_right * c + cam_up * s) * half;
        let ry = (cam_up * c - cam_right * s) * half;
        let c0 = pos - rx - ry;
        let c1 = pos + rx - ry;
        let c2 = pos + rx + ry;
        let c3 = pos - rx + ry;
        let mk = |p: Vec3, uv: [f32; 2]| {
            Vertex3D::from_f32_color([p.x, p.y, p.z], [0.0, 0.0, 1.0], col, uv, uv)
        };
        [
            mk(c0, [0.0, 1.0]),
            mk(c1, [1.0, 1.0]),
            mk(c2, [1.0, 0.0]),
            mk(c0, [0.0, 1.0]),
            mk(c2, [1.0, 0.0]),
            mk(c3, [0.0, 0.0]),
        ]
    }
}
