use crate::engine::RenderEngine;
use crate::formats_upload::SceneAssetBank;
use crate::pixels::unpack_d3d_argb;
use crate::scene_submit::mat3x4_to_col_major_4x4;
use crate::types::{CullMode, GpuVertex, PrimitiveType, RenderError};
use openkor_marine::config::MarineStartupDefaults;
use openkor_marine::motion::{
    MotionResponseState, WaveGridMotionInit, create_motion_response, step_motion_frame,
    update_motion_response,
};
use openkor_marine::particles::{
    MarineParticle, MarineQuadVertex, emit_particle_quad_geometry, start_particle, update_particle,
};
use openkor_marine::refinement::{MarineGridCoords, RippleParams, ripple_height};
use openkor_marine::trig::{MarineTrigTable, OwnedMarineTrigTable};
use openkor_marine::vertices::{FoamParticleHost, WaveGridParams, update_vertex};
use openkor_math::{Mat3x4, Vec3};
use openkor_scene::{
    BoundingSphere, ClusterId, PortalViewState, SceneGraph, build_d3d_camera_matrices,
    compile_fog_ambient,
};
use openkor_vfs::Vfs;

use super::{DetRng, WorldEmitterCamera, build_named_material_draw_state, rank_lights_for_sphere};

/// Retail coastal sea world bounds (`MarineTask_Construct_Impl`, `marine_core.cpp:1148-1188`).
pub const SEA_MIN_X: f32 = -2650.0;
pub const SEA_MAX_X: f32 = 1850.0;
pub const SEA_MIN_Y: f32 = 2500.0;
pub const SEA_MAX_Y: f32 = 4500.0;
pub const SEA_BASE_Z: f32 = 0.0;
const SEA_PARTICLE_CAP: usize = 50;
const SEA_PARTICLE_VERTS: u32 = 120;
const SEA_PARTICLE_LIFETIME_MS: u32 = 8000;

// ============================================================================
// MarineRenderer
// ============================================================================

/// Pure-Rust animated sea wave & foam particle renderer (`openkor-marine`).
pub struct MarineRenderer {
    trig: OwnedMarineTrigTable,
    motion_state: MotionResponseState,
    motion_init: WaveGridMotionInit,
    foam_enabled: bool,
    particles: Vec<MarineParticle>,
    quad_verts: Vec<MarineQuadVertex>,
    rng: DetRng,
    pub(super) scratch_verts: Vec<GpuVertex>,
    pub(super) scratch_indices: Vec<u32>,
    scratch_foam: Vec<GpuVertex>,
}

/// Retail `MarineGrid_Outside` (`openkor-marine/src/refinement.rs:21-22`):
/// SW land cutout (`x <= -1700 && y <= 3750`) covering Bukhta's underground left-turn tunnel
/// (`room_bd02`, `Z = -3 m`) and the Klyuchi coastal approach (`room_ba10`/`room_af_002`).
pub const SEA_EXCLUDE_MAX_X: f32 = -1700.0_f32;
pub const SEA_EXCLUDE_MAX_Y: f32 = 3750.0_f32;

impl Default for MarineRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl MarineRenderer {
    #[must_use]
    pub fn new() -> Self {
        let trig = OwnedMarineTrigTable::build_default();
        let defaults = MarineStartupDefaults::retail();
        let trig_view = MarineTrigTable {
            sine_lookup: &trig.sine_lookup,
            cosine_lookup: &trig.cosine_lookup,
            rad_to_deg: trig.rad_to_deg,
        };
        let (mut motion_state, mut motion_init) = create_motion_response(
            defaults.motion_offset,
            defaults.motion_offset,
            defaults.two_pi,
            &trig_view,
        );
        // Start calm (`0.30 m` clear-weather amplitude) until `step_weather` feeds live storm wind.
        let (_, foam_enabled) =
            update_motion_response(&mut motion_state, Vec3::ZERO, defaults.two_pi);
        motion_state.amplitude = motion_state.target_amplitude;
        motion_init.amplitude = motion_state.amplitude;
        let mut rng = DetRng::new(0x005E_A001);
        let mut quad_verts = Vec::with_capacity(SEA_PARTICLE_VERTS as usize);
        emit_particle_quad_geometry(SEA_PARTICLE_VERTS, 0x00FF_FFFF, &mut rng, |_, v| {
            quad_verts.push(v);
        });
        Self {
            trig,
            motion_state,
            motion_init,
            foam_enabled,
            particles: Vec::with_capacity(SEA_PARTICLE_CAP),
            quad_verts,
            rng,
            scratch_verts: Vec::new(),
            scratch_indices: Vec::new(),
            scratch_foam: Vec::new(),
        }
    }

    /// Updates smoothed sea wave amplitude and foam gating from retail `Weather_GetWorldLampLevel()`
    /// (`MarineTask_DispatchUpdate_Impl`, `marine_core.cpp:1132-1137`): `0.0` clear -> `0.30 m`,
    /// storm (`>= 7.2`) -> `1.50 m`.
    pub fn step_weather(&mut self, world_lamp_level: f32) {
        let level = if world_lamp_level.is_finite() {
            world_lamp_level.max(0.0)
        } else {
            0.0
        };
        let defaults = MarineStartupDefaults::retail();
        let _ = update_motion_response(
            &mut self.motion_state,
            Vec3::new(0.0, level, 0.0),
            defaults.two_pi,
        );
        let (amp, foam) = step_motion_frame(&mut self.motion_state);
        self.motion_init.amplitude = amp;
        self.foam_enabled = foam;
    }

    /// Returns the current weather-smoothed wave amplitude (`0.30..=1.50 m`).
    #[inline]
    #[must_use]
    pub fn current_amplitude(&self) -> f32 {
        self.motion_init.amplitude
    }

    /// Clears active foam particles, resets smoothed wave amplitude back to calm clear weather,
    /// and resets deterministic PRNG state (e.g. on world reload or return to main menu).
    pub fn reset(&mut self) {
        let defaults = MarineStartupDefaults::retail();
        let (_, foam_enabled) =
            update_motion_response(&mut self.motion_state, Vec3::ZERO, defaults.two_pi);
        self.motion_state.amplitude = self.motion_state.target_amplitude;
        self.motion_init.amplitude = self.motion_state.amplitude;
        self.foam_enabled = foam_enabled;
        self.particles.clear();
        self.rng = DetRng::new(0x005E_A001);
        self.quad_verts.clear();
        emit_particle_quad_geometry(SEA_PARTICLE_VERTS, 0x00FF_FFFF, &mut self.rng, |_, v| {
            self.quad_verts.push(v);
        });
    }

    /// Returns `true` when `(x, y)` lies inside the retail `MarineGrid_Outside` SW land cutout
    /// (`x <= -1700 && y <= 3750`), where no sea surface or horizon skirt may exist.
    #[inline]
    #[must_use]
    pub fn is_excluded_land(x: f32, y: f32) -> bool {
        x <= SEA_EXCLUDE_MAX_X && y <= SEA_EXCLUDE_MAX_Y
    }

    /// Returns `true` when `(x, y)` lies near or inside the retail sea basin (`bd`/`be`/`bf`/`bg`).
    #[inline]
    #[must_use]
    pub fn is_camera_in_sea_zone(pos: Vec3) -> bool {
        pos.x >= SEA_MIN_X - 800.0
            && pos.x <= SEA_MAX_X + 800.0
            && pos.y >= SEA_MIN_Y - 800.0
            && pos.y <= SEA_MAX_Y + 800.0
            && !Self::is_excluded_land(pos.x, pos.y)
    }

    /// Samples animated sea-surface height when `(x, y)` lies inside the coastal sea bounds
    /// outside the retail SW land cutout (`SplashSpot_Pick`, `effects.cpp:6551-6585`).
    #[must_use]
    pub fn sample_sea_height(&self, x: f32, y: f32, frame_time_secs: f64) -> Option<f32> {
        if !(SEA_MIN_X..=SEA_MAX_X).contains(&x)
            || !(SEA_MIN_Y..=SEA_MAX_Y).contains(&y)
            || Self::is_excluded_land(x, y)
        {
            return None;
        }
        let ticks = ((frame_time_secs.max(0.0) * 1000.0) as u64 & 0xFFFF_FFFF) as u32;
        let m = self.motion_init;
        let ripple = RippleParams {
            ticks,
            wave_len_x: m.wave_len_x,
            wave_len_y: m.wave_len_y,
            period_x: m.period_x,
            period_y: m.period_y,
            amplitude: m.amplitude,
            sin_angle: m.sin_angle,
            cos_angle: m.cos_angle,
        };
        let trig_view = MarineTrigTable {
            sine_lookup: &self.trig.sine_lookup,
            cosine_lookup: &self.trig.cosine_lookup,
            rad_to_deg: self.trig.rad_to_deg,
        };
        Some(SEA_BASE_Z + ripple_height(&ripple, &trig_view, [x, y]) as f32 + 0.04)
    }

    /// Renders animated waves (`mat_sea0` + Stage-1 `mat_refl_water`), `mat_horizon` skirt,
    /// and opaque `"zero"` foam `PointList` bursts.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        sea_cluster: ClusterId,
        common_cluster: Option<ClusterId>,
        ctx: &WorldEmitterCamera<'_>,
        vfs: Option<&dyn Vfs>,
    ) -> Result<(usize, usize), RenderError> {
        let root_view = PortalViewState::from_camera(ctx.camera);
        let dev_vp = root_view.to_device_viewport(&root_view, ctx.params.win_rect);
        let (view_4x4, _) = build_d3d_camera_matrices(
            &ctx.camera.view_mat,
            &ctx.camera.proj_mat,
            ctx.camera.near_z,
            None,
        );
        let pal = assets.palette_for_cluster(sea_cluster);
        let fog_amb = compile_fog_ambient(&ctx.fog_scope, &pal);
        let cull = if root_view.mirror_parity {
            CullMode::Ccw
        } else {
            CullMode::Cw
        };

        let ticks = ((ctx.frame_time_secs.max(0.0) * 1000.0) as u64 & 0xFFFF_FFFF) as u32;
        // 25 m world-aligned grid: `SEA_MIN_X (-2650)`, `SEA_EXCLUDE_MAX_X (-1700)`, `SEA_MAX_X (1850)`,
        // `SEA_MIN_Y (2500)`, `SEA_EXCLUDE_MAX_Y (3750)`, and `SEA_MAX_Y (4500)` are all exact
        // multiples of 25 m, so grid lines land on the exact retail `MarineGrid_Outside` cutout
        // with zero straddling triangles, zero shoreline gaps, and zero camera-slide shimmer.
        let step_x = 25.0_f32;
        let step_y = 25.0_f32;
        let grid_nx = 64u32; // 1600 m
        let grid_ny = 56u32; // 1400 m
        let span_x = grid_nx as f32 * step_x;
        let span_y = grid_ny as f32 * step_y;
        let raw_min_x =
            (ctx.camera_world_pos.x - span_x * 0.5).clamp(SEA_MIN_X, SEA_MAX_X - span_x);
        let raw_min_y =
            (ctx.camera_world_pos.y - span_y * 0.5).clamp(SEA_MIN_Y, SEA_MAX_Y - span_y);
        let min_x = SEA_MIN_X + ((raw_min_x - SEA_MIN_X) / step_x).round() * step_x;
        let min_y = SEA_MIN_Y + ((raw_min_y - SEA_MIN_Y) / step_y).round() * step_y;
        let coords = MarineGridCoords {
            min_x,
            min_y,
            step_x,
            step_y,
            origin_u: -(min_x - SEA_MIN_X) / step_x,
            origin_v: -(min_y - SEA_MIN_Y) / step_y,
            uv_scale_x: 3.0,
            uv_scale_y: 3.0,
        };
        let m = self.motion_init;
        let params = WaveGridParams {
            camera: ctx.camera_world_pos,
            coords,
            flat_normal: Vec3::AXIS_Z,
            ticks,
            wave_len_x: m.wave_len_x,
            wave_len_y: m.wave_len_y,
            period_x: m.period_x,
            period_y: m.period_y,
            amplitude: m.amplitude,
            sin_angle: m.sin_angle,
            cos_angle: m.cos_angle,
            normal_z: 1.0,
            vel_x: m.vel_x,
            vel_y: m.vel_y,
        };
        let ripple = RippleParams {
            ticks,
            wave_len_x: m.wave_len_x,
            wave_len_y: m.wave_len_y,
            period_x: m.period_x,
            period_y: m.period_y,
            amplitude: m.amplitude,
            sin_angle: m.sin_angle,
            cos_angle: m.cos_angle,
        };

        struct FoamCollector<'a> {
            particles: &'a mut Vec<MarineParticle>,
            rng: &'a mut DetRng,
            now: u32,
            enabled: bool,
        }
        impl FoamParticleHost for FoamCollector<'_> {
            fn can_add_particles(&self) -> bool {
                self.enabled && self.particles.len() < SEA_PARTICLE_CAP
            }
            fn add_particle(&mut self, position: Vec3, velocity: Vec3) {
                if !self.enabled
                    || self.particles.len() >= SEA_PARTICLE_CAP
                    || MarineRenderer::is_excluded_land(position.x, position.y)
                {
                    return;
                }
                let mut p = MarineParticle {
                    lifetime: SEA_PARTICLE_LIFETIME_MS,
                    ..MarineParticle::default()
                };
                start_particle(
                    &mut p,
                    [
                        position.x.to_bits(),
                        position.y.to_bits(),
                        (-0.5f32).to_bits(),
                    ],
                    [velocity.x.to_bits(), velocity.y.to_bits(), 0.0f32.to_bits()],
                    self.now,
                    core::f32::consts::TAU,
                    self.rng,
                );
                self.particles.push(p);
            }
        }

        // Expire old foam particles before generating new crests.
        self.particles
            .retain(|p| ticks.wrapping_sub(p.start_tick) < p.lifetime);

        self.scratch_verts.clear();
        self.scratch_indices.clear();
        let stride = (grid_nx + 1) as usize;
        self.scratch_verts.reserve(stride * (grid_ny as usize + 1));

        let trig_view = MarineTrigTable {
            sine_lookup: &self.trig.sine_lookup,
            cosine_lookup: &self.trig.cosine_lookup,
            rad_to_deg: self.trig.rad_to_deg,
        };
        let mut foam = FoamCollector {
            particles: &mut self.particles,
            rng: &mut self.rng,
            now: ticks,
            enabled: self.foam_enabled,
        };
        for iy in 0..=grid_ny {
            for ix in 0..=grid_nx {
                let (mv, _) = update_vertex(&params, &trig_view, [ix, iy], &mut foam);
                self.scratch_verts.push(GpuVertex {
                    pos: [
                        mv.position.x,
                        mv.position.y,
                        mv.position.z + SEA_BASE_Z,
                        1.0,
                    ],
                    normal: [mv.normal.x, mv.normal.y, mv.normal.z],
                    color: [1.0, 1.0, 1.0, 1.0],
                    // Stage 0 = `mat_sea0` (`grid_u/v`), Stage 1 = `mat_refl_water` (`reflection_u/v`).
                    uv0: [mv.grid_u, mv.grid_v],
                    uv1: [mv.reflection_u, mv.reflection_v],
                    ..GpuVertex::default()
                });
            }
        }

        for iy in 0..grid_ny as usize {
            let cy = min_y + (iy as f32 + 0.5) * step_y;
            for ix in 0..grid_nx as usize {
                let cx = min_x + (ix as f32 + 0.5) * step_x;
                if Self::is_excluded_land(cx, cy) {
                    continue;
                }
                let v00 = (iy * stride + ix) as u32;
                let v10 = (iy * stride + ix + 1) as u32;
                let v01 = ((iy + 1) * stride + ix) as u32;
                let v11 = ((iy + 1) * stride + ix + 1) as u32;
                self.scratch_indices
                    .extend_from_slice(&[v00, v10, v11, v00, v11, v01]);
            }
        }

        let sphere = BoundingSphere::new(Vec3::new(-200.0, 3500.0, 0.0), 3605.55);
        let lights = rank_lights_for_sphere(
            ctx.global_lights,
            sphere,
            ctx.camera_world_pos,
            ctx.camera.far_z,
        );

        // 1. Far horizon skirt (`mat_horizon`, placed below max wave trough `-amplitude` so
        //    wave troughs never fail Z-test), split into 2 rectangles that strictly exclude
        //    the SW land cutout `x <= -1700 && y <= 3750` (never intruding into Bukhta's tunnel).
        let hor_z = SEA_BASE_Z - 2.5;
        let mk_hor = |x: f32, y: f32, u: f32, v: f32| GpuVertex {
            pos: [x, y, hor_z, 1.0],
            normal: [0.0, 0.0, 1.0],
            uv0: [u, v],
            ..GpuVertex::default()
        };
        let u_split = (SEA_EXCLUDE_MAX_X - SEA_MIN_X) / (SEA_MAX_X - SEA_MIN_X);
        let v_split = (SEA_EXCLUDE_MAX_Y - SEA_MIN_Y) / (SEA_MAX_Y - SEA_MIN_Y);
        let horizon_quads = [
            // East strip: `[SEA_EXCLUDE_MAX_X..SEA_MAX_X] × [SEA_MIN_Y..SEA_MAX_Y]`
            mk_hor(SEA_EXCLUDE_MAX_X, SEA_MIN_Y, u_split, 0.0),
            mk_hor(SEA_MAX_X, SEA_MIN_Y, 1.0, 0.0),
            mk_hor(SEA_MAX_X, SEA_MAX_Y, 1.0, 1.0),
            mk_hor(SEA_EXCLUDE_MAX_X, SEA_MAX_Y, u_split, 1.0),
            // North-West strip: `[SEA_MIN_X..SEA_EXCLUDE_MAX_X] × [SEA_EXCLUDE_MAX_Y..SEA_MAX_Y]`
            mk_hor(SEA_MIN_X, SEA_EXCLUDE_MAX_Y, 0.0, v_split),
            mk_hor(SEA_EXCLUDE_MAX_X, SEA_EXCLUDE_MAX_Y, u_split, v_split),
            mk_hor(SEA_EXCLUDE_MAX_X, SEA_MAX_Y, u_split, 1.0),
            mk_hor(SEA_MIN_X, SEA_MAX_Y, 0.0, 1.0),
        ];
        let st_hor = build_named_material_draw_state(
            engine,
            assets,
            graph,
            sea_cluster,
            "mat_horizon",
            true,
            [0.12, 0.26, 0.44, 1.0],
            cull,
            &dev_vp,
            view_4x4,
            &fog_amb,
            &lights,
            &ctx.params,
            vfs,
        );
        engine.draw_3d(
            &st_hor,
            &horizon_quads,
            Some(&[0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7]),
        )?;

        // 2. Animated 2-stage sea surface (`mat_sea0` -> skips V8U8 -> `mat_refl_water`).
        let mut tris = 4usize;
        if !self.scratch_indices.is_empty() {
            let st_sea = build_named_material_draw_state(
                engine,
                assets,
                graph,
                sea_cluster,
                "mat_sea0",
                true,
                [0.14, 0.34, 0.56, 1.0],
                cull,
                &dev_vp,
                view_4x4,
                &fog_amb,
                &lights,
                &ctx.params,
                vfs,
            );
            engine.draw_3d(&st_sea, &self.scratch_verts, Some(&self.scratch_indices))?;
            tris += self.scratch_indices.len() / 3;
        }

        // 3. Foam particle `PointList` bursts (`"zero"` material, `alpha_blend_enable = false`
        //    because retail `0x00FF_FFFF` carries zero alpha).
        let mut points = 0usize;
        if !self.particles.is_empty() && !self.quad_verts.is_empty() {
            let zero_cluster = common_cluster.unwrap_or(sea_cluster);
            let mut st_foam = build_named_material_draw_state(
                engine,
                assets,
                graph,
                zero_cluster,
                "zero",
                false,
                [0.85, 0.90, 0.96, 1.0],
                CullMode::None,
                &dev_vp,
                view_4x4,
                &fog_amb,
                &[],
                &ctx.params,
                vfs,
            );
            st_foam.primitive = PrimitiveType::PointList;
            st_foam.alpha_blend_enable = false;
            st_foam.stages[0].color_op = 2; // SELECTARG1 DIFFUSE
            st_foam.stages[0].color_arg1 = 0;
            st_foam.stages[1].color_op = 1; // DISABLE

            self.scratch_foam.clear();
            self.scratch_foam.reserve(self.quad_verts.len());
            for qv in &self.quad_verts {
                let mut col = unpack_d3d_argb(qv.color);
                col[3] = 1.0;
                self.scratch_foam.push(GpuVertex {
                    pos: [qv.x, qv.y, qv.z, 1.0],
                    color: col,
                    ..GpuVertex::default()
                });
            }

            for p in &mut self.particles {
                update_particle(p, ticks);
                let x = f32::from_bits(p.x_bits);
                let y = f32::from_bits(p.y_bits);
                let surface_z = ripple_height(&ripple, &trig_view, [x, y]) as f32;
                let z = surface_z + SEA_BASE_Z + 0.12;
                let world =
                    Mat3x4::rotation_z(p.angle).mul_mat(&Mat3x4::translation(Vec3::new(x, y, z)));
                st_foam.world_matrix = mat3x4_to_col_major_4x4(&world);
                engine.draw_3d(&st_foam, &self.scratch_foam, None)?;
                points += self.scratch_foam.len();
            }
        }

        Ok((tris, points))
    }
}
