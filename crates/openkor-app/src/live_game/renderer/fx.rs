use openkor_math::{Mat3x4, Vec3};
use openkor_render::world_emitters::build_named_material_draw_state;
use openkor_render::{
    BlendFactor, CullMode, EffectsQualityTable, PrimitiveType, RenderEngine, RenderError,
    TexAddress, Vertex3D, WorldEmitterCamera, rgb_to_hsl_mod,
};
use openkor_scene::{ClusterId, PortalViewState, build_d3d_camera_matrices, compile_fog_ambient};
use openkor_vfs::Vfs;
use openkor_world::ids::TruckCarId;
use openkor_world::native_host::{
    BulletVisualEvent, CrashBurstVisualEvent, DebrisBurstVisualEvent, NativeWorldHost,
    SkidFxVisualEvent, TrailFollowVisualEvent, TreeSwingVisualEvent, WheelSprayVisualEvent,
};
use openkor_world::sparks::{SparkLineSegment, SparksPool};
use std::collections::VecDeque;

use super::{LiveWorldRenderer, TreeSpringState};

/// Transient presentation-only ground bullet dust bowl (`COMMON.RES` `"bulletDust"`, 3×3 sheet).
#[derive(Debug, Clone, Copy)]
pub(in crate::live_game) struct BulletDustFx {
    pub(in crate::live_game) pos: Vec3,
    pub(in crate::live_game) age: f32,
    pub(in crate::live_game) ttl: f32,
    pub(in crate::live_game) size: f32,
}

/// Retail `Sky_DrawTinted` / `Effect_DrawTinted251` (`world_objects.cpp:2175-2210, 2589-2613`):
/// converts `pal->rgb[8]` (`sky_fog_palette_rgb`) to HSL (`Color_ToHsl`), halves saturation
/// (`s *= 0.5`), raises lightness (`l = clamp(l + 0.375, 0..1)`), and converts back to RGB so
/// wet-road spray renders as bright pale-gray mist even in dark storms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(in crate::live_game) enum VehicleParticleKind {
    ExhaustSmoke,
    RainSpray,
    BrakeSmoke,
    WheelDust,
    VehicleFireSmoke,
    VehicleFlame,
}

#[derive(Debug, Clone, Copy)]
pub(in crate::live_game) struct MineExplosionFx {
    pub(in crate::live_game) pos: Vec3,
    pub(in crate::live_game) age: f32,
    pub(in crate::live_game) ttl: f32,
}

#[derive(Debug, Clone, Copy)]
pub(in crate::live_game) struct FireFlashLightFx {
    pub(in crate::live_game) pos: Vec3,
    pub(in crate::live_game) diffuse: [f32; 3],
    pub(in crate::live_game) range: f32,
    pub(in crate::live_game) age: f32,
    pub(in crate::live_game) ttl: f32,
}

/// Retail gas-station pump detonation plume (`mnBlow3`, `2.0 s` rising fireball/smoke burst).
#[derive(Debug, Clone, Copy)]
pub(in crate::live_game) struct GasPumpBurstFx {
    pub(in crate::live_game) pos: Vec3,
    pub(in crate::live_game) up: Vec3,
    pub(in crate::live_game) age: f32,
    pub(in crate::live_game) ttl: f32,
    pub(in crate::live_game) emit_accum: f32,
}

/// Retail lingering gas-station or tanker-wreck flame column (`mnFire`, `30..90 s` flames, smoke, sparks, light).
#[derive(Debug, Clone, Copy)]
pub(in crate::live_game) struct GasPumpFireColumnFx {
    pub(in crate::live_game) pos: Vec3,
    pub(in crate::live_game) up: Vec3,
    pub(in crate::live_game) age: f32,
    pub(in crate::live_game) ttl: f32,
    pub(in crate::live_game) with_sparks: bool,
    pub(in crate::live_game) is_tanker_wreck: bool,
    pub(in crate::live_game) emit_accum: f32,
}

/// Retail ballistic burning debris ember leaving smoke trail puffs every `0.1 m`
/// (`Effect59f070` + `Effect59bb90`, `src/truck/effects.cpp:2562-2580`, `world_objects.cpp:568`).
#[derive(Debug, Clone, Copy)]
pub(in crate::live_game) struct BurningDebrisFx {
    pub(in crate::live_game) pos: Vec3,
    pub(in crate::live_game) vel: Vec3,
    pub(in crate::live_game) age: f32,
    pub(in crate::live_game) ttl: f32,
    pub(in crate::live_game) trail_accum: f32,
}

/// Retail `0.3 s` hood ignition fire fountain (`Blow_Construct` / `EffFireTask`,
/// `src/truck/effects.cpp:8683-8742`) anchored to a burning vehicle's engine bay.
#[derive(Debug, Clone, Copy)]
pub(in crate::live_game) struct HoodBlowFountainFx {
    pub(in crate::live_game) car_id: TruckCarId,
    pub(in crate::live_game) local_origin: Vec3,
    pub(in crate::live_game) age: f32,
    pub(in crate::live_game) ttl: f32,
    pub(in crate::live_game) emit_accum: f32,
}

/// Retail `DustColor` (`Worobj_59da00`, `world_objects.cpp:1309-1325`) daylight-scaled dust
/// palette entries (`252..=254`) used to tint dirt-road `WheelDust` puffs.
#[must_use]
pub(in crate::live_game) fn retail_dust_color_tint(
    daylight_bright: f32,
    variant: usize,
) -> [f32; 3] {
    const BASE: [[f32; 3]; 3] = [
        [189.0 / 255.0, 164.0 / 255.0, 109.0 / 255.0],
        [168.0 / 255.0, 164.0 / 255.0, 96.0 / 255.0],
        [145.0 / 255.0, 126.0 / 255.0, 86.0 / 255.0],
    ];
    let s = daylight_bright.clamp(0.15, 1.0) * 0.75;
    let c = BASE[variant % 3];
    [c[0] * s, c[1] * s, c[2] * s]
}

/// Retail `Fx_TruckStill()` (`effects.cpp:410-417`): dry dirt dust is suppressed while raining
/// (`wave > 0.7`) or while roads remain wet (`stillness > 0.001`).
#[must_use]
pub(in crate::live_game) fn wheel_dust_allowed(weather_wave: f32, stillness: f32) -> bool {
    (!weather_wave.is_finite() || weather_wave <= 0.7)
        && (!stillness.is_finite() || stillness <= 0.001)
}

/// Scales retail `Fx_WheelDust` 80% per-frame spawn chance (tuned for 20 FPS, `effects.cpp:2698`)
/// to any fixed simulation timestep so 60 Hz matches retail 20 FPS density without cap waves.
#[must_use]
pub(in crate::live_game) fn wheel_dust_spawn_prob(dt: f32) -> f32 {
    (0.80 * (dt.max(0.0) * 20.0)).clamp(0.0, 0.80)
}

/// Smooth spawn and near-camera alpha scale for `WheelDust` (`depth <= 1.0` matches retail
/// `Sprite_DrawStrip` near-clip; `0.15 s` fade-in + `1.0..3.0 m` depth ramp prevent front-wheel
/// clouds from popping in/out in front of the cab windshield or mirrors while keeping full trail
/// density behind the truck and in reverse).
#[must_use]
pub(in crate::live_game) fn wheel_dust_alpha_scale(age: f32, depth: f32) -> f32 {
    if !(depth > 1.0 && age >= 0.0) {
        return 0.0;
    }
    let age_fade = (age / 0.15).clamp(0.0, 1.0);
    let depth_fade = ((depth - 1.0) / 2.0).clamp(0.0, 1.0);
    age_fade * depth_fade
}

#[derive(Debug, Clone, Copy)]
pub(in crate::live_game) struct SkidmarkQuadFx {
    pub(in crate::live_game) kind: u8,
    pub(in crate::live_game) verts: [Vertex3D; 6],
}

#[derive(Debug, Clone, Copy)]
pub(in crate::live_game) struct DebrisChunkFx {
    pub(in crate::live_game) pos: Vec3,
    pub(in crate::live_game) prev_pos: Vec3,
    pub(in crate::live_game) vel: Vec3,
    pub(in crate::live_game) size: f32,
    pub(in crate::live_game) age: f32,
    pub(in crate::live_game) ttl: f32,
    pub(in crate::live_game) frame: u8,
    pub(in crate::live_game) spin_angle: f32,
    pub(in crate::live_game) prev_spin_angle: f32,
    pub(in crate::live_game) spin_speed: f32,
}

#[derive(Debug, Clone, Copy)]
pub(in crate::live_game) struct SprayDropFx {
    pub(in crate::live_game) pos: Vec3,
    pub(in crate::live_game) prev_pos: Vec3,
    pub(in crate::live_game) vel: Vec3,
    pub(in crate::live_game) age: f32,
    pub(in crate::live_game) ttl: f32,
    pub(in crate::live_game) color: [f32; 4],
}

#[derive(Debug, Clone, Copy)]
pub(in crate::live_game) struct LightningBoltFx {
    pub(in crate::live_game) pos: Vec3,
    pub(in crate::live_game) age: f32,
}

pub(in crate::live_game) const MAX_SKIDMARK_QUADS: usize = 4096;
const MAX_DEBRIS_CHUNKS: usize = 256;
const MAX_SPRAY_DROPS: usize = 2048;

/// Retail 3-state `Trail_Follow` (`effects.cpp:5969-6085`) per-wheel anchor state:
/// `state == 1`: anchored at `p0`, accumulating travel until `>= 0.2 m` without overwriting `p0`;
/// `state == 2`: streaming connected ribbon quads seamlessly using `dir0` (`prev_dir`).
#[derive(Debug, Clone, Copy)]
pub(in crate::live_game) struct TrailWheelState {
    pub(in crate::live_game) state: u8,
    pub(in crate::live_game) p0: Vec3,
    pub(in crate::live_game) n0: Vec3,
    pub(in crate::live_game) dir0: Vec3,
    pub(in crate::live_game) w0: f32,
    pub(in crate::live_game) last_seen_time: f64,
}

#[derive(Debug, Clone, Copy)]
pub(in crate::live_game) struct VehicleParticle {
    pub(in crate::live_game) kind: VehicleParticleKind,
    pub(in crate::live_game) pos: Vec3,
    pub(in crate::live_game) prev_pos: Vec3,
    pub(in crate::live_game) vel: Vec3,
    pub(in crate::live_game) age: f32,
    pub(in crate::live_game) prev_age: f32,
    pub(in crate::live_game) ttl: f32,
    pub(in crate::live_game) size0: f32,
    pub(in crate::live_game) size1: f32,
    pub(in crate::live_game) alpha0: f32,
    pub(in crate::live_game) alpha1: f32,
    pub(in crate::live_game) drag: f32,
    pub(in crate::live_game) swirl_rad: f32,
    pub(in crate::live_game) prev_swirl_rad: f32,
    pub(in crate::live_game) swirl_speed: f32,
    pub(in crate::live_game) tint: [f32; 3],
    pub(in crate::live_game) variant: u8,
}

pub(in crate::live_game) const MAX_VEHICLE_PARTICLES: usize = 1536;
pub(in crate::live_game) const MAX_ACTIVE_WHEEL_DUST: usize = 512;

const VEHICLE_PARTICLE_MATERIALS: [&str; 15] = [
    "msmoke00", "msmoke01", "msmoke02", "msmoke03", // 0..4: exhaust & fire dark smoke
    "mvapor00", "mvapor01", "mvapor02",
    "mvapor03", // 4..8: wet-road spray, brake & fire vapor
    "dust00", "dust01", "dust02", "dust03", // 8..12: off-road / gravel dust
    "burn01", "burn02", "burn03", // 12..15: vehicle fire flames (`Fx_SparksByStrength`)
];

impl LiveWorldRenderer {
    #[inline]
    fn next_fx_rng(state: &mut u32) -> i32 {
        *state = state.wrapping_mul(214_013).wrapping_add(2_531_011);
        ((*state >> 16) & 0x7FFF) as i32
    }

    /// Records a presentation-only bullet impact into retail sparks (`Fx_Skid1`) or 0.5 m
    /// 3×3 flared bowl ground dust (`bulletDust` ->).
    pub(in crate::live_game) fn push_bullet_event(
        &mut self,
        ev: BulletVisualEvent,
        game_time: f64,
    ) {
        if let Some(pt) = ev.hit_point {
            if ev.hit_car {
                self.push_skid_sparks(
                    SkidFxVisualEvent {
                        point: pt,
                        vel: ev.scrape_vel,
                    },
                    game_time,
                );
            } else {
                if self.bullet_dust.len() >= 48 {
                    self.bullet_dust.remove(0);
                }
                self.bullet_dust.push(BulletDustFx {
                    pos: pt,
                    age: 0.0,
                    ttl: 0.9,
                    size: 0.5,
                });
            }
        }
    }

    /// Spawns a retail 3x3 color-key road mine explosion (`mineExplose`, `0.9 s`) + brief flash light.
    pub(in crate::live_game) fn push_mine_explosion(&mut self, pos: Vec3) {
        if self.mine_explosions.len() >= 32 {
            self.mine_explosions.remove(0);
        }
        self.mine_explosions.push(MineExplosionFx {
            pos,
            age: 0.0,
            ttl: 0.9,
        });
        self.push_fx_flash_light(
            pos + Vec3::new(0.0, 0.0, 1.5),
            [1.0, 0.72, 0.24],
            70.0,
            0.45,
        );
    }

    fn push_fx_flash_light(&mut self, pos: Vec3, diffuse: [f32; 3], range: f32, ttl: f32) {
        if self.fx_flash_lights.len() >= 16 {
            self.fx_flash_lights.remove(0);
        }
        self.fx_flash_lights.push(FireFlashLightFx {
            pos,
            diffuse,
            range,
            age: 0.0,
            ttl,
        });
    }

    /// Spawns a retail `mnBlow3` gas-station fuel pump detonation burst (`2.0 s` rising fireball,
    /// smoke, and bright orange flash light — no non-retail `mineExplose` bowl or spark cone).
    pub(in crate::live_game) fn push_gas_pump_explosion(&mut self, pos: Vec3, up: Vec3) {
        let up_n = if up.length_sq() > 1e-4 {
            up.normalized()
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        self.push_fx_flash_light(pos + up_n * 2.0, [1.0, 0.65, 0.18], 95.0, 0.85);
        for i in 0..16u32 {
            let ang = (i as f32 / 16.0) * core::f32::consts::TAU;
            let rad_spd = 2.5 + Self::next_fx_unit(&mut self.bullet_fx_rng) * 4.5;
            let up_spd = 3.5 + Self::next_fx_unit(&mut self.bullet_fx_rng) * 4.5;
            let is_flame = i % 2 == 0;
            let swirl_rad = Self::next_fx_unit(&mut self.bullet_fx_rng) * core::f32::consts::TAU;
            let swirl_speed = (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * 3.0;
            let spawn_pos = pos + up_n * 0.5;
            self.push_vehicle_particle(VehicleParticle {
                kind: if is_flame {
                    VehicleParticleKind::VehicleFlame
                } else {
                    VehicleParticleKind::VehicleFireSmoke
                },
                pos: spawn_pos,
                prev_pos: spawn_pos,
                vel: Vec3::new(ang.cos() * rad_spd, ang.sin() * rad_spd, 0.0) + up_n * up_spd,
                age: 0.0,
                prev_age: 0.0,
                ttl: if is_flame { 1.0 } else { 2.2 },
                size0: if is_flame { 1.0 } else { 1.5 },
                size1: if is_flame { 4.2 } else { 7.5 },
                alpha0: if is_flame { 0.92 } else { 0.95 },
                alpha1: 0.12,
                drag: 2.2,
                swirl_rad,
                prev_swirl_rad: swirl_rad,
                swirl_speed,
                tint: [1.0, 1.0, 1.0],
                variant: u8::from(i % 3 == 0),
            });
        }
        if self.gas_pump_bursts.len() >= 16 {
            self.gas_pump_bursts.remove(0);
        }
        self.gas_pump_bursts.push(GasPumpBurstFx {
            pos,
            up: up_n,
            age: 0.0,
            ttl: 2.0,
            emit_accum: 0.0,
        });
        // Retail `Effect59f070`/`Effect59bb90` (`effects.cpp:2562-2580`): launch ballistic burning
        // embers that leave trailing smoke puffs every `0.1 m` along their parabolic arcs.
        for i in 0..5u32 {
            if self.burning_debris.len() >= 64 {
                self.burning_debris.remove(0);
            }
            let ang = (i as f32 / 5.0 + Self::next_fx_unit(&mut self.bullet_fx_rng) * 0.2)
                * core::f32::consts::TAU;
            let rad_spd = 4.0 + Self::next_fx_unit(&mut self.bullet_fx_rng) * 5.0;
            let up_spd = 7.0 + Self::next_fx_unit(&mut self.bullet_fx_rng) * 5.5;
            let ttl = 1.2 + Self::next_fx_unit(&mut self.bullet_fx_rng) * 1.0;
            self.burning_debris.push(BurningDebrisFx {
                pos: pos + up_n * 0.6,
                vel: Vec3::new(ang.cos() * rad_spd, ang.sin() * rad_spd, 0.0) + up_n * up_spd,
                age: 0.0,
                ttl,
                trail_accum: 0.0,
            });
        }
    }

    /// Spawns a lingering retail `mnFire` flame column at a blown-up gas station fuel pump or burning tanker wreck.
    pub(in crate::live_game) fn push_gas_pump_fire(
        &mut self,
        pos: Vec3,
        up: Vec3,
        duration: f32,
        with_sparks: bool,
        is_tanker_wreck: bool,
    ) {
        let up_n = if up.length_sq() > 1e-4 {
            up.normalized()
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        if self.gas_pump_fires.len() >= 32 {
            self.gas_pump_fires.remove(0);
        }
        self.gas_pump_fires.push(GasPumpFireColumnFx {
            pos,
            up: up_n,
            age: 0.0,
            ttl: duration.max(1.0),
            with_sparks,
            is_tanker_wreck,
            emit_accum: 0.0,
        });
    }

    /// Records a tire skidmark sample (`Trail_Follow`, `effects.cpp:5964-6116`) into the
    /// bounded `trace0`/`trace1` ground decal ring buffer using retail's 3-state accumulator
    /// so slow skids (`< 43 km/h` at 60 Hz) accumulate travel to `0.2 m` without dropping or dashing.
    #[cfg(test)]
    pub(in crate::live_game) fn push_trail_sample(&mut self, ev: TrailFollowVisualEvent) {
        self.push_trail_sample_projected(ev, |_, _, _| None);
    }

    /// Like [`Self::push_trail_sample`], projecting all 4 corners of each generated skidmark quad
    /// onto the road/terrain surface (`+0.06 m` normal lift) via `sample_ground_z(x, y, ref_z)`.
    pub(in crate::live_game) fn push_trail_sample_projected<F>(
        &mut self,
        ev: TrailFollowVisualEvent,
        mut sample_ground_z: F,
    ) where
        F: FnMut(f32, f32, f32) -> Option<f32>,
    {
        let lift = 0.08_f32;
        let p1 = ev.point + ev.normal * lift;
        let reset_state = TrailWheelState {
            state: 1,
            p0: p1,
            n0: ev.normal,
            dir0: Vec3::ZERO,
            w0: ev.width,
            last_seen_time: ev.game_time,
        };
        let Some(mut st) = self.last_trail_wheel.get(&ev.wheel_idx).copied() else {
            self.last_trail_wheel.insert(ev.wheel_idx, reset_state);
            return;
        };
        let dt = ev.game_time - st.last_seen_time;
        let delta = p1 - st.p0;
        let seg_len = delta.length() as f32;
        // Missed ticks (> 0.08 s gap) or teleport/jump (> 6.0 m) start a fresh strip anchor.
        if !(0.0..=0.08).contains(&dt) || seg_len > 6.0 {
            self.last_trail_wheel.insert(ev.wheel_idx, reset_state);
            return;
        }
        st.last_seen_time = ev.game_time;

        if st.state == 1 {
            // Retail state 1: hold `p0` fixed while accumulating at least `0.2 m` of wheel travel.
            if seg_len < 0.2 {
                self.last_trail_wheel.insert(ev.wheel_idx, st);
                return;
            }
            let dir = delta * (1.0 / seg_len);
            let s0 = st.n0.cross(dir);
            let s1 = ev.normal.cross(dir);
            if s0.length_sq() <= 1e-4 || s1.length_sq() <= 1e-4 {
                self.last_trail_wheel.insert(ev.wheel_idx, reset_state);
                return;
            }
            let side0 = s0.normalized() * (st.w0 * 0.5);
            let side1 = s1.normalized() * (ev.width * 0.5);
            Self::push_skidmark_quad(
                &mut self.skidmark_quads,
                ev.trail_kind,
                (st.p0, p1),
                (side0, side1),
                seg_len,
                ev.width,
                &mut sample_ground_z,
            );
            st.state = 2;
            st.p0 = p1;
            st.n0 = ev.normal;
            st.dir0 = dir;
            st.w0 = ev.width;
            self.last_trail_wheel.insert(ev.wheel_idx, st);
            return;
        }

        // Retail state 2: stream connected quads smoothly (`prev_dir` on leading edge).
        if seg_len < 0.05 {
            self.last_trail_wheel.insert(ev.wheel_idx, st);
            return;
        }
        let dir = delta * (1.0 / seg_len);
        if st.dir0.length_sq() >= 1e-4 && st.dir0.dot(dir) < 0.283_662 {
            self.last_trail_wheel.insert(ev.wheel_idx, reset_state);
            return;
        }
        let s0 = if st.dir0.length_sq() >= 1e-4 {
            st.n0.cross(st.dir0)
        } else {
            st.n0.cross(dir)
        };
        let s1 = ev.normal.cross(dir);
        if s0.length_sq() <= 1e-4 || s1.length_sq() <= 1e-4 {
            self.last_trail_wheel.insert(ev.wheel_idx, reset_state);
            return;
        }
        let side0 = s0.normalized() * (st.w0 * 0.5);
        let side1 = s1.normalized() * (ev.width * 0.5);
        Self::push_skidmark_quad(
            &mut self.skidmark_quads,
            ev.trail_kind,
            (st.p0, p1),
            (side0, side1),
            seg_len,
            ev.width,
            &mut sample_ground_z,
        );
        st.p0 = p1;
        st.n0 = ev.normal;
        st.dir0 = dir;
        st.w0 = ev.width;
        self.last_trail_wheel.insert(ev.wheel_idx, st);
    }

    fn push_skidmark_quad<F>(
        quads: &mut VecDeque<SkidmarkQuadFx>,
        trail_kind: i32,
        (p0, p1): (Vec3, Vec3),
        (side0, side1): (Vec3, Vec3),
        seg_len: f32,
        width: f32,
        sample_ground_z: &mut F,
    ) where
        F: FnMut(f32, f32, f32) -> Option<f32>,
    {
        let mut project = |mut pt: Vec3| -> Vec3 {
            if let Some(gz) = sample_ground_z(pt.x, pt.y, pt.z)
                && gz.is_finite()
                && (gz - pt.z).abs() <= 0.75
            {
                pt.z = gz + 0.06;
            }
            pt
        };
        let c0 = project(p0 - side0);
        let c1 = project(p0 + side0);
        let c2 = project(p1 - side1);
        let c3 = project(p1 + side1);
        let v_len = (seg_len / width.max(0.15)).clamp(0.15, 4.0);
        let mk = |pt: Vec3, uv: [f32; 2]| {
            Vertex3D::new(
                [pt.x, pt.y, pt.z],
                [0.0, 0.0, 1.0],
                [255, 255, 255, 255],
                uv,
                [0.0, 0.0],
            )
        };
        let verts = [
            mk(c1, [1.0, 0.0]),
            mk(c3, [1.0, v_len]),
            mk(c2, [0.0, v_len]),
            mk(c2, [0.0, v_len]),
            mk(c1, [1.0, 0.0]),
            mk(c0, [0.0, 0.0]),
        ];
        if quads.len() >= MAX_SKIDMARK_QUADS {
            quads.pop_front();
        }
        quads.push_back(SkidmarkQuadFx {
            kind: u8::from(trail_kind != 0),
            verts,
        });
    }

    /// Injects a presentation-only `Sign_Swing` damped spring impulse onto a standing tree node.
    pub(in crate::live_game) fn push_tree_swing(&mut self, ev: TreeSwingVisualEvent) {
        let scale = (1.0 / (ev.radius.max(1.0) * 1800.0)).min(0.002);
        let dvx = (ev.impulse_xy[0] * scale).clamp(-6.0, 6.0);
        let dvy = (ev.impulse_xy[1] * scale).clamp(-6.0, 6.0);
        if self.tree_springs.len() >= 128
            && !self.tree_springs.contains_key(&ev.tree_node)
            && let Some(first_key) = self.tree_springs.keys().next().copied()
        {
            self.tree_springs.remove(&first_key);
            self.tree_sway_offsets.remove(&first_key);
        }
        let st = self
            .tree_springs
            .entry(ev.tree_node)
            .or_insert(TreeSpringState {
                pos: [0.0, 0.0],
                vel: [0.0, 0.0],
            });
        st.vel[0] = (st.vel[0] + dvx).clamp(-8.0, 8.0);
        st.vel[1] = (st.vel[1] + dvy).clamp(-8.0, 8.0);
    }

    /// Steps presentation-only `Sign_Swing` spring oscillations (stiffness `18`, damping `3.2`).
    pub(in crate::live_game) fn step_tree_springs(&mut self, dt: f32) {
        if self.tree_springs.is_empty() {
            return;
        }
        let dt = dt.clamp(0.0, 0.05);
        const K_SPRING: f32 = 18.0;
        const C_DAMP: f32 = 3.2;
        self.tree_sway_offsets.clear();
        self.tree_springs.retain(|&nid, st| {
            for i in 0..2 {
                let acc = -K_SPRING * st.pos[i] - C_DAMP * st.vel[i];
                st.vel[i] += acc * dt;
                st.pos[i] = (st.pos[i] + st.vel[i] * dt).clamp(-1.8, 1.8);
            }
            let alive = st.pos[0].abs() > 0.005
                || st.pos[1].abs() > 0.005
                || st.vel[0].abs() > 0.005
                || st.vel[1].abs() > 0.005;
            if alive {
                self.tree_sway_offsets.insert(nid, st.pos);
            }
            alive
        });
    }

    /// Spawns retail spinning textured debris shards (`Fx_DebrisBurst` -> `Debris_Construct`,
    /// `effects.cpp:8769-8826`, `world_objects.cpp:2530-2640`): `crPart1..4` shards, tangent-plane
    /// scatter around `ev.normal`, `ttl = 3.0 s`, constant alpha `1.0`, angular spin `(u+1)*PI`.
    pub(in crate::live_game) fn push_debris_burst(&mut self, ev: DebrisBurstVisualEvent) {
        let count = ev.count.clamp(1, 20) as usize;
        let base_sz = ev.size.clamp(0.08, 0.55);
        let spd = ev.speed.clamp(0.5, 30.0);
        let n = if ev.normal.length_sq() > 1e-4 {
            ev.normal.normalized()
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        let ref_axis = if n.z.abs() < 0.9 {
            Vec3::new(0.0, 0.0, 1.0)
        } else {
            Vec3::new(1.0, 0.0, 0.0)
        };
        let tan_a = n.cross(ref_axis).normalized();
        let tan_b = n.cross(tan_a).normalized();
        for _ in 0..count {
            let w_jitter = (Self::next_fx_unit(&mut self.bullet_fx_rng)
                - Self::next_fx_unit(&mut self.bullet_fx_rng))
                * 0.1
                + 1.0;
            let r3 = (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * 1.4;
            let r4 = (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * 1.4;
            let k_jitter = (Self::next_fx_unit(&mut self.bullet_fx_rng)
                - Self::next_fx_unit(&mut self.bullet_fx_rng))
                * 0.1
                + 1.0;
            let m_jitter = (Self::next_fx_unit(&mut self.bullet_fx_rng)
                - Self::next_fx_unit(&mut self.bullet_fx_rng))
                * 0.1
                + 1.0;
            let v = (tan_b * r3 + tan_a * r4) * (spd * k_jitter) + ev.vel * m_jitter;
            let frame = (Self::next_fx_rng(&mut self.bullet_fx_rng) & 3) as u8;
            let spin_angle = Self::next_fx_unit(&mut self.bullet_fx_rng) * core::f32::consts::TAU;
            let spin_dir = if (Self::next_fx_rng(&mut self.bullet_fx_rng) & 1) == 0 {
                1.0
            } else {
                -1.0
            };
            let spin_speed = spin_dir
                * (Self::next_fx_unit(&mut self.bullet_fx_rng) + 1.0)
                * core::f32::consts::PI;
            if self.debris_chunks.len() >= MAX_DEBRIS_CHUNKS {
                self.debris_chunks.pop_front();
            }
            self.debris_chunks.push_back(DebrisChunkFx {
                pos: ev.pos,
                prev_pos: ev.pos,
                vel: v,
                size: base_sz * w_jitter,
                age: 0.0,
                ttl: 3.0,
                frame,
                spin_angle,
                prev_spin_angle: spin_angle,
                spin_speed,
            });
        }
    }

    /// Spawns retail `Gauge_Create` -> `Fountain_Construct` -> `Stream_Construct` (`helicopter.cpp:836-853`,
    /// `media.cpp:4262-4317, 2881-2896, 4165-4196`): `10` streams × `10` opaque 1-pixel `PointList`
    /// dots (`100` points total) using strict alternating 2-color grass/dirt or sand/ice palettes.
    pub(in crate::live_game) fn push_wheel_spray(&mut self, ev: WheelSprayVisualEvent) {
        let speed = (f64::from(ev.span) / 7.0).clamp(0.05, 8.0);
        let base_dir = if ev.dir.length_sq() > 1e-4 {
            ev.dir.normalized()
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        let pal = if ev.alt {
            // Grass/dirt (`0xFF1E1E1E`, `0xFF323C1E`)
            [
                [
                    0x1E as f32 / 255.0,
                    0x1E as f32 / 255.0,
                    0x1E as f32 / 255.0,
                    1.0,
                ],
                [
                    0x32 as f32 / 255.0,
                    0x3C as f32 / 255.0,
                    0x1E as f32 / 255.0,
                    1.0,
                ],
            ]
        } else {
            // Sand/ice (`0xFF1E1E1E`, `0xFF646464`)
            [
                [
                    0x1E as f32 / 255.0,
                    0x1E as f32 / 255.0,
                    0x1E as f32 / 255.0,
                    1.0,
                ],
                [
                    0x64 as f32 / 255.0,
                    0x64 as f32 / 255.0,
                    0x64 as f32 / 255.0,
                    1.0,
                ],
            ]
        };
        for s_idx in 0..10usize {
            let r1 = (Self::next_fx_rng(&mut self.bullet_fx_rng) % 10) as f64;
            let sp = ((1.0 + r1 * 0.02) * speed * 0.2).sqrt();
            let ttl = ((sp + sp) as f32).clamp(0.15, 2.0);
            let r2 = (Self::next_fx_rng(&mut self.bullet_fx_rng) % 100) - 50;
            let ang = (r2 as f32) * (core::f32::consts::PI / 400.0);
            let (sin_a, cos_a) = ang.sin_cos();
            let wx = base_dir.x * cos_a - base_dir.y * sin_a;
            let wy = base_dir.x * sin_a + base_dir.y * cos_a;
            let lift = base_dir.z.max(0.1);
            let k = ((sp * 10.0) as f32 / lift).clamp(0.5, 28.0);
            let vel = Vec3::new(wx * k, wy * k, lift * k);
            for p_idx in 0..10usize {
                let jx = (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * 0.2;
                let jy = (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * 0.2;
                let jz = (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * 0.2;
                let stagger = (p_idx as f32) * 0.014;
                let pos = ev.pos + Vec3::new(jx, jy, jz) + vel * stagger
                    - Vec3::new(0.0, 0.0, 4.5 * stagger * stagger);
                if self.spray_drops.len() >= MAX_SPRAY_DROPS {
                    self.spray_drops.pop_front();
                }
                self.spray_drops.push_back(SprayDropFx {
                    pos,
                    prev_pos: pos,
                    vel: Vec3::new(vel.x, vel.y, vel.z - 9.0 * stagger),
                    age: stagger,
                    ttl: (ttl + stagger).min(2.2),
                    color: pal[(s_idx + p_idx) & 1],
                });
            }
        }
    }

    /// Spawns retail body/wall scrape sparks (`Fx_Skid1`, `effects.cpp:1347-1355`): preserves raw
    /// un-normalized scrape velocity (`Sparks_Burst`) and fires a `0.08 s` `Fader_Start` flash light.
    pub(in crate::live_game) fn push_skid_sparks(&mut self, ev: SkidFxVisualEvent, game_time: f64) {
        let len = ev.vel.length() as f32;
        if !len.is_finite() {
            return;
        }
        let count = (len * 6.0).min(100.0) as i32;
        if count <= 0 {
            return;
        }
        let vel = if ev.vel.length_sq() > 1e-4 {
            ev.vel
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };
        let rng_state = &mut self.bullet_fx_rng;
        let spawned = self.bullet_sparks.burst(
            [ev.point.x, ev.point.y, ev.point.z],
            [vel.x, vel.y, vel.z],
            count,
            game_time,
            &mut || Self::next_fx_rng(rng_state),
        );
        if spawned && count >= 5 {
            self.push_fx_flash_light(ev.point, [1.0, 0.72, 0.25], 25.0, 0.08);
        }
    }

    /// Retail `Sky_DrawTinted` / `Effect_DrawTinted251` (`world_objects.cpp:2175-2210, 2589`):
    /// converts `sky_fog_palette_rgb` to HSL -> `s *= 0.5`, `l = min(l + 0.375, 1.0)`.
    pub(in crate::live_game) fn rain_mist_tint(
        last_weather: Option<&openkor_world::weather::WeatherFrameOutput>,
    ) -> [f32; 3] {
        let sky_rgb_u8 = last_weather.map_or([115, 122, 133], |w| w.sky.sky_fog_palette_rgb);
        let mist4 = rgb_to_hsl_mod(sky_rgb_u8, 0.5, 0.0, 1.0, 0.375);
        [mist4[0], mist4[1], mist4[2]]
    }

    /// Spawns retail wet-road tire spray (`Fx_CrashBurstDirect`, `effects.cpp:2739-2777`):
    /// `Effect59c6c0` (`0.8 s`, `drag = 15`, `alpha = 0.24`) + `Effect59cea0` (`0.3 s`, `drag = 0`, `alpha = 0.20`).
    pub(in crate::live_game) fn push_crash_burst(
        &mut self,
        ev: CrashBurstVisualEvent,
        mist_tint: [f32; 3],
    ) {
        if (ev.flags & 2) == 0 || (ev.vel.length() as f32) < 5.0 {
            return;
        }
        let sz = ev.size.clamp(0.25, 1.2);
        let q = ev.point + Vec3::new(0.0, 0.0, sz * 0.862_069);
        let r = q + ev.dir * 0.15;
        let ang = Self::next_fx_unit(&mut self.bullet_fx_rng) * core::f32::consts::TAU;
        self.push_vehicle_particle(VehicleParticle {
            kind: VehicleParticleKind::RainSpray,
            pos: q,
            prev_pos: q,
            vel: ev.vel - ev.dir,
            age: 0.0,
            prev_age: 0.0,
            ttl: 0.80,
            size0: sz * 1.293_103,
            size1: sz * 5.172_414,
            alpha0: 0.24,
            alpha1: 0.24,
            drag: 15.0,
            swirl_rad: ang,
            prev_swirl_rad: ang,
            swirl_speed: 3.8,
            tint: mist_tint,
            variant: 3,
        });
        self.push_vehicle_particle(VehicleParticle {
            kind: VehicleParticleKind::RainSpray,
            pos: r,
            prev_pos: r,
            vel: ev.vel,
            age: 0.0,
            prev_age: 0.0,
            ttl: 0.30,
            size0: sz * 4.310_345,
            size1: sz * 4.310_345,
            alpha0: 0.20,
            alpha1: 0.20,
            drag: 0.0,
            swirl_rad: ang + 1.5,
            prev_swirl_rad: ang + 1.5,
            swirl_speed: -4.5,
            tint: mist_tint,
            variant: 3,
        });
    }

    /// Spawns and steps world-positioned animated lightning bolt sheets (`SkyEffect`, `0.7 s`)
    /// whenever storm lightning fires, queuing `pending_thunder_sfx` on completion (`Wea_Lightning`,
    /// `src/truck/weather.cpp:422-452`).
    pub(in crate::live_game) fn step_lightning_bolts(
        &mut self,
        host: &NativeWorldHost,
        cam_world: &Mat3x4,
        dt: f32,
    ) {
        let dt = dt.clamp(0.0, 0.1);
        for bolt in &mut self.lightning_bolts {
            bolt.age += dt;
            if bolt.age >= 0.7 {
                self.pending_thunder_sfx = true;
            }
        }
        self.lightning_bolts.retain(|b| b.age < 0.7);
        let now = host.env.clock.main_view_time;
        if now < self.last_lightning_spawn_time {
            self.last_lightning_spawn_time = -100.0;
        }
        if (host.env.lightning_flags & 2) != 0 && now - self.last_lightning_spawn_time >= 1.5 {
            self.last_lightning_spawn_time = now;
            let cm = &cam_world.m;
            // Place bolt 300 m ahead inside horizontal cab FOV (`±190 m` -> `±32°`) and high enough
            // to clear roadside trees/hills cleanly in Pass 3 (before room geometry).
            let lateral = (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * 380.0;
            let bx = lateral * cm[0] + 300.0 * cm[3] + 20.0 * cm[6] + cm[9];
            let by = lateral * cm[1] + 300.0 * cm[4] + 20.0 * cm[7] + cm[10];
            let bz = 20.0_f32.max(cm[11] + 5.0);
            if self.lightning_bolts.len() >= 4 {
                self.lightning_bolts.remove(0);
            }
            self.lightning_bolts.push(LightningBoltFx {
                pos: Vec3::new(bx, by, bz),
                age: 0.0,
            });
        }
    }

    /// Advances presentation-only bullet sparks, ground dust, mine explosions,
    /// debris chunks, spray fountains, and flash lights.
    pub(in crate::live_game) fn step_bullet_fx(&mut self, game_time: f64, dt: f32) {
        let dt = dt.clamp(0.0, 0.1);
        let rng_state = &mut self.bullet_fx_rng;
        self.bullet_sparks
            .step_frame(game_time, f64::from(dt), &mut || {
                Self::next_fx_rng(rng_state)
            });
        for d in &mut self.debris_chunks {
            d.prev_pos = d.pos;
            d.prev_spin_angle = d.spin_angle;
            d.age += dt;
            d.vel.z -= 9.81 * dt;
            d.pos += d.vel * dt;
            d.spin_angle += d.spin_speed * dt;
        }
        self.debris_chunks.retain(|d| d.age < d.ttl);
        for sp in &mut self.spray_drops {
            sp.prev_pos = sp.pos;
            sp.age += dt;
            sp.vel.z -= 9.0 * dt;
            sp.pos += sp.vel * dt;
        }
        self.spray_drops.retain(|sp| sp.age < sp.ttl);
        for d in &mut self.bullet_dust {
            d.age += dt;
        }
        self.bullet_dust.retain(|d| d.age < d.ttl);
        for ex in &mut self.mine_explosions {
            ex.age += dt;
        }
        self.mine_explosions.retain(|ex| ex.age < ex.ttl);
        for fl in &mut self.fx_flash_lights {
            fl.age += dt;
        }
        self.fx_flash_lights.retain(|fl| fl.age < fl.ttl);
    }

    #[inline]
    pub(in crate::live_game) fn next_fx_unit(state: &mut u32) -> f32 {
        Self::next_fx_rng(state) as f32 / 32767.0
    }

    pub(in crate::live_game) fn push_vehicle_particle(&mut self, p: VehicleParticle) {
        if self.vehicle_particles.len() >= MAX_VEHICLE_PARTICLES {
            self.vehicle_particles.pop_front();
        }
        self.vehicle_particles.push_back(p);
    }

    /// Pushes a `WheelDust` puff while capping active dust at `MAX_ACTIVE_WHEEL_DUST` via oldest-dust
    /// FIFO eviction (never hard-rejecting new dust; once at `MAX_ACTIVE_WHEEL_DUST`, evicts oldest
    /// dust rather than non-dust exhaust/fire/spray).
    pub(in crate::live_game) fn push_wheel_dust_particle(
        &mut self,
        p: VehicleParticle,
        active_wheel_dust: &mut usize,
    ) {
        if self.vehicle_particles.len() >= MAX_VEHICLE_PARTICLES {
            *active_wheel_dust = self
                .vehicle_particles
                .iter()
                .filter(|existing| existing.kind == VehicleParticleKind::WheelDust)
                .count();
        }
        if *active_wheel_dust >= MAX_ACTIVE_WHEEL_DUST
            && let Some(idx) = self
                .vehicle_particles
                .iter()
                .position(|existing| existing.kind == VehicleParticleKind::WheelDust)
        {
            self.vehicle_particles.remove(idx);
            *active_wheel_dust = active_wheel_dust.saturating_sub(1);
        }
        if self.vehicle_particles.len() >= MAX_VEHICLE_PARTICLES
            && let Some(evicted) = self.vehicle_particles.pop_front()
            && evicted.kind == VehicleParticleKind::WheelDust
        {
            *active_wheel_dust = active_wheel_dust.saturating_sub(1);
        }
        *active_wheel_dust += 1;
        self.vehicle_particles.push_back(p);
    }

    /// Steps and emits presentation-only vehicle exhaust smoke (`msmoke00..03`, `Effect59c420`),
    /// rainy road spray (`mvapor03`, `Fx_CrashBurst` `Effect59c6c0`/`Effect59cea0` for player,
    /// traffic, and semitrailers), hard-braking white tire smoke (`mvapor00..03`, `Effect59d4a0`
    /// with `Smoke_Step` and `Worobj_59d760`), and dirt-road dust (`dust00..03`, `Fx_WheelDust`
    /// including extra truck axles and hitched semitrailers) using strictly read-only world
    /// queries (zero simulation/Oracle perturbation).
    pub(in crate::live_game) fn step_vehicle_particles(
        &mut self,
        host: &NativeWorldHost,
        dt: f32,
        cam_pos: Vec3,
    ) {
        let dt = dt.clamp(0.0, 0.1);
        self.particle_tick = self.particle_tick.wrapping_add(1);
        for p in &mut self.vehicle_particles {
            p.prev_pos = p.pos;
            p.prev_age = p.age;
            p.prev_swirl_rad = p.swirl_rad;
            p.age += dt;
            p.pos += p.vel * dt;
            if p.kind == VehicleParticleKind::RainSpray {
                // Retail `Swirl_Step` (`world_objects.cpp:2115-2145`): UV spin slows quadratically
                // with remaining lifetime `(1 - age/ttl)^2`.
                let rem = (1.0 - p.age / p.ttl.max(1e-3)).clamp(0.0, 1.0);
                p.swirl_rad += p.swirl_speed * rem * rem * dt;
            } else {
                p.swirl_rad += p.swirl_speed * dt;
            }
            if p.drag > 0.0 {
                let spd = p.vel.length() as f32;
                if spd > 1e-3 {
                    let decel = p.drag * dt;
                    if decel >= spd {
                        p.vel = Vec3::ZERO;
                    } else {
                        p.vel *= (spd - decel) / spd;
                    }
                }
            }
            match p.kind {
                // Retail `Sprite_Drift`: rises at +0.5 m/s once ejection drag settles.
                VehicleParticleKind::ExhaustSmoke => {
                    if p.vel.z < 0.5 {
                        p.vel.z = (p.vel.z + 1.2 * dt).min(0.5);
                    }
                }
                // Retail `Swirl_Step` (`RainSpray`) & `Smoke_Step` (`BrakeSmoke`): no artificial lift.
                VehicleParticleKind::RainSpray | VehicleParticleKind::BrakeSmoke => {}
                // Retail `SmokePuff_Step` (`world_objects.cpp:2355-2411`): gentle horizontal swirl
                // drift + bounded low rise (no unbounded upward acceleration).
                VehicleParticleKind::WheelDust => {
                    p.pos.x += p.swirl_rad.cos() * 0.35 * dt;
                    p.pos.y += p.swirl_rad.sin() * 0.35 * dt;
                    p.pos.z += 0.55 * dt;
                }
                // Retail `Effect59c420` / `Fx_SparksByStrength`: buoyant fire smoke & flames.
                VehicleParticleKind::VehicleFireSmoke | VehicleParticleKind::VehicleFlame => {
                    if p.vel.z < 1.5 {
                        p.vel.z = (p.vel.z + 2.0 * dt).min(1.5);
                    }
                }
            }
        }
        self.vehicle_particles.retain(|p| p.age < p.ttl);

        // Advance active gas-station `mnBlow3` rising bursts and `mnFire` flame columns.
        if !self.gas_pump_bursts.is_empty() {
            let mut bursts = std::mem::take(&mut self.gas_pump_bursts);
            for b in &mut bursts {
                b.age += dt;
                b.pos += b.up * (2.0 * dt);
                b.emit_accum += dt;
                if (b.pos - cam_pos).length_sq() <= 220.0 * 220.0 && b.emit_accum >= 0.045 {
                    b.emit_accum = 0.0;
                    for i in 0..3u32 {
                        let rx = (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * 2.4;
                        let ry = (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * 2.4;
                        let is_flame = i == 0;
                        let swirl_rad =
                            Self::next_fx_unit(&mut self.bullet_fx_rng) * core::f32::consts::TAU;
                        let swirl_speed = (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * 2.5;
                        let spawn_pos = b.pos + Vec3::new(rx * 0.6, ry * 0.6, 0.0);
                        self.push_vehicle_particle(VehicleParticle {
                            kind: if is_flame {
                                VehicleParticleKind::VehicleFlame
                            } else {
                                VehicleParticleKind::VehicleFireSmoke
                            },
                            pos: spawn_pos,
                            prev_pos: spawn_pos,
                            vel: Vec3::new(rx, ry, 0.0) + b.up * (3.0 + (i as f32) * 0.8),
                            age: 0.0,
                            prev_age: 0.0,
                            ttl: if is_flame { 0.85 } else { 1.85 },
                            size0: if is_flame { 1.1 } else { 1.4 },
                            size1: if is_flame { 3.8 } else { 6.5 },
                            alpha0: if is_flame { 0.88 } else { 0.90 },
                            alpha1: 0.12,
                            drag: 1.8,
                            swirl_rad,
                            prev_swirl_rad: swirl_rad,
                            swirl_speed,
                            tint: [1.0, 1.0, 1.0],
                            variant: u8::from(i == 2),
                        });
                    }
                }
            }
            bursts.retain(|b| b.age < b.ttl);
            self.gas_pump_bursts = bursts;
        }
        if !self.gas_pump_fires.is_empty() {
            let mut fires = std::mem::take(&mut self.gas_pump_fires);
            for f in &mut fires {
                f.age += dt;
                f.emit_accum += dt;
                if (f.pos - cam_pos).length_sq() <= 220.0 * 220.0 && f.emit_accum >= 0.08 {
                    f.emit_accum = 0.0;
                    let fade = (1.0 - ((f.age - (f.ttl - 5.0)).max(0.0) / 5.0)).clamp(0.2, 1.0);
                    let rx = (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * 1.1;
                    let ry = (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * 1.1;
                    let swirl_rad =
                        Self::next_fx_unit(&mut self.bullet_fx_rng) * core::f32::consts::TAU;
                    let swirl_speed = (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * 2.2;
                    let is_flame =
                        f.with_sparks || Self::next_fx_unit(&mut self.bullet_fx_rng) < 0.65;
                    let spawn_pos = f.pos + Vec3::new(rx * 0.45, ry * 0.45, 0.0);
                    self.push_vehicle_particle(VehicleParticle {
                        kind: if is_flame {
                            VehicleParticleKind::VehicleFlame
                        } else {
                            VehicleParticleKind::VehicleFireSmoke
                        },
                        pos: spawn_pos,
                        prev_pos: spawn_pos,
                        vel: Vec3::new(rx * 0.7, ry * 0.7, 0.0) + f.up * (3.2 * fade),
                        age: 0.0,
                        prev_age: 0.0,
                        ttl: if is_flame { 0.95 } else { 2.2 },
                        size0: if is_flame { 0.85 * fade } else { 1.1 * fade },
                        size1: if is_flame { 2.5 * fade } else { 4.8 * fade },
                        alpha0: if is_flame { 0.82 * fade } else { 0.72 * fade },
                        alpha1: 0.08,
                        drag: 1.5,
                        swirl_rad,
                        prev_swirl_rad: swirl_rad,
                        swirl_speed,
                        tint: [1.0, 1.0, 1.0],
                        variant: u8::from(!f.with_sparks),
                    });
                }
            }
            fires.retain(|f| f.age < f.ttl);
            self.gas_pump_fires = fires;
        }
        // Advance ballistic burning debris embers (`Effect59f070`) and emit `0.1 m` smoke trail
        // puffs (`Effect59bb90`) along each parabolic trajectory.
        if !self.burning_debris.is_empty() {
            let mut embers = std::mem::take(&mut self.burning_debris);
            for e in &mut embers {
                e.age += dt;
                e.vel.z -= 9.8 * dt;
                let step = e.vel * dt;
                e.pos += step;
                e.trail_accum += step.length() as f32;
                if (e.pos - cam_pos).length_sq() <= 220.0 * 220.0 {
                    let mut emitted = 0u32;
                    while e.trail_accum >= 0.1 && emitted < 3 {
                        e.trail_accum -= 0.1;
                        emitted += 1;
                        let is_flame =
                            e.age < 0.45 && Self::next_fx_unit(&mut self.bullet_fx_rng) < 0.35;
                        let swirl_rad =
                            Self::next_fx_unit(&mut self.bullet_fx_rng) * core::f32::consts::TAU;
                        self.push_vehicle_particle(VehicleParticle {
                            kind: if is_flame {
                                VehicleParticleKind::VehicleFlame
                            } else {
                                VehicleParticleKind::VehicleFireSmoke
                            },
                            pos: e.pos,
                            prev_pos: e.pos,
                            vel: Vec3::new(0.0, 0.0, 0.8),
                            age: 0.0,
                            prev_age: 0.0,
                            ttl: if is_flame { 0.35 } else { 0.70 },
                            size0: 0.25,
                            size1: if is_flame { 0.95 } else { 1.45 },
                            alpha0: if is_flame { 0.85 } else { 0.65 },
                            alpha1: 0.05,
                            drag: 1.5,
                            swirl_rad,
                            prev_swirl_rad: swirl_rad,
                            swirl_speed: 1.2,
                            tint: [1.0, 1.0, 1.0],
                            variant: 0,
                        });
                    }
                }
            }
            embers.retain(|e| e.age < e.ttl);
            self.burning_debris = embers;
        }
        // Advance retail `0.3 s` `Blow_Construct` hood ignition fire fountains (`EffFireTask`).
        if !self.hood_blow_fountains.is_empty() {
            let mut fountains = std::mem::take(&mut self.hood_blow_fountains);
            for f in &mut fountains {
                f.age += dt;
                f.emit_accum += dt;
                if f.emit_accum >= 0.05
                    && let Some(v) = host.world.core.vehicles.get(f.car_id)
                    && let Some(b) = host.world.core.fleet.get(v.body)
                {
                    f.emit_accum = 0.0;
                    let mm = b.item.saved_mat_3336;
                    let origin = f.local_origin.transform_point(&mm);
                    if (origin - cam_pos).length_sq() <= 160.0 * 160.0 {
                        let up_axis = Vec3::new(mm.m[6], mm.m[7], mm.m[8]);
                        for k in 0..3u32 {
                            let ang = Self::next_fx_unit(&mut self.bullet_fx_rng)
                                * core::f32::consts::TAU;
                            let rad = 1.8 + Self::next_fx_unit(&mut self.bullet_fx_rng) * 2.2;
                            let is_flame = k < 2;
                            self.push_vehicle_particle(VehicleParticle {
                                kind: if is_flame {
                                    VehicleParticleKind::VehicleFlame
                                } else {
                                    VehicleParticleKind::VehicleFireSmoke
                                },
                                pos: origin,
                                prev_pos: origin,
                                vel: Vec3::new(ang.cos() * rad, ang.sin() * rad, 0.0)
                                    + up_axis * (4.0 + (k as f32) * 1.1),
                                age: 0.0,
                                prev_age: 0.0,
                                ttl: if is_flame { 0.55 } else { 1.10 },
                                size0: if is_flame { 0.45 } else { 0.70 },
                                size1: if is_flame { 2.0 } else { 3.4 },
                                alpha0: 0.85,
                                alpha1: 0.10,
                                drag: 2.5,
                                swirl_rad: ang,
                                prev_swirl_rad: ang,
                                swirl_speed: 2.0,
                                tint: [1.0, 1.0, 1.0],
                                variant: u8::from(k == 1),
                            });
                        }
                    }
                }
            }
            fountains.retain(|f| f.age < f.ttl);
            self.hood_blow_fountains = fountains;
        }
        // Prune despawned or cooled vehicles so `active_fire_flash_cars` stays bounded even when
        // AI cars leave the 140 m particle radius or despawn mid-fire.
        self.active_fire_flash_cars.retain(|id| {
            host.world
                .core
                .vehicles
                .get(*id)
                .is_some_and(|v| (1..=4).contains(&v.effect_21568.state_10176))
        });
        self.tanker_explosion_started
            .retain(|id| host.world.core.vehicles.get(*id).is_some());

        let stillness = host.world.core.weather.active_stillness();
        let weather_wave = host.world.core.weather.active_wave_value(0.0) as f32;
        let rain_wet = stillness.is_finite() && stillness > 0.2;
        let dust_allowed = wheel_dust_allowed(weather_wave, stillness);
        let dust_spawn_prob = wheel_dust_spawn_prob(dt);
        let mist_tint = Self::rain_mist_tint(host.env.last_weather.as_ref());
        let fx_q = EffectsQualityTable::from_settings(self.quality_level, self.detail_level);
        // Deviation DEV-040: opt-in dry-asphalt wheel-slip tire smoke gate (`wetness < 0.45`).
        let allow_dry_tire_smoke =
            self.tire_smoke_enabled && fx_q.vapor_smoke && self.surface_wetness.wetness < 0.45;
        // Retail `Fx_Scale75()` (`Weather_GetWorldBrightness() * 0.75`): `w.sky.brightness`
        // combines sun + ambient + env_amb so noon stays bright (`1.0`) while dusk/night darken.
        let daylight_bright = host
            .env
            .last_weather
            .as_ref()
            .map_or(1.0_f32, |w| w.sky.brightness)
            .clamp(0.15, 1.0);
        let mut active_wheel_dust = self
            .vehicle_particles
            .iter()
            .filter(|p| p.kind == VehicleParticleKind::WheelDust)
            .count();
        let player_car = host
            .world
            .core
            .player_view
            .validated_player_car(&host.world.core.vehicles);
        let player_trailer = player_car
            .and_then(|c| host.world.core.vehicles.get(c))
            .and_then(|v| v.hitch_partner);

        let mut car_idx = 0u32;
        for car_id in host.world.core.vehicles.iter_active() {
            car_idx = car_idx.wrapping_add(1);
            let Some(v) = host.world.core.vehicles.get(car_id) else {
                continue;
            };
            if v.i9548 == 5 {
                continue; // skip police helicopters
            }
            let Some(ls) = host.world.core.vehicles.lamp_snapshot(
                car_id,
                &host.world.core.fleet,
                &host.world.core.cabs,
                &host.world.core.weather,
            ) else {
                continue;
            };
            let mm = ls.mat692.mul_mat(&ls.mat500);
            let car_pos = Vec3::new(mm.m[9], mm.m[10], mm.m[11]);
            let is_player_or_tr = player_car == Some(car_id) || player_trailer == Some(car_id);
            let dist_sq = (car_pos - cam_pos).length_sq();
            if !is_player_or_tr && dist_sq > 140.0 * 140.0 {
                continue;
            }
            let Some(rec) = usize::try_from(ls.car_type)
                .ok()
                .and_then(|i| host.world.core.catalog.types.get(i))
            else {
                continue;
            };
            let vel = Vec3::new(ls.vel[0], ls.vel[1], ls.vel[2]);
            let speed = vel.length() as f32;
            let right_axis = Vec3::new(mm.m[0], mm.m[1], mm.m[2]);
            let up_axis = Vec3::new(mm.m[6], mm.m[7], mm.m[8]);
            // Continuous smoke/flame billboards run at ~20 Hz (matching retail ~15–20 Hz frame
            // cadence and `WheelDust` / `gas_pump_fires`), preventing 60 Hz overdraw spikes on
            // high-DPI HDR render targets.
            let emit_20hz = (self.particle_tick.wrapping_add(car_idx)).is_multiple_of(3);

            // 1. Heavy-truck diesel exhaust (`msmoke00..03`, retail `vehicle.cpp:1457-1481` +
            //    `Effect59c420`): fires on `(sync_flags_20900 & 2) && (net_flags_10164 & 0x400)`
            //    (launch/low-speed throttle), cycling `msmoke00..03` over `0.75s`, `0.5m -> 4.0m`.
            let exhaust_active =
                (ls.sync_flags_20900 & 2) != 0 && (ls.net_flags_10164 & 0x400) != 0;
            if exhaust_active && emit_20hz {
                for pipe in 0..2 {
                    let p_local = rec.cam_lamp_vecs_1856[pipe * 2];
                    let d_local = rec.cam_lamp_vecs_1856[pipe * 2 + 1];
                    // Retail uses `|z| >= 10.0` (`20.0`) as unused-pipe sentinel (`vehicle.cpp:1469`).
                    if !p_local[2].is_finite() || p_local[2].abs() >= 10.0 {
                        continue;
                    }
                    let world_pos =
                        Vec3::new(p_local[0], p_local[1], p_local[2]).transform_point(&mm);
                    // Retail preserves un-normalized `d_local` magnitude with no added vehicle vel (`vehicle.cpp:1475`).
                    let eject_vel =
                        Vec3::new(d_local[0], d_local[1], d_local[2]).transform_dir(&mm);
                    let init_vel = if eject_vel.length_sq() > 1e-4 {
                        eject_vel
                    } else {
                        up_axis * 2.5
                    };
                    self.push_vehicle_particle(VehicleParticle {
                        kind: VehicleParticleKind::ExhaustSmoke,
                        pos: world_pos,
                        prev_pos: world_pos,
                        vel: init_vel,
                        age: 0.0,
                        prev_age: 0.0,
                        ttl: 0.75,
                        size0: 0.50,
                        size1: 4.00,
                        alpha0: 1.00,
                        alpha1: 0.20,
                        drag: 3.0,
                        swirl_rad: 0.0,
                        prev_swirl_rad: 0.0,
                        swirl_speed: 0.0,
                        tint: [1.0, 1.0, 1.0],
                        variant: 0,
                    });
                }
            }

            // 1b. Retail `Car_Effects` `effect_21568` (`vehicle.cpp:1507-1581` +
            //     `Fx_SparksByStrength` `effects.cpp:2586-2611` + `Lamp_Flash` `blowkapot3Sound`):
            //     damage/burn smoke (`msmoke00..03` / `mvapor00..03`), flames (`burn01..03`),
            //     and one-shot hood-blow burst + flash light when entering `strength > 0.7`.
            let st = ls.effect_state;
            if (ls.sync_flags_20900 & 0x100) != 0 && (1..=4).contains(&st) {
                let raw_n = (ls.effect_curve_val * f64::from(rec.bbox_size[0]) * 3.0) as i32;
                let n = raw_n.clamp(0, 3);
                let strength = ls.effect_curve_out * 0.6 + 0.4;
                if n > 0 && strength >= 0.4 {
                    let eng = rec.cam_lamp_vecs_1856[4];
                    let cg_y = rec.cg_offset_396[1];
                    let clamp_hood = (eng[1] - cg_y) > 0.0;
                    let amp = if clamp_hood {
                        ls.effect_curve_amp * rec.bbox_size[0]
                    } else {
                        ls.effect_curve_amp * rec.bbox_size[0] * 6.0
                    };
                    if (st == 1 || st == 2)
                        && strength > 0.7
                        && self.active_fire_flash_cars.insert(car_id)
                    {
                        let eng_world = Vec3::new(eng[0], eng[1], eng[2]).transform_point(&mm);
                        self.pending_blow_sounds.push(eng_world);
                        self.push_fx_flash_light(eng_world, [1.0, 0.62, 0.18], 70.0, 0.35);
                        // Retail `BlowProcessTank` : class-3 tanker vehicles ignite
                        // a multi-point explosion + 15..20 s fire columns along the tank body.
                        if rec.category == 3 && self.tanker_explosion_started.insert(car_id) {
                            for offset_y in [-4.5_f32, -1.5, 1.5, 4.5] {
                                let p = Vec3::new(0.0, offset_y, 1.4).transform_point(&mm);
                                self.push_gas_pump_explosion(p, up_axis);
                                let dur = 15.0 + Self::next_fx_unit(&mut self.bullet_fx_rng) * 5.0;
                                self.push_gas_pump_fire(p, up_axis, dur, true, true);
                            }
                        }
                        // Retail `Blow_Construct` (`effects.cpp:8660-8742`): 0.3 s hood fire
                        // fountain (`EffFireTask`) + 6 `crPart1..4` hood shards.
                        if self.hood_blow_fountains.len() >= 8 {
                            self.hood_blow_fountains.remove(0);
                        }
                        self.hood_blow_fountains.push(HoodBlowFountainFx {
                            car_id,
                            local_origin: Vec3::new(eng[0], eng[1], eng[2]),
                            age: 0.0,
                            ttl: 0.30,
                            emit_accum: 0.0,
                        });
                        self.push_debris_burst(DebrisBurstVisualEvent {
                            pos: eng_world,
                            normal: up_axis,
                            vel,
                            size: 0.30,
                            count: 6,
                            speed: 3.0,
                            kind: 0,
                        });
                        for burst_i in 0..10u32 {
                            let ang = (burst_i as f32 / 10.0) * core::f32::consts::TAU;
                            let rad_spd = 2.0 + Self::next_fx_unit(&mut self.bullet_fx_rng) * 2.5;
                            let bvel = vel * 0.4
                                + Vec3::new(ang.cos() * rad_spd, ang.sin() * rad_spd, 5.0);
                            let is_flame = burst_i % 2 == 0;
                            let burst_swirl_rad = Self::next_fx_unit(&mut self.bullet_fx_rng)
                                * core::f32::consts::TAU;
                            let burst_swirl_speed =
                                (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * 3.0;
                            self.push_vehicle_particle(VehicleParticle {
                                kind: if is_flame {
                                    VehicleParticleKind::VehicleFlame
                                } else {
                                    VehicleParticleKind::VehicleFireSmoke
                                },
                                pos: eng_world,
                                prev_pos: eng_world,
                                vel: bvel,
                                age: 0.0,
                                prev_age: 0.0,
                                ttl: if is_flame { 0.75 } else { 1.50 },
                                size0: if is_flame { 0.6 } else { 1.0 },
                                size1: if is_flame { 2.8 } else { 5.0 },
                                alpha0: if is_flame { 0.85 } else { 1.0 },
                                alpha1: 0.20,
                                drag: 3.0,
                                swirl_rad: burst_swirl_rad,
                                prev_swirl_rad: burst_swirl_rad,
                                swirl_speed: burst_swirl_speed,
                                tint: [1.0, 1.0, 1.0],
                                variant: u8::from(burst_i % 3 == 0),
                            });
                        }
                    }

                    if emit_20hz {
                        let hi = rec.bbox_max;
                        let lo = rec.bbox_min;
                        let lift_z = rec.bbox_size[2] + 1.0;
                        let q = (strength - 0.4) * 1.666_666_6;
                        let fwd500 = Vec3::new(ls.mat500.m[3], ls.mat500.m[4], ls.mat500.m[5]);
                        for _ in 0..n {
                            let r1 = (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * amp;
                            let r2 = (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * amp;
                            let r3 = (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * 0.3;
                            let mut p_loc = Vec3::new(eng[0] + r1, eng[1] + r2, eng[2] + r3);
                            let mut v_emit = Vec3::new(vel.x, vel.y, vel.z + lift_z);
                            let e = cg_y - p_loc.y;
                            if e < 1.0 && e > -1.0 {
                                p_loc.y += 2.0;
                                v_emit += fwd500 * (e + 1.0);
                            }
                            if clamp_hood {
                                p_loc.x = p_loc.x.clamp(lo[0], hi[0]);
                                p_loc.y = p_loc.y.clamp(lo[1], hi[1]);
                            } else {
                                let top = hi[1] + 0.5;
                                if p_loc.y > top {
                                    p_loc.y = top;
                                    p_loc.x =
                                        (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * hi[0];
                                } else if p_loc.y < lo[1] {
                                    p_loc.y = lo[1];
                                    p_loc.x =
                                        (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * hi[0];
                                } else if p_loc.x > 0.0 {
                                    p_loc.x = hi[0] + 0.1;
                                } else if p_loc.x < 0.0 {
                                    p_loc.x = lo[0] - 0.1;
                                }
                            }
                            p_loc.z = p_loc.z.clamp(lo[2], hi[2]);
                            let wpos = p_loc.transform_point(&mm);
                            let use_vapor = Self::next_fx_unit(&mut self.bullet_fx_rng) > q;
                            let spin = (Self::next_fx_unit(&mut self.bullet_fx_rng) - 0.5) * 3.0;
                            let ang0 = Self::next_fx_unit(&mut self.bullet_fx_rng)
                                * core::f32::consts::TAU;
                            self.push_vehicle_particle(VehicleParticle {
                                kind: VehicleParticleKind::VehicleFireSmoke,
                                pos: wpos,
                                prev_pos: wpos,
                                vel: v_emit,
                                age: 0.0,
                                prev_age: 0.0,
                                ttl: 1.50,
                                size0: 1.0,
                                size1: 5.0,
                                alpha0: 1.0,
                                alpha1: 0.20,
                                drag: 3.0,
                                swirl_rad: ang0,
                                prev_swirl_rad: ang0,
                                swirl_speed: spin,
                                tint: [1.0, 1.0, 1.0],
                                variant: u8::from(use_vapor),
                            });
                            if strength > 0.7 {
                                self.push_vehicle_particle(VehicleParticle {
                                    kind: VehicleParticleKind::VehicleFlame,
                                    pos: wpos,
                                    prev_pos: wpos,
                                    vel: Vec3::new(v_emit.x, v_emit.y, v_emit.z * 0.8),
                                    age: 0.0,
                                    prev_age: 0.0,
                                    ttl: 0.75,
                                    size0: 0.5,
                                    size1: 2.5,
                                    alpha0: 0.80,
                                    alpha1: 0.20,
                                    drag: 3.0,
                                    swirl_rad: ang0,
                                    prev_swirl_rad: ang0,
                                    swirl_speed: -spin,
                                    tint: [1.0, 1.0, 1.0],
                                    variant: 0,
                                });
                            }
                        }
                    }
                }
            } else {
                self.active_fire_flash_cars.remove(&car_id);
            }

            // 2. Hard-braking white tire smoke (`net_flags_10164 & 0x18000` -> retail `Car_Effects`
            //    `Effect_NewVapor` / `Effect59d4a0` + `Smoke_Step` + `Worobj_59d760`), wet-road
            //    rain spray (`Fx_CrashBurst` `mvapor03`), and dirt-road dust (`Fx_WheelDust`).
            let brake_smoke = (ls.net_flags_10164 & 0x18000) != 0;
            let dry_asphalt_skid = allow_dry_tire_smoke
                && v.skid_21036.is_finite()
                && v.skid_21032.is_finite()
                && v.skid_21036 > 0.35
                && v.skid_21032 > 0.5
                && v.skid_21032 <= 1.5;
            let wheel_count = usize::try_from(v.wheel_count_10424).unwrap_or(4).min(8);
            let driven = usize::try_from(v.driven_wheels_10428)
                .unwrap_or(wheel_count)
                .min(wheel_count);
            let wheel_r = rec.wheel_radius.clamp(0.35, 0.65);

            // Read-only tractor dust fallback for hitched semitrailers (and max driven dust for
            // non-driven extra axles on 6-wheel trucks and multi-axle trailers).
            let max_own_dust = ls.dust_rumble_10224[..driven]
                .iter()
                .copied()
                .fold(0.0_f32, f32::max);
            let tractor_dust = if v.kind == openkor_world::vehicle::VehicleKind::Trailer {
                v.hitch_partner
                    .and_then(|tid| host.world.core.vehicles.get(tid))
                    .map_or(0.0_f32, |tr| {
                        tr.dust_rumble_10224.iter().copied().fold(0.0_f32, f32::max)
                    })
            } else {
                0.0_f32
            };
            let any_driven_touching = if v.cab.is_some() && ls.in_mode == 1 {
                ls.cab_saved_wheels[..driven]
                    .iter()
                    .any(|sw| sw.touching != 0)
            } else {
                true
            };

            for wi in 0..wheel_count {
                let (mount, touching, contact_pos) = if wi < driven {
                    let m = rec.wheel_mounts_424[wi];
                    if v.cab.is_some() && ls.in_mode == 1 {
                        let sw = ls.cab_saved_wheels[wi];
                        (
                            m,
                            sw.touching != 0,
                            Vec3::new(sw.point.x, sw.point.y, sw.point.z),
                        )
                    } else {
                        let wp = Vec3::new(m[0], m[1], m[2] - wheel_r).transform_point(&mm);
                        (m, true, wp)
                    }
                } else {
                    // Extra non-driven axle (`vehicle.rs:2933, 4153-4181`): uses
                    // `spare_wheel_mounts_520[wi - driven]` + projected `sync_wheel_comp_20740[wi]`.
                    let extra_idx = wi - driven;
                    let Some(&m) = rec.spare_wheel_mounts_520.get(extra_idx) else {
                        continue;
                    };
                    let comp = v.sync_wheel_comp_20740[wi];
                    let z_off = if comp.is_finite() && comp.abs() < 4.0 {
                        m[2] - comp - wheel_r
                    } else {
                        m[2] - wheel_r
                    };
                    let wp = Vec3::new(m[0], m[1], z_off).transform_point(&mm);
                    (m, any_driven_touching, wp)
                };
                if !touching {
                    continue;
                }
                let side_sign = if mount[0] < 0.0 { -1.0_f32 } else { 1.0_f32 };

                // 2a. Hard-braking white tire smoke (`Effect59d4a0`, `vehicle.cpp:1582-1595`):
                //     pure untinted white `[1,1,1]`, stationary on road (`vel = 0`), quadratic
                //     bloom `0 -> sc*4` over `1.28 s`, `alpha 1.0 -> 0.2`, cycles `mvapor00..03`.
                if brake_smoke && emit_20hz && wi < 2 && speed >= 0.5 {
                    let sc = if (ls.net_flags_10164 & 0x10000) != 0 {
                        2.0
                    } else {
                        0.5
                    };
                    let ground_pt =
                        Vec3::new(mount[0], mount[1], mount[2] - wheel_r).transform_point(&mm);
                    self.push_vehicle_particle(VehicleParticle {
                        kind: VehicleParticleKind::BrakeSmoke,
                        pos: ground_pt,
                        prev_pos: ground_pt,
                        vel: Vec3::ZERO,
                        age: 0.0,
                        prev_age: 0.0,
                        ttl: 1.28,
                        size0: 0.0,
                        size1: sc * 4.0,
                        alpha0: 1.0,
                        alpha1: 0.2,
                        drag: 0.0,
                        swirl_rad: 0.0,
                        prev_swirl_rad: 0.0,
                        swirl_speed: 0.0,
                        tint: [1.0, 1.0, 1.0],
                        variant: 0,
                    });
                }

                // 2a-bis. Deviation DEV-040: opt-in dry-asphalt wheel-slip tire smoke
                //         (`0.5 < skid_21032 <= 1.5`, `skid_21036 > 0.35`, `wetness < 0.45`),
                //         throttled per wheel (every 3 ticks) and bounded by `MAX_VEHICLE_PARTICLES`.
                if dry_asphalt_skid
                    && !(brake_smoke && wi < 2 && speed >= 0.5)
                    && (self
                        .particle_tick
                        .wrapping_add(car_idx)
                        .wrapping_add(wi as u32))
                    .is_multiple_of(3)
                {
                    let slip_k = ((v.skid_21036 - 0.35) / 0.65).clamp(0.0, 1.0);
                    let ang0 = Self::next_fx_unit(&mut self.bullet_fx_rng) * core::f32::consts::TAU;
                    let smoke_tint = [
                        0.84 * daylight_bright,
                        0.85 * daylight_bright,
                        0.87 * daylight_bright,
                    ];
                    let side_vel = right_axis * (side_sign * 0.25);
                    self.push_vehicle_particle(VehicleParticle {
                        kind: VehicleParticleKind::BrakeSmoke,
                        pos: contact_pos,
                        prev_pos: contact_pos,
                        vel: Vec3::new(side_vel.x, side_vel.y, side_vel.z + 0.35),
                        age: 0.0,
                        prev_age: 0.0,
                        ttl: 0.95,
                        size0: 0.28,
                        size1: 1.6 + 0.8 * slip_k,
                        alpha0: 0.22 + 0.12 * slip_k,
                        alpha1: 0.02,
                        drag: 1.6,
                        swirl_rad: ang0,
                        prev_swirl_rad: ang0,
                        swirl_speed: side_sign * 1.4,
                        tint: smoke_tint,
                        variant: 0,
                    });
                }

                // 2b. Rain wheel spray (`Fx_CrashBurst`: `Effect59c6c0` + `Effect59cea0`,
                //     `mvapor03` only, HSL-brightened pale-gray mist, constant vertex alpha).
                //     Player tractor wheels already emit via `pending_crash_bursts` (`vehicle.rs:5720`),
                //     so only emit here for the hitched trailer and AI traffic within 110 m.
                let is_player_tractor = player_car == Some(car_id);
                if rain_wet
                    && !is_player_tractor
                    && speed >= 5.0
                    && (is_player_or_tr || dist_sq <= 110.0 * 110.0)
                {
                    let emit_spray = if is_player_or_tr {
                        true
                    } else {
                        (self
                            .particle_tick
                            .wrapping_add(car_idx)
                            .wrapping_add(wi as u32))
                        .is_multiple_of(3)
                    };
                    if emit_spray {
                        let spray_dir = (up_axis + right_axis * side_sign).normalized();
                        let base_pos = contact_pos + up_axis * (0.862_069 * wheel_r);
                        let ang0 =
                            Self::next_fx_unit(&mut self.bullet_fx_rng) * core::f32::consts::TAU;
                        let alpha_a = if is_player_or_tr { 0.24 } else { 0.45 };
                        let alpha_b = if is_player_or_tr { 0.20 } else { 0.36 };
                        // Retail `Effect59c6c0`: `0.8 s`, `drag = 15.0`, constant vertex alpha `0.24`.
                        self.push_vehicle_particle(VehicleParticle {
                            kind: VehicleParticleKind::RainSpray,
                            pos: base_pos,
                            prev_pos: base_pos,
                            vel: vel - spray_dir,
                            age: 0.0,
                            prev_age: 0.0,
                            ttl: 0.80,
                            size0: 1.293_103 * wheel_r,
                            size1: 5.172_414 * wheel_r,
                            alpha0: alpha_a,
                            alpha1: alpha_a,
                            drag: 15.0,
                            swirl_rad: ang0,
                            prev_swirl_rad: ang0,
                            swirl_speed: side_sign * 3.8,
                            tint: mist_tint,
                            variant: 3,
                        });
                        // Retail `Effect59cea0`: `0.3 s`, `drag = 0.0` (travels with tire), constant `0.20`.
                        if is_player_or_tr {
                            let p2 = base_pos + spray_dir * 0.15;
                            self.push_vehicle_particle(VehicleParticle {
                                kind: VehicleParticleKind::RainSpray,
                                pos: p2,
                                prev_pos: p2,
                                vel,
                                age: 0.0,
                                prev_age: 0.0,
                                ttl: 0.30,
                                size0: 4.310_345 * wheel_r,
                                size1: 4.310_345 * wheel_r,
                                alpha0: alpha_b,
                                alpha1: alpha_b,
                                drag: 0.0,
                                swirl_rad: ang0 + 1.5,
                                prev_swirl_rad: ang0 + 1.5,
                                swirl_speed: -side_sign * 4.5,
                                tint: mist_tint,
                                variant: 3,
                            });
                        }
                    }
                }

                // 2c. Retail `Fx_WheelDust` (`effects.cpp:2683-2722` + `SmokePuff_Step`
                //     `world_objects.cpp:2355-2411`): 2:1 wide dust clouds (`w = 2*h`: `4..9 m`
                //     growing to `7..15.75 m` over `3.0 s`), including extra axles & hitched trailers.
                let mut dust_lvl = if wi < driven {
                    ls.dust_rumble_10224[wi]
                } else if wi >= 2 && (wi - 2) < driven {
                    ls.dust_rumble_10224[wi - 2].max(max_own_dust * 0.85)
                } else {
                    max_own_dust
                };
                if dust_lvl <= 0.01 && tractor_dust > 0.01 {
                    dust_lvl = tractor_dust * 0.90;
                }
                if dust_allowed
                    && dust_lvl > 0.01
                    && speed >= 1.5
                    && dust_spawn_prob > 0.0
                    && Self::next_fx_unit(&mut self.bullet_fx_rng) < dust_spawn_prob
                {
                    let s2 = dust_lvl.min(1.0) * 0.5 + 1.0;
                    let h0 = (Self::next_fx_unit(&mut self.bullet_fx_rng) * 0.5 + 1.0) * s2 * 2.0;
                    let h1 = (Self::next_fx_unit(&mut self.bullet_fx_rng) * 0.5 + 1.0) * s2 * 3.5;
                    // Retail `Car_Effects` + `Fx_WheelDust` (`vehicle.cpp:1485-1490`,
                    // `effects.cpp:2713-2719`): spawn at ground `contact_pos` with purely outward
                    // sideways velocity (`0.8..0.9 m/s`, zero forward vehicle carry).
                    let side_spd = 0.8 + Self::next_fx_unit(&mut self.bullet_fx_rng) * 0.1;
                    let dust_variant = (Self::next_fx_rng(&mut self.bullet_fx_rng) as usize) % 3;
                    let dust_tint = retail_dust_color_tint(daylight_bright, dust_variant);
                    let dust_swirl_rad =
                        Self::next_fx_unit(&mut self.bullet_fx_rng) * core::f32::consts::TAU;
                    self.push_wheel_dust_particle(
                        VehicleParticle {
                            kind: VehicleParticleKind::WheelDust,
                            pos: contact_pos,
                            prev_pos: contact_pos,
                            vel: right_axis * (side_sign * side_spd),
                            age: 0.0,
                            prev_age: 0.0,
                            ttl: 3.0,
                            size0: h0,
                            size1: h1,
                            alpha0: 1.00,
                            alpha1: 0.20,
                            drag: 0.0,
                            swirl_rad: dust_swirl_rad,
                            prev_swirl_rad: dust_swirl_rad,
                            swirl_speed: side_sign * 0.4,
                            tint: dust_tint,
                            variant: 0,
                        },
                        &mut active_wheel_dust,
                    );
                }
            }
        }
    }

    /// Renders 3D sparks, helicopter gunfire tracers, ground bullet dust, and vehicle particles
    /// (exhaust smoke, rain wheel spray, braking white tire smoke, dirt-road wheel dust) into
    /// `emit_ctx` (shared by main world pass and every mirror sub-viewport).
    #[allow(clippy::too_many_arguments)]
    pub(in crate::live_game) fn render_fx_overlay(
        &mut self,
        engine: &mut RenderEngine,
        host: &NativeWorldHost,
        common_clu: ClusterId,
        emit_ctx: &WorldEmitterCamera<'_>,
        vfs: &dyn Vfs,
        skip_near_exhaust: bool,
        eff_alpha: f32,
    ) -> Result<usize, RenderError> {
        let interp_t = eff_alpha.clamp(0.0, 1.0);
        self.scratch_fx_lines.clear();
        let append_sparks =
            |pool: &SparksPool, segs: &mut Vec<SparkLineSegment>, out: &mut Vec<Vertex3D>| {
                pool.export_line_segments(segs);
                for seg in segs.iter() {
                    out.push(Vertex3D::from_d3d_argb(
                        [seg.x0, seg.y0, seg.z0],
                        [0.0, 0.0, 1.0],
                        seg.c0,
                        [0.0, 0.0],
                        [0.0, 0.0],
                    ));
                    out.push(Vertex3D::from_d3d_argb(
                        [seg.x1, seg.y1, seg.z1],
                        [0.0, 0.0, 1.0],
                        seg.c1,
                        [0.0, 0.0],
                        [0.0, 0.0],
                    ));
                }
            };
        append_sparks(
            &host.world.sparks,
            &mut self.scratch_spark_segs,
            &mut self.scratch_fx_lines,
        );
        append_sparks(
            &self.bullet_sparks,
            &mut self.scratch_spark_segs,
            &mut self.scratch_fx_lines,
        );

        if self.scratch_fx_lines.len() < 2
            && self.bullet_dust.is_empty()
            && self.mine_explosions.is_empty()
            && self.skidmark_quads.is_empty()
            && self.debris_chunks.is_empty()
            && self.spray_drops.is_empty()
            && self.vehicle_particles.is_empty()
        {
            return Ok(0);
        }

        let mut batches = 0usize;
        let cam_pos = emit_ctx.camera_world_pos;
        let root_view = PortalViewState::from_camera(emit_ctx.camera);
        let dev_vp = root_view.to_device_viewport(&root_view, emit_ctx.params.win_rect);
        let (view_4x4, _) = build_d3d_camera_matrices(
            &emit_ctx.camera.view_mat,
            &emit_ctx.camera.proj_mat,
            emit_ctx.camera.near_z,
            None,
        );
        let pal = self.assets.palette_for_cluster(common_clu);
        let fog_amb = compile_fog_ambient(&emit_ctx.fog_scope, &pal);
        // HT2 Z-up view basis: col 0 = right (`m[0,3,6]`), col 2 = up (`m[2,5,8]`),
        // matching `world_emitters.rs:1819-1821`.
        let cam_right = Vec3::new(
            emit_ctx.camera.view_mat.m[0],
            emit_ctx.camera.view_mat.m[3],
            emit_ctx.camera.view_mat.m[6],
        )
        .normalized();
        let cam_up = Vec3::new(
            emit_ctx.camera.view_mat.m[2],
            emit_ctx.camera.view_mat.m[5],
            emit_ctx.camera.view_mat.m[8],
        )
        .normalized();

        if self.scratch_fx_lines.len() >= 2 {
            // Retail `Sparks_Draw` (`effects.cpp:4770-4820`): opaque `"zero"` `LineList` with
            // Z-write and fog enabled (no additive blend).
            let mut line_state = build_named_material_draw_state(
                engine,
                &mut self.assets,
                &host.env.scene.graph,
                common_clu,
                "zero",
                false,
                [1.0, 1.0, 1.0, 1.0],
                CullMode::None,
                &dev_vp,
                view_4x4,
                &fog_amb,
                &[],
                &emit_ctx.params,
                Some(vfs),
            );
            line_state.primitive = PrimitiveType::LineList;
            line_state.z_enable = true;
            line_state.z_write_enable = true;
            line_state.alpha_blend_enable = false;
            line_state.stages[0].color_op = 2; // SELECTARG1 DIFFUSE
            line_state.stages[0].color_arg1 = 0;
            line_state.stages[1].color_op = 1; // DISABLE
            engine.draw_3d(&line_state, &self.scratch_fx_lines, None)?;
            batches += 1;
        }

        let append_flared_bowl_3x3 = |out: &mut Vec<Vertex3D>,
                                      pos: Vec3,
                                      age: f32,
                                      half_w: f32,
                                      bowl_h: f32,
                                      right_xy: Vec3,
                                      fwd_xy: Vec3| {
            let step_ang = core::f32::consts::FRAC_PI_4;
            let frame_idx = ((age / 0.1) as usize).min(8);
            let col_i = (frame_idx % 3) as f32;
            let row_i = (frame_idx / 3) as f32;
            let v_top = row_i / 3.0;
            let v_bot = (row_i + 1.0) / 3.0;
            for strip in 0..4usize {
                let a0 = strip as f32 * step_ang;
                let a1 = (strip + 1) as f32 * step_ang;
                let x0 = -a0.cos() * half_w;
                let f0 = a0.sin() * -0.9 * half_w;
                let x1 = -a1.cos() * half_w;
                let f1 = a1.sin() * -0.9 * half_w;
                let b0 = pos + right_xy * x0 + fwd_xy * f0;
                let b1 = pos + right_xy * x1 + fwd_xy * f1;
                let t0 =
                    pos + right_xy * (x0 * 1.5) + fwd_xy * (f0 * 1.5) + Vec3::new(0.0, 0.0, bowl_h);
                let t1 =
                    pos + right_xy * (x1 * 1.5) + fwd_xy * (f1 * 1.5) + Vec3::new(0.0, 0.0, bowl_h);
                let u0 = (col_i + strip as f32 * 0.25) / 3.0;
                let u1 = (col_i + (strip + 1) as f32 * 0.25) / 3.0;
                for (pt, uv) in [
                    (b0, [u0, v_bot]),
                    (b1, [u1, v_bot]),
                    (t1, [u1, v_top]),
                    (b0, [u0, v_bot]),
                    (t1, [u1, v_top]),
                    (t0, [u0, v_top]),
                ] {
                    out.push(Vertex3D::new(
                        [pt.x, pt.y, pt.z],
                        [0.0, 0.0, 1.0],
                        [255, 255, 255, 255],
                        uv,
                        [0.0, 0.0],
                    ));
                }
            }
        };

        let bowl_axes = || {
            let vm = &emit_ctx.camera.view_mat.m;
            let cam_fwd = Vec3::new(vm[1], vm[4], vm[7]).normalized();
            let mut fwd_xy = Vec3::new(cam_fwd.x, cam_fwd.y, 0.0);
            if fwd_xy.length() < 1e-4 {
                fwd_xy = Vec3::new(-emit_ctx.camera_yaw.sin(), emit_ctx.camera_yaw.cos(), 0.0);
            } else {
                fwd_xy = fwd_xy.normalized();
            }
            let right_xy = Vec3::new(fwd_xy.y, -fwd_xy.x, 0.0);
            (right_xy, fwd_xy)
        };

        if !self.bullet_dust.is_empty() {
            // Retail `Bullet_Fly` -> `Explosion_Construct(..., 0.5, "bulletDust", ..., 3, 0.1)`:
            // 4-strip semicircular flared bowl with binary color-key cutout (`ttx 1`).
            let (right_xy, fwd_xy) = bowl_axes();
            self.scratch_dust_quads.clear();
            for puff in &self.bullet_dust {
                append_flared_bowl_3x3(
                    &mut self.scratch_dust_quads,
                    puff.pos,
                    puff.age,
                    puff.size * 0.5,
                    puff.size * 1.5,
                    right_xy,
                    fwd_xy,
                );
            }
            if self.scratch_dust_quads.len() >= 3 {
                let mut st = build_named_material_draw_state(
                    engine,
                    &mut self.assets,
                    &host.env.scene.graph,
                    common_clu,
                    "bulletDust",
                    false,
                    [1.0, 1.0, 1.0, 1.0],
                    CullMode::None,
                    &dev_vp,
                    view_4x4,
                    &fog_amb,
                    &[],
                    &emit_ctx.params,
                    Some(vfs),
                );
                st.stages[0].address_u = TexAddress::Clamp;
                st.stages[0].address_v = TexAddress::Clamp;
                st.color_key_enable = true;
                st.alpha_blend_enable = false;
                st.z_enable = true;
                st.z_write_enable = true;
                engine.draw_3d(&st, &self.scratch_dust_quads, None)?;
                batches += 1;
            }
        }

        let fx_q = EffectsQualityTable::from_settings(self.quality_level, self.detail_level);
        if fx_q.skidmarks && !self.skidmark_quads.is_empty() {
            let cam_pos = emit_ctx.camera_world_pos;
            let max_skid_dist = emit_ctx.camera.far_z.min(250.0);
            let max_skid_dist_sq = max_skid_dist * max_skid_dist;
            for (kind, mat_name) in [(0u8, "trace0"), (1u8, "trace1")] {
                self.scratch_dust_quads.clear();
                for q in &self.skidmark_quads {
                    if q.kind == kind {
                        let p = Vec3::new(q.verts[0].pos[0], q.verts[0].pos[1], q.verts[0].pos[2]);
                        if (p - cam_pos).length_sq() <= max_skid_dist_sq {
                            self.scratch_dust_quads.extend_from_slice(&q.verts);
                        }
                    }
                }
                if self.scratch_dust_quads.len() >= 3 {
                    // Retail `Eff_DrawSprites` draws `trace0`/`trace1` hardware-lit so tire marks
                    // darken naturally at night and illuminate under headlights.
                    let mut st = build_named_material_draw_state(
                        engine,
                        &mut self.assets,
                        &host.env.scene.graph,
                        common_clu,
                        mat_name,
                        true,
                        [0.12, 0.12, 0.12, 0.72],
                        CullMode::None,
                        &dev_vp,
                        view_4x4,
                        &fog_amb,
                        emit_ctx.global_lights,
                        &emit_ctx.params,
                        Some(vfs),
                    );
                    st.alpha_blend_enable = true;
                    st.src_blend = BlendFactor::SrcAlpha;
                    st.dst_blend = BlendFactor::InvSrcAlpha;
                    st.z_enable = true;
                    st.z_write_enable = false;
                    engine.draw_3d(&st, &self.scratch_dust_quads, None)?;
                    batches += 1;
                }
            }
        }

        let world_bright = host
            .env
            .last_weather
            .as_ref()
            .map_or(1.0_f32, |w| w.sky.brightness)
            .clamp(0.15, 1.0);

        if !self.debris_chunks.is_empty() {
            // Retail `Debris_Draw` (`world_objects.cpp:2530-2640`): spinning `crPart1..4` shards
            // tinted by `Fx_Scale75()` (`Weather_GetWorldBrightness() * 0.75`), constant alpha `1.0`.
            let shard_shade = (world_bright * 0.75).clamp(0.12, 0.75);
            let col = [shard_shade, shard_shade, shard_shade, 1.0];
            for (frame_idx, mat_name) in [
                (0u8, "crPart1"),
                (1u8, "crPart2"),
                (2u8, "crPart3"),
                (3u8, "crPart4"),
            ] {
                self.scratch_dust_quads.clear();
                for d in &self.debris_chunks {
                    if d.frame != frame_idx {
                        continue;
                    }
                    let half = d.size * 0.5;
                    let interp_pos = d.prev_pos + (d.pos - d.prev_pos) * interp_t;
                    let interp_spin =
                        d.prev_spin_angle + (d.spin_angle - d.prev_spin_angle) * interp_t;
                    let (sa, ca) = interp_spin.sin_cos();
                    let rx = (cam_right * ca + cam_up * sa) * half;
                    let ry = (cam_up * ca - cam_right * sa) * half;
                    let p00 = interp_pos - rx - ry;
                    let p10 = interp_pos + rx - ry;
                    let p11 = interp_pos + rx + ry;
                    let p01 = interp_pos - rx + ry;
                    for (pt, uv) in [
                        (p00, [0.0, 1.0]),
                        (p10, [1.0, 1.0]),
                        (p11, [1.0, 0.0]),
                        (p00, [0.0, 1.0]),
                        (p11, [1.0, 0.0]),
                        (p01, [0.0, 0.0]),
                    ] {
                        self.scratch_dust_quads.push(Vertex3D::from_f32_color(
                            [pt.x, pt.y, pt.z],
                            [0.0, 0.0, 1.0],
                            col,
                            uv,
                            [0.0, 0.0],
                        ));
                    }
                }
                if self.scratch_dust_quads.len() >= 3 {
                    let mut st = build_named_material_draw_state(
                        engine,
                        &mut self.assets,
                        &host.env.scene.graph,
                        common_clu,
                        mat_name,
                        false,
                        [1.0, 1.0, 1.0, 1.0],
                        CullMode::None,
                        &dev_vp,
                        view_4x4,
                        &fog_amb,
                        &[],
                        &emit_ctx.params,
                        Some(vfs),
                    );
                    st.stages[0].address_u = TexAddress::Clamp;
                    st.stages[0].address_v = TexAddress::Clamp;
                    st.alpha_blend_enable = true;
                    st.src_blend = BlendFactor::SrcAlpha;
                    st.dst_blend = BlendFactor::InvSrcAlpha;
                    st.z_enable = true;
                    st.z_write_enable = false;
                    engine.draw_3d(&st, &self.scratch_dust_quads, None)?;
                    batches += 1;
                }
            }
        }

        // Retail `Med_5ce990` (`media.cpp:1840-1846`): wheel gravel/grass/sand spray renders as
        // opaque `"zero"` 1-pixel particles at retail 800x600 (`half = dist * 0.75 / 600 = 0.00125 * dist`
        // so HiDPI displays match the exact angular size of a 1px retail `PointList` speck).
        if !self.spray_drops.is_empty() {
            // Retail `g_67fa60` stays `1.0` in daylight and darkens smoothly at dusk/night.
            let day_shade = (0.55 + 0.45 * world_bright).clamp(0.30, 1.0);
            let cam_pos = emit_ctx.camera_world_pos;
            self.scratch_dust_quads.clear();
            self.scratch_dust_quads.reserve(self.spray_drops.len() * 6);
            for sp in &self.spray_drops {
                let interp_pos = sp.prev_pos + (sp.pos - sp.prev_pos) * interp_t;
                let dist = (interp_pos - cam_pos).length() as f32;
                let half = (dist * 0.00125).clamp(0.007, 0.028);
                let r = cam_right * half;
                let u = cam_up * half;
                let p00 = interp_pos - r - u;
                let p10 = interp_pos + r - u;
                let p11 = interp_pos + r + u;
                let p01 = interp_pos - r + u;
                let col = [
                    sp.color[0] * day_shade,
                    sp.color[1] * day_shade,
                    sp.color[2] * day_shade,
                    1.0,
                ];
                for pt in [p00, p10, p11, p00, p11, p01] {
                    self.scratch_dust_quads.push(Vertex3D::from_f32_color(
                        [pt.x, pt.y, pt.z],
                        [0.0, 0.0, 1.0],
                        col,
                        [0.0, 0.0],
                        [0.0, 0.0],
                    ));
                }
            }
            let mut st = build_named_material_draw_state(
                engine,
                &mut self.assets,
                &host.env.scene.graph,
                common_clu,
                "zero",
                false,
                [1.0, 1.0, 1.0, 1.0],
                CullMode::None,
                &dev_vp,
                view_4x4,
                &fog_amb,
                &[],
                &emit_ctx.params,
                Some(vfs),
            );
            st.alpha_blend_enable = false;
            st.z_enable = true;
            st.z_write_enable = true;
            st.stages[0].color_op = 2; // SELECTARG1 DIFFUSE
            st.stages[0].color_arg1 = 0;
            st.stages[1].color_op = 1; // DISABLE
            engine.draw_3d(&st, &self.scratch_dust_quads, None)?;
            batches += 1;
        }

        if !self.mine_explosions.is_empty() {
            // Retail `Mine_ExplodeVisual` -> `SkyEffect_Construct` (`weather.cpp:1332-1396`):
            // 4-strip semicircular flared bowl using `"mineExplose"` (`m_expl.txr`, 3x3 sheet,
            // `0.1 s/frame`, `0.9 s` total) with binary color-key cutout (`ttx 1`).
            let (right_xy, fwd_xy) = bowl_axes();
            self.scratch_dust_quads.clear();
            for ex in &self.mine_explosions {
                append_flared_bowl_3x3(
                    &mut self.scratch_dust_quads,
                    ex.pos,
                    ex.age,
                    1.0,
                    3.0,
                    right_xy,
                    fwd_xy,
                );
            }
            if self.scratch_dust_quads.len() >= 3 {
                let mut st = build_named_material_draw_state(
                    engine,
                    &mut self.assets,
                    &host.env.scene.graph,
                    common_clu,
                    "mineExplose",
                    false,
                    [1.0, 1.0, 1.0, 1.0],
                    CullMode::None,
                    &dev_vp,
                    view_4x4,
                    &fog_amb,
                    &[],
                    &emit_ctx.params,
                    Some(vfs),
                );
                st.stages[0].address_u = TexAddress::Clamp;
                st.stages[0].address_v = TexAddress::Clamp;
                st.color_key_enable = true;
                st.alpha_blend_enable = false;
                st.z_enable = true;
                st.z_write_enable = true;
                engine.draw_3d(&st, &self.scratch_dust_quads, None)?;
                batches += 1;
            }
        }

        if !self.vehicle_particles.is_empty() {
            for bucket in &mut self.scratch_particle_buckets {
                bucket.clear();
            }
            let vm = &emit_ctx.camera.view_mat.m;
            let far_z = emit_ctx.camera.far_z as f32;
            for p in &self.vehicle_particles {
                match p.kind {
                    VehicleParticleKind::WheelDust if !fx_q.wheel_dust => continue,
                    VehicleParticleKind::ExhaustSmoke
                    | VehicleParticleKind::BrakeSmoke
                    | VehicleParticleKind::RainSpray
                        if !fx_q.vapor_smoke =>
                    {
                        continue;
                    }
                    _ => {}
                }
                // Retail `Sprite_DrawStrip` (`renderer.cpp:5690-5693`): skip sprites behind or
                // within `1.0 m` of the active camera (including `near_z = 0.20` cab mirrors).
                let interp_pos = p.prev_pos + (p.pos - p.prev_pos) * interp_t;
                let interp_age = p.prev_age + (p.age - p.prev_age) * interp_t;
                let interp_swirl = p.prev_swirl_rad + (p.swirl_rad - p.prev_swirl_rad) * interp_t;
                let depth =
                    interp_pos.x * vm[1] + interp_pos.y * vm[4] + interp_pos.z * vm[7] + vm[10];
                if !(depth > 1.0 && depth < far_z) {
                    continue;
                }
                let t = (interp_age / p.ttl.max(1e-3)).clamp(0.0, 1.0);
                let slot = match p.kind {
                    VehicleParticleKind::ExhaustSmoke => ((t * 4.0).floor() as usize).min(3),
                    VehicleParticleKind::RainSpray => 4 + 3,
                    VehicleParticleKind::BrakeSmoke => 4 + ((t * 4.0).floor() as usize).min(3),
                    VehicleParticleKind::WheelDust => 8 + ((t * 4.0).floor() as usize).min(3),
                    VehicleParticleKind::VehicleFireSmoke => {
                        let base = if p.variant != 0 { 4 } else { 0 };
                        base + ((t * 4.0).floor() as usize).min(3)
                    }
                    VehicleParticleKind::VehicleFlame => 12 + ((t * 3.0).floor() as usize).min(2),
                };
                if skip_near_exhaust
                    && p.kind == VehicleParticleKind::ExhaustSmoke
                    && (interp_pos - cam_pos).length_sq() < 1.2 * 1.2
                {
                    continue;
                }
                let fade_in = match p.kind {
                    VehicleParticleKind::WheelDust => wheel_dust_alpha_scale(interp_age, depth),
                    VehicleParticleKind::VehicleFireSmoke | VehicleParticleKind::VehicleFlame => {
                        (t / 0.08).min(1.0)
                    }
                    _ => 1.0,
                };
                let a = (p.alpha0 + (p.alpha1 - p.alpha0) * t) * fade_in;
                if a < 0.01 {
                    continue;
                }
                let size_t = if p.kind == VehicleParticleKind::BrakeSmoke {
                    let rem = 1.0 - t;
                    1.0 - rem * rem
                } else {
                    t
                };
                let half_h = (p.size0 + (p.size1 - p.size0) * size_t) * 0.5;
                let half_w = if p.kind == VehicleParticleKind::WheelDust {
                    half_h * 2.0
                } else {
                    half_h
                };
                let col = [p.tint[0], p.tint[1], p.tint[2], a];
                let r = cam_right * half_w;
                let u = cam_up * half_h;
                let p00 = interp_pos - r - u;
                let p10 = interp_pos + r - u;
                let p11 = interp_pos + r + u;
                let p01 = interp_pos - r + u;
                // Retail `SmokePuff_Step` keeps `dust_00..03` upright (their mass sits in the
                // lower half of the texture); only swirling smoke/spray rotates UVs.
                let (ca, sa) =
                    if p.kind != VehicleParticleKind::WheelDust && interp_swirl.abs() > 1e-4 {
                        (interp_swirl.cos(), interp_swirl.sin())
                    } else {
                        (1.0, 0.0)
                    };
                let rot_uv = |ux: f32, uy: f32| -> [f32; 2] {
                    let dx = ux - 0.5;
                    let dy = uy - 0.5;
                    [0.5 + dx * ca - dy * sa, 0.5 + dx * sa + dy * ca]
                };
                let uv00 = rot_uv(0.0, 1.0);
                let uv10 = rot_uv(1.0, 1.0);
                let uv11 = rot_uv(1.0, 0.0);
                let uv01 = rot_uv(0.0, 0.0);
                let bucket = &mut self.scratch_particle_buckets[slot];
                for (pt, uv) in [
                    (p00, uv00),
                    (p10, uv10),
                    (p11, uv11),
                    (p00, uv00),
                    (p11, uv11),
                    (p01, uv01),
                ] {
                    bucket.push(Vertex3D::from_f32_color(
                        [pt.x, pt.y, pt.z],
                        [0.0, 0.0, 1.0],
                        col,
                        uv,
                        [0.0, 0.0],
                    ));
                }
            }
            for (mat_idx, &mat_name) in VEHICLE_PARTICLE_MATERIALS.iter().enumerate() {
                if self.scratch_particle_buckets[mat_idx].len() < 3 {
                    continue;
                }
                let mut st = build_named_material_draw_state(
                    engine,
                    &mut self.assets,
                    &host.env.scene.graph,
                    common_clu,
                    mat_name,
                    false,
                    [1.0, 1.0, 1.0, 1.0],
                    CullMode::None,
                    &dev_vp,
                    view_4x4,
                    &fog_amb,
                    &[],
                    &emit_ctx.params,
                    Some(vfs),
                );
                st.stages[0].address_u = TexAddress::Clamp;
                st.stages[0].address_v = TexAddress::Clamp;
                st.alpha_blend_enable = true;
                st.src_blend = BlendFactor::SrcAlpha;
                st.dst_blend = BlendFactor::InvSrcAlpha;
                st.z_enable = true;
                st.z_write_enable = false;
                st.semantic_material.flags |= openkor_render::SurfaceFlags::SRGB_ALPHA_BLEND;
                engine.draw_3d(&st, &self.scratch_particle_buckets[mat_idx], None)?;
                batches += 1;
            }
        }
        Ok(batches)
    }
}
