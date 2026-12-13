//! Pure-Rust headless particle/sprite effect pool (`WobEffect` kinematics),
//! 50-slot vehicle headlight/glow frustum cones (`VehGlowManager` / `VehGlowRec`),
//! and periodic switch-frame animators (`Wob5a3e00`).
//!
//! Strictly Layer 2 headless (`#![forbid(unsafe_code)]`, zero global state,
//! zero GPU/palette/UI dependencies). Effect quads live in a recycled slot pool
//! so particle churn never grows [`SceneGraph`] unboundedly.

use openkor_math::{Mat3x4, Plane, Vec3};

use crate::graph::SceneGraph;
use crate::ids::NodeId;

// Exact retail IEEE-754 constants from `src/truck/world_objects.cpp`.
const PI_F: f32 = f32::from_bits(0x4049_0fda);
const CORNER_58: f32 = (PI_F as f64 * 1.25) as f32; // g_worobj6f6a58 (5*pi/4)
const CORNER_5C: f32 = (PI_F as f64 * 1.75) as f32; // g_worobj6f6a5c (7*pi/4)
const CORNER_60: f32 = (PI_F as f64 * 0.25) as f32; // g_worobj6f6a60 (pi/4)
const CORNER_54: f32 = (PI_F as f64 * 0.75) as f32; // g_worobj6f6a54 (3*pi/4)

const SWIRL_BASE: [f32; 4] = [CORNER_58, CORNER_5C, CORNER_60, CORNER_54];
const FLAKE_BASE: [f32; 4] = [CORNER_58, CORNER_60, CORNER_54, CORNER_5C];

const FADE_MAX: f32 = f32::from_bits(0x3f4c_cccd); // 0.8f (`g_64c25c`)
const FADE_SOFT_SCALE: f32 = f32::from_bits(0x3f19_999a); // 0.6f (`g_effectFadeScale`)
const FADE_SOFT_BASE: f32 = f32::from_bits(0x3e4c_cccd); // 0.2f (`g_effectFadeBase`)
const FADE_TINTED_ALPHA: f32 = f32::from_bits(1_063_004_406u32); // ~0.86f

const LEAF_WIND_A: f32 = f32::from_bits(0x3e57_0a3d); // 0.21f (`g_lw650c80`)
const LEAF_WIND_B: f32 = f32::from_bits(0x3e4c_cccd); // 0.20f (`g_lw64c260`)
const BLOW_WIND: f32 = f32::from_bits(0x3d4c_cccd); // 0.05f (`g_bp64c748`)
const DRIFT_WIND: f32 = f32::from_bits(0x3c23_d70a); // 0.01f (`g_ew64c348`)
const ANCHOR_BRAKE_DIST: f32 = 15.0; // `g_lw64d4e8` / `g_tu64d4e8`

const SMOKE_PUFF_LO: f32 = f32::from_bits(0x3eaa_aaab); // 1/3 (`g_rp64c904`)
const SMOKE_PUFF_HI: f32 = f32::from_bits(0x3f40_0000); // 3/4 (`g_rp64c330`)
const CIRCLE_RADIUS_K: f32 = f32::from_bits(0x3ccc_cccd); // 0.025f (`g_dr64c494`)
const CIRCLE_Z_OFFSET: f32 = 0.25; // `g_dr64c334`
const PIECE_GRAVITY: f32 = f32::from_bits(0x3fe7_ae14); // 1.81f (`g_tr651180`)
const PIECE_TRAIL_STEP: f32 = f32::from_bits(0x3dcc_cccd); // 0.1f (`g_tr650b6c`)
const PIECE_DT_REF: f32 = 0.75; // `g_tr64c330`
const PIECE_DT_SCALE: f32 = f32::from_bits(0x3faa_aaab); // 4/3 (`g_tr65117c`)
const RAND_INV_32767: f32 = f32::from_bits(0x3800_0100); // 1 / 32767

const AXIS_X: Vec3 = Vec3::new(1.0, 0.0, 0.0);
const AXIS_Y: Vec3 = Vec3::new(0.0, 1.0, 0.0);
const AXIS_Z: Vec3 = Vec3::new(0.0, 0.0, 1.0);

/// Handle to an active effect inside [`EffectPool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EffectHandle {
    pub index: u32,
    pub generation: u32,
}

/// Behavioral kinematics variant covering all retail `WobEffect` subclasses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectKind {
    /// Base `MotionTexture` / `Effect_AnimateQuad` (size interpolation + texture frame advance).
    AnimateQuad,
    /// `Effect_MoveQuad` (linear velocity + quad animation).
    MoveQuad,
    /// `LeafA_Step` (`LeafWind_Step` with wind factor `0.21` + UV swirl).
    LeafA,
    /// `LeafB_Step` (`LeafWind_Step` with wind factor `0.20` + UV swirl).
    LeafB,
    /// `Leaf_Step` (`Lf_Slow` drag + wind factor `0.21`).
    LeafDrag,
    /// `Puff_BlowStep` (anchor brake > 15, spiral spin around velocity, wind `0.05`, UV swirl).
    PuffBlow,
    /// `Sprite_Drift` (linear drag; rises `+0.5` Z when XY velocity reaches 0).
    SpriteDrift,
    /// `Swirl_Step` / `Swirl_Step2` (drag + quadratic UV rotation).
    Swirl,
    /// `Smoke_Step` (rises at `frame_idx >= 14`, random XY drift at `frame_idx > 10`, quadratic size).
    Smoke,
    /// `SmokePuff_Step` (`Spark_Construct2` spark-counted rising smoke puff with `g_6f6a70` duration override).
    SmokePuff,
    /// `WObj_Flake_Step` (ballistic gravity along Z + linear UV spin).
    Flake,
    /// `Puff_CircleStep` (drag -> expires on stop, circular oscillation around velocity, UV spin).
    PuffCircle,
    /// `Puff_DriftStep` (lateral acceleration, wind-speed cap, height floor, UV swirl).
    PuffDrift,
    /// `Piece_Step` (ballistic `1.81` gravity, UV spin, sub-trail spawn descriptors, floor expiry).
    BallisticPiece,
    /// `Effect_DriftStep` (velocity + `0.01` wind + quad animation; used by `Spark_Construct` splashes).
    SplashDrift,
}

/// Fade opacity mode matching `Effect_DrawFade`, `Effect_DrawSoftFade`, `Effect_DrawTinted`, and `Effect_Draw`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EffectFadeMode {
    #[default]
    Opaque,
    /// `Effect_DrawFade`: `min(0.8, (1 - (dur - elapsed)/dur) * 0.8)`.
    Fade,
    /// `Effect_DrawSoftFade`: `min(0.8, (1 - (dur - elapsed)/dur) * 0.6 + 0.2)`.
    SoftFade,
    /// `Effect_DrawTinted`: fixed `~0.86f` opacity with palette tint index.
    Tinted,
}

/// Billboard quad extents and UV corners (`SpriteOutline`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectQuad {
    pub x: [f32; 4],
    pub z: [f32; 4],
    pub u: [f32; 4],
    pub v: [f32; 4],
    pub alpha: f32,
}

impl Default for EffectQuad {
    fn default() -> Self {
        Self {
            x: [-0.5, 0.5, 0.5, -0.5],
            z: [-0.5, -0.5, 0.5, 0.5],
            u: [0.0, 1.0, 1.0, 0.0],
            v: [1.0, 1.0, 0.0, 0.0],
            alpha: 1.0,
        }
    }
}

/// Sub-trail puff spawn request emitted by [`EffectKind::BallisticPiece`] (`Piece_Step`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrailSpawnDesc {
    pub pos: Vec3,
    pub vel: Vec3,
    pub size: f32,
    pub duration: f32,
}

/// Single headless particle/sprite effect instance (`WobEffect`).
#[derive(Debug, Clone, PartialEq)]
pub struct EffectInstance {
    pub kind: EffectKind,
    pub fade_mode: EffectFadeMode,
    pub pos: Vec3,
    pub sphere_pos: Vec3,
    pub anchor: Vec3,
    pub vel: Vec3,
    pub spin_vec: Vec3,
    pub quad: EffectQuad,
    /// Total lifetime (`duration`), elapsed age (`elapsed`), and frame period (`frame_period`).
    pub duration: f32,
    pub elapsed: f32,
    pub frame_period: f32,
    pub frame_idx: u32,
    pub frame_count: u32,
    pub step_count: u32,
    /// Bit 0 (`1`): one-shot (expires when `elapsed >= duration`); cleared = looping.
    pub flags: u32,
    /// Start/end width (`f132`/`f136`) and start/end height (`f140`/`f144`).
    pub start_width: f32,
    pub end_width: f32,
    pub start_height: f32,
    pub end_height: f32,
    /// Scalar kinematic parameters: drag (`f172`/`f188`), gravity (`f176`), lateral force,
    /// UV angle & angular velocity, UV circle radii, circle orbit phase/rate, floor Z.
    pub drag: f32,
    pub gravity: f32,
    pub lateral_accel: f32,
    pub uv_angle: f32,
    pub uv_spin_rate: f32,
    pub uv_radius_u: f32,
    pub uv_radius_v: f32,
    pub spin_rate: f32,
    pub spin_growth: f32,
    pub orbit_rate: f32,
    pub orbit_angle: f32,
    pub floor_z: f32,
    pub emit_trail: bool,
    pub smoke_drift_init: bool,
    pub alive: bool,
}

impl Default for EffectInstance {
    fn default() -> Self {
        Self {
            kind: EffectKind::AnimateQuad,
            fade_mode: EffectFadeMode::Opaque,
            pos: Vec3::ZERO,
            sphere_pos: Vec3::ZERO,
            anchor: Vec3::ZERO,
            vel: Vec3::ZERO,
            spin_vec: Vec3::ZERO,
            quad: EffectQuad::default(),
            duration: 1.0,
            elapsed: 0.0,
            frame_period: 0.05,
            frame_idx: 0,
            frame_count: 1,
            step_count: 0,
            flags: 1,
            start_width: 1.0,
            end_width: 1.0,
            start_height: 1.0,
            end_height: 1.0,
            drag: 0.0,
            gravity: -9.81,
            lateral_accel: 0.0,
            uv_angle: 0.0,
            uv_spin_rate: 0.0,
            uv_radius_u: 0.5,
            uv_radius_v: 0.5,
            spin_rate: 0.0,
            spin_growth: 0.0,
            orbit_rate: 0.0,
            orbit_angle: 0.0,
            floor_z: -1e9,
            emit_trail: false,
            smoke_drift_init: false,
            alive: true,
        }
    }
}

impl EffectInstance {
    /// Computes retail fade opacity (`Effect_DrawFade`, `Effect_DrawSoftFade`, `Effect_DrawTinted`).
    #[must_use]
    pub fn compute_opacity(&self) -> f32 {
        let ratio = if self.duration > 0.0 {
            1.0 - (f64::from(self.duration) - f64::from(self.elapsed)) / f64::from(self.duration)
        } else {
            1.0
        };
        match self.fade_mode {
            EffectFadeMode::Opaque => 1.0,
            EffectFadeMode::Fade => {
                let op = (ratio * f64::from(FADE_MAX)).min(f64::from(FADE_MAX));
                op as f32
            }
            EffectFadeMode::SoftFade => {
                let op = (ratio * f64::from(FADE_SOFT_SCALE) + f64::from(FADE_SOFT_BASE))
                    .min(f64::from(FADE_MAX));
                op as f32
            }
            EffectFadeMode::Tinted => FADE_TINTED_ALPHA,
        }
    }

    /// Advances texture animation frame and lifetime (`SceneTexture_Advance`).
    /// Returns `true` if the effect expired and should be removed.
    fn advance_texture(&mut self, dt: f64) -> bool {
        self.step_count = self.step_count.saturating_add(1);
        self.elapsed = (f64::from(self.elapsed) + dt) as f32;
        if (self.flags & 1) != 0 {
            if self.elapsed >= self.duration {
                self.alive = false;
                return true;
            }
            if self.frame_period > 0.0 && self.frame_count > 0 {
                let idx = (f64::from(self.elapsed) / f64::from(self.frame_period)) as u32;
                self.frame_idx = idx.min(self.frame_count - 1);
            }
        } else if self.frame_period > 0.0 && self.frame_count > 0 {
            let idx = (f64::from(self.elapsed) / f64::from(self.frame_period)) as u32;
            self.frame_idx = idx % self.frame_count;
        }
        false
    }

    /// Retail `Effect_AnimateQuad` (`world_objects.cpp:786-807`).
    fn animate_quad(&mut self, dt: f64) -> bool {
        let t = remaining_life_clamped(self.duration, self.elapsed);
        let rem = 1.0 - t;
        let w = f64::from(self.end_width) * rem + f64::from(self.start_width) * t;
        let h = f64::from(self.end_height) * rem + f64::from(self.start_height) * t;
        let x0 = (w * -0.5) as f32;
        let x1 = (w * 0.5) as f32;
        self.quad.x = [x0, x1, x1, x0];
        let z0 = (h * -0.5) as f32;
        let z1 = (h * 0.5) as f32;
        self.quad.z = [z0, z0, z1, z1];
        self.advance_texture(dt)
    }

    /// Applies linear drag deceleration, zeroing velocity once it would reverse (`Lf_Slow`).
    fn apply_linear_drag(&mut self, dt: f32) -> bool {
        if self.drag == 0.0 {
            return false;
        }
        let n = self.vel.normalized();
        let k = f64::from(self.drag);
        let d = Vec3::new(
            ((-f64::from(n.x) * k) * f64::from(dt)) as f32,
            ((-f64::from(n.y) * k) as f32) * dt,
            ((-f64::from(n.z) * k) as f32) * dt,
        );
        self.vel += d;
        if self.vel.dot(d) > 0.0 {
            self.drag = 0.0;
            self.vel = Vec3::ZERO;
            return true;
        }
        false
    }

    /// Updates quad UV corners on a circle (`Swirl_Step`, `LeafWind_Step`, `Puff_DriftStep`, etc.).
    fn spin_uv_corners(&mut self, unrounded_ang: f64, base: [f32; 4]) {
        self.quad.u[0] =
            ((unrounded_ang + f64::from(base[0])).cos() * f64::from(self.uv_radius_u) + 0.5) as f32;
        for k in 0..4 {
            if k > 0 {
                let ang = f64::from(base[k]) + f64::from(self.uv_angle);
                self.quad.u[k] = (ang.cos() * f64::from(self.uv_radius_u) + 0.5) as f32;
            }
            let ang = f64::from(base[k]) + f64::from(self.uv_angle);
            self.quad.v[k] = (ang.sin() * f64::from(self.uv_radius_v) + 0.5) as f32;
        }
    }
}

fn remaining_life_clamped(duration: f32, elapsed: f32) -> f64 {
    if duration <= 0.0 {
        return 0.0;
    }
    let t = (f64::from(duration) - f64::from(elapsed)) / f64::from(duration);
    if t.is_nan() || t < 0.0 {
        0.0
    } else if t > 1.0 {
        1.0
    } else {
        t
    }
}

/// Output summary produced by [`EffectPool::step_all`].
#[derive(Debug, Default, Clone, PartialEq)]
pub struct EffectStepOutput {
    /// Sub-trail puffs emitted by [`EffectKind::BallisticPiece`] instances.
    pub spawned_trails: Vec<TrailSpawnDesc>,
    /// Number of effects that expired during this step.
    pub expired_count: usize,
}

struct PoolSlot {
    generation: u32,
    item: Option<EffectInstance>,
}

/// Deterministic recycled arena managing active headless particle effects
/// (unifies the 17 retail `WobObjPool` arenas).
#[derive(Default)]
pub struct EffectPool {
    slots: Vec<PoolSlot>,
    free_list: Vec<u32>,
    active_count: usize,
    /// Retail `g_sparkCount6f6a6c` counter tracked on `Spark_Construct2` (`SmokePuff`) create/destroy.
    spark_count: u32,
}

impl EffectPool {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn active_count(&self) -> usize {
        self.active_count
    }

    /// Retail `g_sparkCount6f6a6c`: count of live `SmokePuff` (`Spark_Construct2`) instances.
    #[must_use]
    pub fn spark_count(&self) -> u32 {
        self.spark_count
    }

    /// Spawns a new effect into the recycled arena and returns its generational handle.
    pub fn spawn(&mut self, mut instance: EffectInstance) -> EffectHandle {
        instance.alive = true;
        if instance.kind == EffectKind::SmokePuff {
            self.spark_count = self.spark_count.saturating_add(1);
        }
        self.active_count += 1;
        if let Some(idx) = self.free_list.pop() {
            let slot = &mut self.slots[idx as usize];
            slot.item = Some(instance);
            EffectHandle {
                index: idx,
                generation: slot.generation,
            }
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(PoolSlot {
                generation: 1,
                item: Some(instance),
            });
            EffectHandle {
                index: idx,
                generation: 1,
            }
        }
    }

    #[must_use]
    pub fn get(&self, handle: EffectHandle) -> Option<&EffectInstance> {
        let slot = self.slots.get(handle.index as usize)?;
        if slot.generation == handle.generation {
            slot.item.as_ref()
        } else {
            None
        }
    }

    pub fn get_mut(&mut self, handle: EffectHandle) -> Option<&mut EffectInstance> {
        let slot = self.slots.get_mut(handle.index as usize)?;
        if slot.generation == handle.generation {
            slot.item.as_mut()
        } else {
            None
        }
    }

    /// Removes a specific live effect by handle.
    pub fn remove(&mut self, handle: EffectHandle) -> bool {
        let Some(slot) = self.slots.get_mut(handle.index as usize) else {
            return false;
        };
        if slot.generation != handle.generation {
            return false;
        }
        let Some(old) = slot.item.take() else {
            return false;
        };
        if old.kind == EffectKind::SmokePuff {
            self.spark_count = self.spark_count.saturating_sub(1);
        }
        self.active_count -= 1;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free_list.push(handle.index);
        true
    }

    /// Clears all active effects.
    pub fn clear(&mut self) {
        self.slots.clear();
        self.free_list.clear();
        self.active_count = 0;
        self.spark_count = 0;
    }

    /// Iterates live effects in deterministic slot-index order.
    pub fn iter(&self) -> impl Iterator<Item = (EffectHandle, &EffectInstance)> {
        self.slots.iter().enumerate().filter_map(|(i, slot)| {
            slot.item.as_ref().map(|item| {
                (
                    EffectHandle {
                        index: i as u32,
                        generation: slot.generation,
                    },
                    item,
                )
            })
        })
    }

    /// Advances all live effects deterministically by `dt` seconds.
    ///
    /// - `wind_level`: `Some(level)` when world weather is active (`Weather_GetWorldLampLevel`),
    ///   acting along retail wind axis `AXIS_Y`.
    /// - `smoke_puff_duration`: optional global duration override (`g_6f6a70`) applied to
    ///   [`EffectKind::SmokePuff`] instances when `Some`.
    /// - `rng`: deterministic 15-bit `rand()` generator (`0..=32767`).
    pub fn step_all<F>(
        &mut self,
        dt: f64,
        wind_level: Option<f64>,
        smoke_puff_duration: Option<f32>,
        mut rng: F,
    ) -> EffectStepOutput
    where
        F: FnMut() -> i32,
    {
        let mut out = EffectStepOutput::default();
        for idx in 0..self.slots.len() {
            let Some(eff) = self.slots[idx].item.as_mut() else {
                continue;
            };
            let expired = step_single_effect(
                eff,
                dt,
                wind_level,
                smoke_puff_duration,
                &mut rng,
                &mut out.spawned_trails,
            );
            if expired || !eff.alive {
                let is_smoke_puff = eff.kind == EffectKind::SmokePuff;
                self.slots[idx].item = None;
                self.slots[idx].generation = self.slots[idx].generation.wrapping_add(1).max(1);
                self.free_list.push(idx as u32);
                self.active_count -= 1;
                if is_smoke_puff {
                    self.spark_count = self.spark_count.saturating_sub(1);
                }
                out.expired_count += 1;
            } else {
                eff.quad.alpha = eff.compute_opacity();
            }
        }
        out
    }
}

fn step_single_effect<F>(
    eff: &mut EffectInstance,
    dt: f64,
    wind_level: Option<f64>,
    smoke_puff_duration: Option<f32>,
    rng: &mut F,
    trails: &mut Vec<TrailSpawnDesc>,
) -> bool
where
    F: FnMut() -> i32,
{
    let dt32 = dt as f32;
    match eff.kind {
        EffectKind::AnimateQuad => eff.animate_quad(dt),
        EffectKind::MoveQuad => {
            let dx = (dt * f64::from(eff.vel.x)) as f32;
            let dy = (dt * f64::from(eff.vel.y)) as f32;
            let dz = dt * f64::from(eff.vel.z);
            eff.pos.x = (f64::from(dx) + f64::from(eff.pos.x)) as f32;
            eff.pos.y = (f64::from(dy) + f64::from(eff.pos.y)) as f32;
            eff.pos.z = (dz + f64::from(eff.pos.z)) as f32;
            eff.sphere_pos = eff.pos;
            eff.animate_quad(dt)
        }
        EffectKind::LeafA => step_leaf_wind(eff, dt, wind_level, LEAF_WIND_A),
        EffectKind::LeafB => step_leaf_wind(eff, dt, wind_level, LEAF_WIND_B),
        EffectKind::LeafDrag => {
            eff.apply_linear_drag(dt32);
            apply_velocity_with_wind(eff, dt, wind_level, LEAF_WIND_A);
            eff.sphere_pos = eff.pos;
            eff.animate_quad(dt)
        }
        EffectKind::PuffBlow => {
            if eff.step_count == 0 {
                return eff.animate_quad(dt);
            }
            if (eff.anchor - eff.pos).length() > f64::from(ANCHOR_BRAKE_DIST) {
                eff.drag = 20.0;
            }
            eff.apply_linear_drag(dt32);
            let rot = Mat3x4::look_at(
                Vec3::ZERO,
                eff.vel,
                (f64::from(dt32) * f64::from(eff.spin_rate)) as f32,
            );
            eff.spin_vec = eff.spin_vec.transform_point(&rot);
            eff.spin_vec = eff
                .spin_vec
                .scale((f64::from(dt32) * f64::from(eff.spin_growth) + 1.0) as f32);
            eff.pos += eff.spin_vec;
            apply_velocity_with_wind(eff, dt, wind_level, BLOW_WIND);
            eff.sphere_pos = eff.pos;
            let expired = eff.animate_quad(dt);
            let f = remaining_life_clamped(eff.duration, eff.elapsed);
            let ang = f64::from(eff.uv_spin_rate) * f * f * dt + f64::from(eff.uv_angle);
            eff.uv_angle = ang as f32;
            eff.spin_uv_corners(ang, SWIRL_BASE);
            expired
        }
        EffectKind::SpriteDrift => {
            eff.apply_linear_drag(dt32);
            if eff.vel.x == 0.0 && eff.vel.y == 0.0 {
                eff.vel.z = 0.5;
            }
            let dx = (dt * f64::from(eff.vel.x)) as f32;
            let dy = (dt * f64::from(eff.vel.y)) as f32;
            let dz = dt * f64::from(eff.vel.z);
            eff.pos.x += dx;
            eff.pos.y += dy;
            eff.pos.z = (dz + f64::from(eff.pos.z)) as f32;
            eff.sphere_pos = eff.pos;
            eff.animate_quad(dt)
        }
        EffectKind::Swirl => {
            if eff.step_count == 0 {
                return eff.animate_quad(dt);
            }
            eff.apply_linear_drag(dt32);
            let dx = (dt * f64::from(eff.vel.x)) as f32;
            let dy = (dt * f64::from(eff.vel.y)) as f32;
            let dz = dt * f64::from(eff.vel.z);
            eff.pos.x = (f64::from(dx) + f64::from(eff.pos.x)) as f32;
            eff.pos.y = (f64::from(dy) + f64::from(eff.pos.y)) as f32;
            eff.pos.z = (dz + f64::from(eff.pos.z)) as f32;
            eff.sphere_pos = eff.pos;
            let expired = eff.animate_quad(dt);
            let f = remaining_life_clamped(eff.duration, eff.elapsed);
            let ang = f64::from(eff.uv_spin_rate) * f * f * dt + f64::from(eff.uv_angle);
            eff.uv_angle = ang as f32;
            eff.spin_uv_corners(ang, SWIRL_BASE);
            expired
        }
        EffectKind::Smoke => {
            if eff.frame_idx >= 14 {
                eff.vel.z = 1.0;
            }
            if eff.frame_idx > 10 && !eff.smoke_drift_init {
                let mut sm_drift = || -> f32 {
                    let a = rng() as f32 * RAND_INV_32767;
                    (rng() as f32 * RAND_INV_32767 - a) * 0.25
                };
                eff.vel.x = sm_drift();
                eff.vel.y = sm_drift();
                eff.smoke_drift_init = true;
            }
            let dx = (dt * f64::from(eff.vel.x)) as f32;
            let dy = (dt * f64::from(eff.vel.y)) as f32;
            let dz = dt * f64::from(eff.vel.z);
            eff.pos.x += dx;
            eff.pos.y += dy;
            eff.pos.z = (dz + f64::from(eff.pos.z)) as f32;
            eff.sphere_pos = eff.pos;
            let t = remaining_life_clamped(eff.duration, eff.elapsed);
            let t2 = t * t;
            let size = f64::from(eff.end_width) * (1.0 - t2) + f64::from(eff.start_width) * t2;
            let w = (size * -0.5) as f32;
            let h = (size * 0.5) as f32;
            eff.quad.x = [w, h, h, w];
            eff.quad.z = [w, w, h, h];
            eff.advance_texture(dt)
        }
        EffectKind::SmokePuff => {
            if let Some(dur) = smoke_puff_duration {
                eff.duration = dur;
            }
            let rot = Mat3x4::look_at(
                Vec3::ZERO,
                eff.vel,
                (f64::from(dt32) * f64::from(eff.spin_rate)) as f32,
            );
            eff.spin_vec = eff.spin_vec.transform_point(&rot);
            eff.spin_vec = eff
                .spin_vec
                .scale((f64::from(dt32) * f64::from(eff.spin_growth) + 1.0) as f32);
            eff.pos += eff.spin_vec;
            apply_velocity_with_wind(eff, dt, wind_level, FADE_SOFT_BASE);
            let f = remaining_life_clamped(eff.duration, eff.elapsed);
            let g = 1.0 - f;
            let sz = (g * f64::from(eff.end_width) + f * f64::from(eff.start_width)) as f32;
            let h = g * f64::from(eff.end_height) + f * f64::from(eff.start_height);
            let lo = h * f64::from(SMOKE_PUFF_LO) + f64::from(eff.anchor.z);
            let hi = (h * f64::from(SMOKE_PUFF_HI) + f64::from(eff.anchor.z)) as f32;
            let mut z = lo.max(f64::from(eff.pos.z));
            if z > f64::from(hi) {
                z = f64::from(hi);
            }
            eff.pos.z = z as f32;
            let x0 = (f64::from(sz) * -0.5) as f32;
            let x1 = (f64::from(sz) * 0.5) as f32;
            let z0 = (h * -0.5) as f32;
            let z1 = (h * 0.5) as f32;
            eff.quad.x = [x0, x1, x1, x0];
            eff.quad.z = [z0, z0, z1, z1];
            eff.sphere_pos = eff.pos;
            eff.advance_texture(dt)
        }
        EffectKind::Flake => {
            let g = f64::from(eff.gravity);
            let bz = (g * dt) * dt;
            eff.pos.x = (dt * f64::from(eff.vel.x) + f64::from(eff.pos.x)) as f32;
            eff.pos.y += (dt * f64::from(eff.vel.y)) as f32;
            eff.pos.z = (bz + f64::from(((dt * f64::from(eff.vel.z)) as f32) + eff.pos.z)) as f32;
            eff.vel.z += (g * dt) as f32;
            eff.sphere_pos = eff.pos;
            let ang = f64::from(eff.uv_spin_rate) * dt + f64::from(eff.uv_angle);
            eff.uv_angle = ang as f32;
            eff.spin_uv_corners(ang, FLAKE_BASE);
            eff.advance_texture(dt)
        }
        EffectKind::PuffCircle => {
            if eff.apply_linear_drag(dt32) {
                eff.duration = 0.0;
            }
            // Retail `Puff_CircleStep` (`world_objects.cpp:3828`): `(+V.y, -V.x, 0) = V x Z`.
            let side = eff.vel.cross(AXIS_Z).normalized();
            let radius = eff.vel.length() * f64::from(CIRCLE_RADIUS_K);
            eff.orbit_angle =
                (f64::from(dt32) * f64::from(eff.orbit_rate) + f64::from(eff.orbit_angle)) as f32;
            let sn = f64::from(eff.orbit_angle).sin() as f32;
            let cs = f64::from(eff.orbit_angle).cos();
            let up = Vec3::new(0.0, 0.0, (radius as f32) * sn);
            let ox = ((f64::from(side.x) * radius) as f32 as f64 * cs) as f32;
            let oy = ((f64::from(side.y) * radius) as f32 as f64 * cs) as f32;
            let oz = (f64::from(side.z) * radius) * cs;
            eff.pos.x =
                (f64::from(dt32) * f64::from(eff.vel.x) + f64::from(eff.pos.x)) as f32 + ox + up.x;
            eff.pos.y = (f64::from(dt32) * f64::from(eff.vel.y)) as f32 + eff.pos.y + oy + up.y;
            eff.pos.z = (oz
                + (f64::from(dt32) * f64::from(eff.vel.z)) as f32 as f64
                + f64::from(eff.pos.z)) as f32
                + up.z;
            let zmin = f64::from(eff.anchor.z) + f64::from(CIRCLE_Z_OFFSET);
            if zmin > f64::from(eff.pos.z) {
                eff.pos.z = zmin as f32;
            }
            eff.sphere_pos = eff.pos;
            let ang = f64::from(eff.uv_spin_rate) * dt + f64::from(eff.uv_angle);
            eff.uv_angle = ang as f32;
            eff.spin_uv_corners(ang, SWIRL_BASE);
            eff.advance_texture(dt)
        }
        EffectKind::PuffDrift => {
            // Retail `Puff_DriftStep` (`world_objects.cpp:3712`): `(+V.y, -V.x, 0) = V x Z`.
            let side = eff.vel.cross(AXIS_Z).normalized();
            if eff.drag != 0.0 {
                let hn = Vec3::new(eff.vel.x, eff.vel.y, 0.0).normalized();
                let k = f64::from(eff.drag);
                let bx = -f64::from(hn.x) * k;
                let by = (-f64::from(hn.y) * k) as f32;
                let d = f64::from(eff.vel.y) * (f64::from(by) * f64::from(dt32))
                    + f64::from(eff.vel.x) * (bx * f64::from(dt32));
                if d > 0.0 {
                    eff.drag = 0.0;
                }
            }
            let f = f64::from(eff.lateral_accel);
            eff.vel.x += ((f64::from(side.x) * f) as f32 as f64 * dt) as f32;
            eff.vel.y += ((f64::from(side.y) * f) as f32 as f64 * dt) as f32;
            eff.vel.z = ((f64::from(side.z) * f) * dt + f64::from(eff.vel.z)) as f32;
            if let Some(wl) = wind_level {
                let speed = eff.vel.length() as f32;
                let wind_mag = wl.abs();
                if wind_mag > 0.0 {
                    let r = f64::from(speed) / wind_mag;
                    if r > 1.0 {
                        let k = f64::from(speed) / r;
                        eff.vel = Vec3::new(
                            (k * f64::from(eff.vel.x)) as f32,
                            (k * f64::from(eff.vel.y)) as f32,
                            (k * f64::from(eff.vel.z)) as f32,
                        );
                    }
                }
            }
            eff.pos.x += (dt * f64::from(eff.vel.x)) as f32;
            eff.pos.y += (dt * f64::from(eff.vel.y)) as f32;
            eff.pos.z = (dt * f64::from(eff.vel.z) + f64::from(eff.pos.z)) as f32;
            eff.sphere_pos = eff.pos;
            let t = remaining_life_clamped(eff.duration, eff.elapsed) as f32;
            let u = 1.0 - f64::from(t);
            let w =
                (u * f64::from(eff.end_width) + f64::from(t) * f64::from(eff.start_width)) as f32;
            let h = u * f64::from(eff.end_height) + f64::from(t) * f64::from(eff.start_height);
            let zz = h * f64::from(SMOKE_PUFF_LO) + f64::from(eff.anchor.z);
            if zz > f64::from(eff.pos.z) {
                eff.pos.z = zz as f32;
            }
            let x0 = (f64::from(w) * -0.5) as f32;
            let x1 = (f64::from(w) * 0.5) as f32;
            let z0 = (h * -0.5) as f32;
            let z1 = (h * 0.5) as f32;
            eff.quad.x = [x0, x1, x1, x0];
            eff.quad.z = [z0, z0, z1, z1];
            let expired = eff.advance_texture(dt);
            let ang = f64::from(t) * f64::from(eff.uv_spin_rate) * f64::from(t) * dt
                + f64::from(eff.uv_angle);
            eff.uv_angle = ang as f32;
            eff.spin_uv_corners(ang, SWIRL_BASE);
            expired
        }
        EffectKind::BallisticPiece => {
            let prev = eff.pos;
            eff.vel.z -= PIECE_GRAVITY * dt32;
            eff.pos.x += (dt * f64::from(eff.vel.x)) as f32;
            eff.pos.y += (dt * f64::from(eff.vel.y)) as f32;
            eff.pos.z = (dt * f64::from(eff.vel.z) + f64::from(eff.pos.z)) as f32;
            eff.uv_angle = (f64::from(eff.uv_spin_rate) * dt + f64::from(eff.uv_angle)) as f32;
            for k in 0..4 {
                let ang = f64::from(SWIRL_BASE[k]) + f64::from(eff.uv_angle);
                eff.quad.u[k] = (ang.cos() * f64::from(eff.uv_radius_u) + 0.5) as f32;
                eff.quad.v[k] = (ang.sin() * f64::from(eff.uv_radius_v) + 0.5) as f32;
            }
            if eff.emit_trail {
                let dv = eff.sphere_pos - eff.pos;
                let len = dv.length() as f32;
                let n = (f64::from(len) / f64::from(PIECE_TRAIL_STEP)).floor() as i32;
                if n > 0 && len > 0.0 {
                    let f = ((f64::from(PIECE_DT_REF) - dt) * f64::from(PIECE_DT_SCALE))
                        .clamp(0.0, 1.0);
                    let big = ((1.0 - f) * 2.0 + f * 0.25) as f32;
                    let delta = eff.pos - prev;
                    let step_v = Vec3::new(
                        (delta.x * PIECE_TRAIL_STEP) / len,
                        (delta.y * PIECE_TRAIL_STEP) / len,
                        (delta.z * PIECE_TRAIL_STEP) / len,
                    );
                    let mut left = n - 1;
                    for i in 0..n {
                        // Retail exact 5-RNG-call sequence: r, t1, b, t2, c (`world_objects.cpp:3181-3192`).
                        let r = (f64::from(rng()) * f64::from(RAND_INV_32767)) as f32;
                        let a = AXIS_Z.scale(r);
                        let t1 = (f64::from(rng()) * f64::from(RAND_INV_32767)) as f32;
                        let b = f64::from(rng()) * f64::from(RAND_INV_32767) - f64::from(t1);
                        let b_vec = AXIS_Y.scale(b as f32);
                        let t2 = (f64::from(rng()) * f64::from(RAND_INV_32767)) as f32;
                        let c = f64::from(rng()) * f64::from(RAND_INV_32767) + f64::from(t2);
                        let c_vec = AXIS_X.scale(c as f32);
                        let vel = a + b_vec + c_vec;
                        let fi = i as f32;
                        let off = step_v.scale(fi);
                        // Guard `n == 1` (`last == 0.0`) against retail `0.0 / 0.0` NaN.
                        let size = if n == 1 {
                            big
                        } else {
                            let last = (n - 1) as f64;
                            (f64::from(left) * f64::from(big) / last + f64::from(fi) * 0.25 / last)
                                as f32
                        };
                        trails.push(TrailSpawnDesc {
                            pos: prev + off,
                            vel,
                            size,
                            duration: 2.0,
                        });
                        left -= 1;
                    }
                }
            }
            eff.sphere_pos = eff.pos;
            if eff.pos.z < eff.floor_z {
                eff.alive = false;
                return true;
            }
            false
        }
        EffectKind::SplashDrift => {
            apply_velocity_with_wind(eff, dt, wind_level, DRIFT_WIND);
            eff.sphere_pos = eff.pos;
            eff.animate_quad(dt)
        }
    }
}

fn step_leaf_wind(
    eff: &mut EffectInstance,
    dt: f64,
    wind_level: Option<f64>,
    wind_factor: f32,
) -> bool {
    if (eff.anchor - eff.pos).length() > f64::from(ANCHOR_BRAKE_DIST) {
        eff.drag = 20.0;
    }
    eff.apply_linear_drag(dt as f32);
    apply_velocity_with_wind(eff, dt, wind_level, wind_factor);
    eff.sphere_pos = eff.pos;
    let expired = eff.animate_quad(dt);
    let t = remaining_life_clamped(eff.duration, eff.elapsed);
    let a = f64::from(eff.uv_spin_rate) * t * t * dt + f64::from(eff.uv_angle);
    eff.uv_angle = a as f32;
    eff.spin_uv_corners(a, SWIRL_BASE);
    expired
}

fn apply_velocity_with_wind(
    eff: &mut EffectInstance,
    dt: f64,
    wind_level: Option<f64>,
    wind_factor: f32,
) {
    if let Some(wl) = wind_level {
        let wy = (wl * f64::from(AXIS_Y.y)) as f32 * wind_factor;
        let vx = eff.vel.x;
        let vy = wy + eff.vel.y;
        let vz = f64::from(eff.vel.z);
        eff.pos.x += (f64::from(vx) * dt) as f32;
        eff.pos.y += (f64::from(vy) * dt) as f32;
        eff.pos.z = (vz * dt + f64::from(eff.pos.z)) as f32;
    } else {
        eff.pos.x += (dt * f64::from(eff.vel.x)) as f32;
        eff.pos.y += (dt * f64::from(eff.vel.y)) as f32;
        eff.pos.z = (dt * f64::from(eff.vel.z) + f64::from(eff.pos.z)) as f32;
    }
}

// ---------------------------------------------------------------------------
// Vehicle Headlight / Glow Frustum Cones (`VehGlowManager` / `VehGlowRec`)
// ---------------------------------------------------------------------------

/// Retail `Cone_SetPlanes` (`world_objects.cpp:5080-5139`) beam geometry mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlowConeMode {
    /// Mode `0`: wide/short cone (`apex_back = 0.25`, `spread = 0.05..1.5`, `roll = 0.8`).
    Wide = 0,
    /// Mode `1`: narrow/long beam (`apex_back = 0.30`, `spread = 0.05..3.3`, `roll = 0.236111...`).
    NarrowLong = 1,
    /// Mode `2`: wide/short alternate beam (same geometry as `Wide`).
    WideAlt = 2,
}

const CONE_BACK_LONG: f32 = f32::from_bits(0x3e99_999a); // 0.3f (`g_lc64c338`)
const CONE_BACK_WIDE: f32 = f32::from_bits(0x3e80_0000); // 0.25f (`g_lc64c334`)
const CONE_CROSS_EPS: f32 = f32::from_bits(0x3ba3_d70a); // 0.005f (`g_lc651184`)
const CONE_FAR_LONG: f32 = f32::from_bits(0x4053_3333); // 3.3f
const CONE_K_LONG: f32 = f32::from_bits(0x3e71_c71c); // ~0.236111f
const CONE_K_WIDE: f32 = f32::from_bits(0x3f4c_cccd); // 0.8f

/// Single 6-plane vehicle headlight/glow frustum (`VehGlowRec`, `truck_entities.h:354-385`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VehGlowCone {
    pub owner: u64,
    pub key: i32,
    pub mode: GlowConeMode,
    /// `[side0, side1, side2, side3, near_cap, far_cap]`.
    pub planes: [Plane; 6],
    pub hit_count: i32,
    pub spread_near: f32,
    pub spread_far: f32,
    pub active: bool,
}

impl VehGlowCone {
    /// Constructs a 6-plane frustum cone (`Cone_SetPlanes`, `world_objects.cpp:5080-5139`).
    #[must_use]
    pub fn from_ray(owner: u64, key: i32, pos: Vec3, dir: Vec3, mode: GlowConeMode) -> Self {
        let (back_dist, spread_near, spread_far, k1, k2) = match mode {
            GlowConeMode::NarrowLong => (
                CONE_BACK_LONG,
                0.05_f32,
                CONE_FAR_LONG,
                CONE_K_LONG,
                CONE_K_LONG,
            ),
            GlowConeMode::Wide | GlowConeMode::WideAlt => {
                (CONE_BACK_WIDE, 0.05_f32, 1.5_f32, CONE_K_WIDE, CONE_K_WIDE)
            }
        };
        let back = Vec3::new(
            (f64::from(dir.x) * f64::from(back_dist)) as f32,
            (f64::from(dir.y) * f64::from(back_dist)) as f32,
            (f64::from(dir.z) * f64::from(back_dist)) as f32,
        );
        let base = pos - back;

        // `c = dir x AXIS_Z`, fallback to `AXIS_X` (`g_lcDown`) when nearly parallel to Z.
        let c = Vec3::new(
            (f64::from(dir.z) * f64::from(AXIS_Z.y) - f64::from(dir.y) * f64::from(AXIS_Z.z))
                as f32,
            (f64::from(dir.x) * f64::from(AXIS_Z.z) - f64::from(dir.z) * f64::from(AXIS_Z.x))
                as f32,
            (f64::from(dir.y) * f64::from(AXIS_Z.x) - f64::from(dir.x) * f64::from(AXIS_Z.y))
                as f32,
        );
        let r_axis = if c.length() < f64::from(CONE_CROSS_EPS) {
            AXIS_X
        } else {
            c.normalized()
        };
        let u_axis = r_axis.cross(dir).normalized();
        let d_axis = -u_axis;
        let e_axis = -d_axis;

        let plane_through = |normal: Vec3, pt: Vec3| -> Plane {
            let d = -(f64::from(normal.z) * f64::from(pt.z)
                + f64::from(normal.y) * f64::from(pt.y)
                + f64::from(normal.x) * f64::from(pt.x)) as f32;
            Plane::new(normal, d)
        };
        let rotated_plane = |v: Vec3, axis: Vec3, roll: f32| -> Plane {
            let rot = Mat3x4::look_at(Vec3::ZERO, axis, roll);
            let n = v.transform_dir(&rot);
            plane_through(n, base)
        };

        let p0 = rotated_plane(e_axis, r_axis, k2);
        let p1 = rotated_plane(d_axis, -r_axis, k2);
        let p2 = rotated_plane(r_axis, d_axis, k1);
        let p3 = rotated_plane(-r_axis, -d_axis, k1);
        let p4 = plane_through(-dir, pos + dir.scale(spread_near));
        let p5 = plane_through(dir, pos + dir.scale(spread_far));

        Self {
            owner,
            key,
            mode,
            planes: [p0, p1, p2, p3, p4, p5],
            hit_count: 0,
            spread_near,
            spread_far,
            active: true,
        }
    }

    /// Clips segment `a -> b` against the 6 planes (`Box_ClipSegment`, `world_objects.cpp:988-1008`).
    ///
    /// Returns `None` if `a` lies outside any plane, or `Some(t)` with the minimum exit fraction
    /// (`1.0` when `b` stays inside all 6 planes).
    #[must_use]
    pub fn clip_segment(&self, a: Vec3, b: Vec3) -> Option<f32> {
        let mut tk = [1.0_f32; 6];
        for (k, pl) in self.planes.iter().enumerate() {
            let da = -(f64::from(pl.normal.z) * f64::from(a.z)
                + f64::from(pl.normal.x) * f64::from(a.x)
                + f64::from(pl.normal.y) * f64::from(a.y)
                + f64::from(pl.d));
            let db = -(f64::from(pl.normal.y) * f64::from(b.y)
                + f64::from(pl.normal.x) * f64::from(b.x)
                + f64::from(pl.normal.z) * f64::from(b.z)
                + f64::from(pl.d));
            if da.is_nan() || da <= 0.0 {
                return None;
            }
            if db.is_nan() || db < 0.0 {
                tk[k] = (da / (da - db)) as f32;
            } else {
                tk[k] = 1.0;
            }
        }
        let mut t = 2.0_f32;
        for &v in &tk {
            if v.is_nan() || v < t {
                t = v;
            }
        }
        Some(t)
    }

    /// Normalized distance of `p` from the near cap (`Wasm59f810_Ratio`, `world_objects.cpp:378-388`).
    #[must_use]
    pub fn distance_ratio(&self, p: Vec3) -> f64 {
        let pl = self.planes[4];
        let d = f64::from(pl.normal.z) * f64::from(p.z)
            + f64::from(pl.normal.y) * f64::from(p.y)
            + f64::from(pl.normal.x) * f64::from(p.x);
        let span = f64::from(self.spread_far) - f64::from(self.spread_near);
        let x = (d + f64::from(pl.d)).abs() / span;
        if x > 1.0 {
            1.0
        } else if x.is_nan() || x < 0.0 {
            0.0
        } else {
            x
        }
    }
}

/// Retail 50-slot vehicle headlight/glow frustum table (`VehGlowManager`).
#[derive(Debug, Default, Clone)]
pub struct VehGlowTable {
    entries: Vec<VehGlowCone>,
}

impl VehGlowTable {
    pub const MAX_CONES: usize = 50;

    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Inserts or updates an active cone (up to `MAX_CONES = 50`), matching retail
    /// `Table124_Add` (`world_objects.cpp:704-721`): returns `None` immediately when full,
    /// and updates only an `active` match so inactive previous-frame entries retain their
    /// `hit_count` for `hit_count()` (`Table124_Get104`) on same-frame repeats.
    pub fn upsert(&mut self, cone: VehGlowCone) -> Option<usize> {
        if self.entries.len() >= Self::MAX_CONES {
            return None;
        }
        if let Some(idx) = self
            .entries
            .iter()
            .position(|e| e.owner == cone.owner && e.key == cone.key && e.active)
        {
            self.entries[idx] = cone;
            return Some(idx);
        }
        let idx = self.entries.len();
        self.entries.push(cone);
        Some(idx)
    }

    /// Finds an active cone by `(owner, key)` (`Table124_Find`).
    #[must_use]
    pub fn find_active(&self, owner: u64, key: i32) -> Option<&VehGlowCone> {
        self.entries
            .iter()
            .find(|e| e.owner == owner && e.key == key && e.active)
    }

    /// Finds the active cone for `(owner, key)`, clips all 4 corner segments `center -> pts[k]`,
    /// increments `hit_count` only if all 4 succeed, and returns `(clip_t[4], distance_ratio)`
    /// (`Splash_Draw`, `world_objects.cpp:3232-3274`).
    pub fn clip_and_ratio_active(
        &mut self,
        owner: u64,
        key: i32,
        center: Vec3,
        pts: [Vec3; 4],
    ) -> Option<([f32; 4], f64)> {
        let entry = self
            .entries
            .iter_mut()
            .find(|e| e.owner == owner && e.key == key && e.active)?;
        let mut ts = [0.0_f32; 4];
        for (dst, &p) in ts.iter_mut().zip(&pts) {
            *dst = entry.clip_segment(center, p)?;
        }
        entry.hit_count = entry.hit_count.wrapping_add(1);
        let ratio = entry.distance_ratio(center);
        Some((ts, ratio))
    }

    /// Reads `hit_count` by `(owner, key)` (`Table124_Get104`).
    #[must_use]
    pub fn hit_count(&self, owner: u64, key: i32) -> i32 {
        self.entries
            .iter()
            .find(|e| e.owner == owner && e.key == key)
            .map_or(0, |e| e.hit_count)
    }

    /// Compacts active cones to the front and resets `active = false` (`Worobj_Pack`, `world_objects.cpp:1643-1666`).
    pub fn pack(&mut self) {
        self.entries.retain(|e| e.active);
        for e in &mut self.entries {
            e.active = false;
        }
    }

    /// Clears all entries (`VehGlowManager_Construct` / `WorldObj5a00c0_Destroy`).
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

// ---------------------------------------------------------------------------
// Periodic Switch Animator (`Wob5a3e00` / `Worobj_5a3e90`)
// ---------------------------------------------------------------------------

/// Periodic switch-frame animator (`Wob5a3e00`, `world_objects.cpp:1587-1593`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwitchAnimator {
    pub target: NodeId,
    pub frame_count: i32,
    pub period: f64,
}

impl SwitchAnimator {
    /// Computes the frame index for `sim_time` (`frac(time / period) * frame_count`)
    /// and selects it on `graph`. Returns the selected frame index if valid.
    pub fn step(&self, graph: &mut SceneGraph, sim_time: f64) -> Option<i32> {
        if self.period <= 0.0 || self.frame_count <= 0 || !sim_time.is_finite() {
            return None;
        }
        let t = sim_time / self.period;
        let whole = t as i32;
        let frame = ((t - f64::from(whole)) * f64::from(self.frame_count)) as i32;
        if graph.select_switch(self.target, frame) {
            Some(frame)
        } else {
            None
        }
    }
}
