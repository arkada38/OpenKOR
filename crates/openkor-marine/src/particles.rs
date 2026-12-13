//! Foam particle physics, randomized geometry generation, pool management,
//! and render-step orchestration (`src/marine/marine_core.cpp`).

use crate::lt_or_unordered;
use crate::matrix::{mat4_mul, mat4_rotate_z, mat4_translate_bits};

const RANDOM_UNIT: f32 = 3.051_851e-5_f32;
const ANGULAR_FACTOR: f32 = 0.1_f32;
const SECONDS_PER_MS: f32 = 0.001_f32;
const QUAD_Z_SCALE: f32 = 0.25_f32;
const COLOR_SCALE: f32 = 1.525_925_5e-5_f32;
const HALF: f32 = 0.5_f32;

/// Single-method 15-bit PRNG seam (`0..=32767`) for particle generation without
/// requiring a dummy `srand` callback.
pub trait MarineRand {
    fn rand_i32(&mut self) -> i32;
}

/// 16-byte randomized particle quad vertex matching C++ `MarineQuadVertex`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MarineQuadVertex {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub color: u32,
}

/// 60-byte foam particle state matching C++ `MarineParticle`.
///
/// Stores position/velocity/base coordinates as raw `u32` bits to preserve exact
/// copy semantics in `MarineParticle_Start` and `MarineParticlePool_Render`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MarineParticle {
    pub x_bits: u32,
    pub y_bits: u32,
    pub z_bits: u32,
    pub vx_bits: u32,
    pub vy_bits: u32,
    pub vz_bits: u32,
    pub base_x_bits: u32,
    pub base_y_bits: u32,
    pub base_z_bits: u32,
    pub reserved36: u32,
    pub expire_tick: u32,
    pub lifetime: u32,
    pub start_tick: u32,
    pub angle: f32,
    pub ang_vel: f32,
}

/// Initializes a particle slot in place (`MarineParticle_Start`).
///
/// Consumes exactly 2 host `rand()` draws and computes `expire_tick` from the
/// slot's **pre-existing** `p.lifetime` before callers overwrite `p.lifetime`
/// (preserving the exact retail order in `MarineParticlePool_Add`).
pub fn start_particle(
    p: &mut MarineParticle,
    pos_bits: [u32; 3],
    vel_bits: [u32; 3],
    now: u32,
    scale_two_pi: f32,
    rng: &mut impl MarineRand,
) {
    p.x_bits = pos_bits[0];
    p.y_bits = pos_bits[1];
    p.z_bits = pos_bits[2];
    p.base_x_bits = pos_bits[0];
    p.base_y_bits = pos_bits[1];
    p.base_z_bits = pos_bits[2];
    p.vx_bits = vel_bits[0];
    p.vy_bits = vel_bits[1];
    p.vz_bits = vel_bits[2];
    p.start_tick = now;
    let first = rng.rand_i32();
    p.angle = ((f64::from(first) * f64::from(scale_two_pi)) * f64::from(RANDOM_UNIT)) as f32;
    let second = rng.rand_i32();
    p.expire_tick = p.lifetime.wrapping_add(now);
    let random_val = f64::from(second) * f64::from(RANDOM_UNIT);
    p.ang_vel = ((f64::from(scale_two_pi) * random_val) * f64::from(ANGULAR_FACTOR)) as f32;
}

/// Advances a particle's position and rotation at timestamp `now` (`MarineParticle_Update`).
///
/// Preserves retail rounding: `dx`/`dy` round to `f32` before adding `base_x`/`base_y`,
/// while `dz` remains `f64` before adding `base_z`.
pub fn update_particle(p: &mut MarineParticle, now: u32) {
    let ticks = now.wrapping_sub(p.start_tick);
    let elapsed = f64::from(ticks) * f64::from(SECONDS_PER_MS);
    let dx = (elapsed * f64::from(f32::from_bits(p.vx_bits))) as f32;
    let dy = (elapsed * f64::from(f32::from_bits(p.vy_bits))) as f32;
    let dz = elapsed * f64::from(f32::from_bits(p.vz_bits));
    p.x_bits = ((f64::from(dx) + f64::from(f32::from_bits(p.base_x_bits))) as f32).to_bits();
    p.y_bits = ((f64::from(dy) + f64::from(f32::from_bits(p.base_y_bits))) as f32).to_bits();
    p.z_bits = ((dz + f64::from(f32::from_bits(p.base_z_bits))) as f32).to_bits();
    p.angle = (f64::from(p.ang_vel) + f64::from(p.angle)) as f32;
}

/// Generates `count` randomized particle quad vertices (`MarineParticlePool_BuildGeometry`),
/// consuming exactly 7 host `rand()` draws per vertex and emitting each vertex via callback
/// so FFI callers can initialize uninitialized `malloc` buffers directly with zero allocations.
pub fn emit_particle_quad_geometry(
    count: u32,
    color: u32,
    rng: &mut impl MarineRand,
    mut emit: impl FnMut(usize, MarineQuadVertex),
) {
    if count == 0 {
        return;
    }
    let alpha = f64::from(((color >> 24) & 0xff) as f32);
    let red = f64::from(((color >> 16) & 0xff) as f32);
    let green = f64::from(((color >> 8) & 0xff) as f32);
    let blue = f64::from((color & 0xff) as f32);
    let unit = f64::from(RANDOM_UNIT);

    for i in 0..count as usize {
        let first = (f64::from(rng.rand_i32()) * unit) as f32;
        let second = (f64::from(rng.rand_i32()) * unit) as f32;
        let third = (f64::from(rng.rand_i32()) * unit) as f32;
        let fourth = (f64::from(rng.rand_i32()) * unit) as f32;
        let fifth = f64::from(rng.rand_i32()) * unit;
        let dx = f64::from(fourth) - fifth;
        let x = (dx + dx) as f32;
        let dy = f64::from(second) - f64::from(third);
        let y = (dy + dy) as f32;
        let z = ((f64::from(rng.rand_i32()) * unit - f64::from(first)) * f64::from(QUAD_Z_SCALE))
            as f32;
        let brightness = f64::from(rng.rand_i32()) * f64::from(COLOR_SCALE) + f64::from(HALF);
        let mut packed = (alpha * brightness) as i64 as u32;
        packed = (packed << 8) | ((red * brightness) as i64 as u32);
        packed = (packed << 8) | ((green * brightness) as i64 as u32);
        packed = (packed << 8) | ((blue * brightness) as i64 as u32);
        emit(
            i,
            MarineQuadVertex {
                x,
                y,
                z,
                color: packed,
            },
        );
    }
}

/// Returns `true` if the foam particle pool may accept new particles
/// (`MarineParticlePool_CanAdd`).
#[inline]
#[must_use]
pub const fn can_add_particle(
    app_mode: i32,
    pool_active: u32,
    global_enabled: u32,
    count: u32,
    capacity: u32,
) -> bool {
    app_mode != 2 && pool_active != 0 && global_enabled != 0 && count < capacity
}

/// Attempts to append one foam particle to `particles` (`MarineParticlePool_Add`).
///
/// Lazily invokes `get_now` and `rng` ONLY when accepted, preserving retail
/// `start_particle` before `p.lifetime = pool_lifetime`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn add_particle_to_pool(
    particles: &mut [MarineParticle],
    count: &mut u32,
    pool_active: u32,
    global_enabled: u32,
    pool_lifetime: u32,
    scale_two_pi: f32,
    pos_bits: [u32; 3],
    vel_bits: [u32; 3],
    mut get_now: impl FnMut() -> u32,
    rng: &mut impl MarineRand,
) -> bool {
    let idx = *count as usize;
    if pool_active == 0 || global_enabled == 0 || idx >= particles.len() {
        return false;
    }
    let now = get_now();
    start_particle(
        &mut particles[idx],
        pos_bits,
        vel_bits,
        now,
        scale_two_pi,
        rng,
    );
    particles[idx].lifetime = pool_lifetime;
    *count += 1;
    true
}

/// Swap-removes particle at `index` (`MarineParticlePool_Remove`).
///
/// Panics if `*count as usize > particles.len()`.
pub fn remove_particle_swap(particles: &mut [MarineParticle], count: &mut u32, index: u32) -> bool {
    assert!(
        (*count as usize) <= particles.len(),
        "particle count {} exceeds pool capacity {}",
        *count,
        particles.len()
    );
    if index >= *count {
        return false;
    }
    let last = (*count - 1) as usize;
    *count -= 1;
    let idx = index as usize;
    if idx != last {
        particles[idx] = particles[last];
    }
    true
}

/// Thin D3D7/render callback seam for [`render_particle_pool`].
pub trait ParticleRenderHost {
    fn ripple_height(&mut self, x: f32, y: f32) -> f32;
    fn draw_particle(&mut self, matrix: &[f32; 16]);
    fn restore_transform(&mut self);
}

/// Executes one render + retirement + integration frame for the foam particle pool
/// (`MarineParticlePool_Render`).
///
/// Returns early before `get_now` and `restore_transform` when `!global_enabled`.
/// Preserves the retail quirk in loop 2 where swap-removing slot `index` still
/// calls [`update_particle`] on `particles[index]` immediately afterward.
///
/// Panics if `global_enabled` is true and `*count as usize > particles.len()`.
pub fn render_particle_pool(
    particles: &mut [MarineParticle],
    count: &mut u32,
    floor_z: f32,
    global_enabled: bool,
    mut get_now: impl FnMut() -> u32,
    host: &mut impl ParticleRenderHost,
) {
    if !global_enabled {
        return;
    }
    assert!(
        (*count as usize) <= particles.len(),
        "particle count {} exceeds pool capacity {}",
        *count,
        particles.len()
    );
    let now = get_now();
    for particle in particles.iter().take(*count as usize) {
        let height = host.ripple_height(
            f32::from_bits(particle.x_bits),
            f32::from_bits(particle.y_bits),
        );
        let translation = mat4_translate_bits(particle.x_bits, particle.y_bits, height.to_bits())
            .map(f32::from_bits);
        let rotation = mat4_rotate_z(particle.angle);
        let matrix = mat4_mul(&translation, &rotation);
        host.draw_particle(&matrix);
    }

    let mut idx = 0_usize;
    while idx < *count as usize {
        let expired = now > particles[idx].expire_tick
            || lt_or_unordered(f32::from_bits(particles[idx].z_bits), floor_z);
        if expired {
            let _ = remove_particle_swap(particles, count, idx as u32);
        }
        // Retail updates slot `idx` unconditionally even after swap-remove.
        update_particle(&mut particles[idx], now);
        idx += 1;
    }

    host.restore_transform();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MARINE_TWO_PI;

    struct LcgRand {
        state: u32,
        draws: u32,
    }

    impl LcgRand {
        fn new(seed: u32) -> Self {
            Self {
                state: seed,
                draws: 0,
            }
        }
    }

    impl MarineRand for LcgRand {
        fn rand_i32(&mut self) -> i32 {
            self.draws += 1;
            self.state = self.state.wrapping_mul(214_013).wrapping_add(2_531_011);
            ((self.state >> 16) & 0x7fff) as i32
        }
    }

    #[test]
    fn build_geometry_consumes_7_draws_per_vertex() {
        let mut rng = LcgRand::new(123);
        let mut verts = Vec::new();
        emit_particle_quad_geometry(5, 0x00ff_ffff, &mut rng, |i, v| {
            assert_eq!(i, verts.len());
            verts.push(v);
        });
        assert_eq!(rng.draws, 35);
        assert_eq!(verts.len(), 5);
        for v in &verts {
            assert!(v.x.is_finite() && v.y.is_finite() && v.z.is_finite());
            // Alpha channel was 0x00 -> top byte stays 0
            assert_eq!(v.color >> 24, 0);
            // Non-zero brightness in [0.5, 1.0] -> RGB channels >= 127
            assert!(((v.color >> 16) & 0xff) >= 127);
        }

        // count == 0 consumes 0 draws and invokes callback 0 times
        let mut rng0 = LcgRand::new(1);
        emit_particle_quad_geometry(0, 0xffff_ffff, &mut rng0, |_, _| {
            panic!("callback must not fire for count == 0");
        });
        assert_eq!(rng0.draws, 0);
    }

    #[test]
    fn add_particle_lazy_clock_and_preexisting_lifetime_quirk() {
        let mut pool = [MarineParticle::default(); 2];
        let mut count = 0_u32;
        let mut rng = LcgRand::new(7);
        let mut clock_calls = 0_u32;

        // Rejected when disabled -> must NOT call clock or rng!
        let rejected = add_particle_to_pool(
            &mut pool,
            &mut count,
            1,
            0,
            8000,
            MARINE_TWO_PI,
            [0, 0, 0],
            [0, 0, 0],
            || {
                clock_calls += 1;
                1000
            },
            &mut rng,
        );
        assert!(!rejected);
        assert_eq!(clock_calls, 0);
        assert_eq!(rng.draws, 0);

        // First add into zeroed slot: existing lifetime == 0 -> expire_tick == now, then lifetime = 8000
        let pos = [1.0_f32.to_bits(), 2.0_f32.to_bits(), 3.0_f32.to_bits()];
        let vel = [4.0_f32.to_bits(), 5.0_f32.to_bits(), 6.0_f32.to_bits()];
        assert!(add_particle_to_pool(
            &mut pool,
            &mut count,
            1,
            1,
            8000,
            MARINE_TWO_PI,
            pos,
            vel,
            || {
                clock_calls += 1;
                1000
            },
            &mut rng,
        ));
        assert_eq!(count, 1);
        assert_eq!(clock_calls, 1);
        assert_eq!(rng.draws, 2);
        assert_eq!(pool[0].expire_tick, 1000);
        assert_eq!(pool[0].lifetime, 8000);

        // Remove slot 0 and re-add: pre-existing lifetime is now 8000 -> expire_tick == 2000 + 8000!
        assert!(remove_particle_swap(&mut pool, &mut count, 0));
        assert_eq!(count, 0);
        assert!(add_particle_to_pool(
            &mut pool,
            &mut count,
            1,
            1,
            8000,
            MARINE_TWO_PI,
            pos,
            vel,
            || 2000,
            &mut rng,
        ));
        assert_eq!(pool[0].expire_tick, 10_000);
    }

    #[test]
    fn render_particle_pool_disabled_and_retire_update_quirk() {
        struct MockRender {
            draws: Vec<[f32; 16]>,
            restores: u32,
        }
        impl ParticleRenderHost for MockRender {
            fn ripple_height(&mut self, _x: f32, _y: f32) -> f32 {
                2.5
            }
            fn draw_particle(&mut self, matrix: &[f32; 16]) {
                self.draws.push(*matrix);
            }
            fn restore_transform(&mut self) {
                self.restores += 1;
            }
        }

        let mut pool = [MarineParticle::default(); 2];
        pool[0].x_bits = 10.0_f32.to_bits();
        pool[0].y_bits = 20.0_f32.to_bits();
        pool[0].z_bits = (-5.0_f32).to_bits(); // below floor -2.0 -> retired!
        pool[0].expire_tick = 9999;

        pool[1].x_bits = 30.0_f32.to_bits();
        pool[1].y_bits = 40.0_f32.to_bits();
        pool[1].z_bits = 1.0_f32.to_bits();
        pool[1].base_x_bits = 30.0_f32.to_bits();
        pool[1].vx_bits = 10.0_f32.to_bits();
        pool[1].start_tick = 1000;
        pool[1].expire_tick = 9999;

        let mut count = 2_u32;
        let mut host = MockRender {
            draws: Vec::new(),
            restores: 0,
        };

        // Disabled -> must not call clock, draw, or restore
        let mut clock_calls = 0_u32;
        render_particle_pool(
            &mut pool,
            &mut count,
            -2.0,
            false,
            || {
                clock_calls += 1;
                2000
            },
            &mut host,
        );
        assert_eq!(clock_calls, 0);
        assert_eq!(host.restores, 0);
        assert_eq!(count, 2);

        // Enabled -> draws 2, retires slot 0 (swapping slot 1 into slot 0) and updates swapped slot 0!
        render_particle_pool(
            &mut pool,
            &mut count,
            -2.0,
            true,
            || {
                clock_calls += 1;
                2000
            },
            &mut host,
        );
        assert_eq!(clock_calls, 1);
        assert_eq!(host.draws.len(), 2);
        assert_eq!(host.draws[0][12], 10.0);
        assert_eq!(host.draws[0][13], 20.0);
        assert_eq!(host.draws[0][14], 2.5);
        assert_eq!(host.restores, 1);
        assert_eq!(count, 1);
        // Swapped-in particle 1 was immediately updated: x = 30 + 1.0s * 10 = 40
        assert!((f32::from_bits(pool[0].x_bits) - 40.0).abs() < 1e-5);
    }

    #[test]
    #[should_panic(expected = "exceeds pool capacity")]
    fn render_particle_pool_panics_when_count_exceeds_capacity() {
        struct NoopHost;
        impl ParticleRenderHost for NoopHost {
            fn ripple_height(&mut self, _: f32, _: f32) -> f32 {
                0.0
            }
            fn draw_particle(&mut self, _: &[f32; 16]) {}
            fn restore_transform(&mut self) {}
        }
        let mut pool = [MarineParticle::default(); 2];
        let mut count = 3_u32;
        let mut host = NoopHost;
        render_particle_pool(&mut pool, &mut count, 0.0, true, || 0, &mut host);
    }
}
