//! Wave-surface vertex generation, foam burst emission, and indexed triangle
//! emission (`src/marine/wave_vertices.cpp` and `MarineGrid_WriteVertex`).

use openkor_math::Vec3;

use crate::refinement::{MarineGridCoords, project_reflection_uv};
use crate::trig::MarineTrigTable;
use crate::{eq_or_unordered, vec3_div_by_length};

/// Pending vertex X-coordinate sentinel (`99999.8984375f`).
pub const PENDING_VERTEX_SENTINEL: f32 = 99_999.9_f32;

const TEXTURE_WIDTH: f32 = 1.2_f32;
const TEXTURE_HEIGHT: f32 = 1.2_f32;
const FOAM_HEIGHT_THRESHOLD: f32 = 0.95_f32;
const NORMAL_Z_SCALE: f32 = 100.0_f32;
const FOAM_OFFSETS: [f32; 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

/// 48-byte vertex record matching `MarineVertexRecord`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MarineVertex {
    pub position: Vec3,
    pub normal: Vec3,
    pub grid_u: f32,
    pub grid_v: f32,
    pub texture_u: f32,
    pub texture_v: f32,
    pub reflection_u: f32,
    pub reflection_v: f32,
}

/// Returns `true` when `x` equals [`PENDING_VERTEX_SENTINEL`] or is `NaN`,
/// matching retail `!(x < sentinel) && !(x > sentinel)`.
#[inline]
#[must_use]
pub fn is_pending_vertex(x: f32) -> bool {
    eq_or_unordered(f64::from(x), f64::from(PENDING_VERTEX_SENTINEL))
}

/// Constructs a [`MarineVertex`] from raw UV/color bit fields (`MarineGrid_WriteVertex`).
#[inline]
#[must_use]
pub const fn write_vertex(position: Vec3, normal: Vec3, uv_bits: [u32; 6]) -> MarineVertex {
    MarineVertex {
        position,
        normal,
        grid_u: f32::from_bits(uv_bits[0]),
        grid_v: f32::from_bits(uv_bits[1]),
        texture_u: f32::from_bits(uv_bits[2]),
        texture_v: f32::from_bits(uv_bits[3]),
        reflection_u: f32::from_bits(uv_bits[4]),
        reflection_v: f32::from_bits(uv_bits[5]),
    }
}

/// Parameters required to resolve wave-displaced and flat water vertices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaveGridParams {
    pub camera: Vec3,
    pub coords: MarineGridCoords,
    pub flat_normal: Vec3,
    pub ticks: u32,
    pub wave_len_x: f32,
    pub wave_len_y: f32,
    pub period_x: f32,
    pub period_y: f32,
    pub amplitude: f32,
    pub sin_angle: f32,
    pub cos_angle: f32,
    pub normal_z: f32,
    pub vel_x: f32,
    pub vel_y: f32,
}

/// Host callback seam for lazy foam particle emission from [`update_vertex`].
pub trait FoamParticleHost {
    fn can_add_particles(&self) -> bool;
    fn add_particle(&mut self, position: Vec3, velocity: Vec3);
}

/// Host callback seam for [`emit_triangle`].
///
/// Only reads the 12-byte vertex position (never normal/UV fields, which remain
/// uninitialized in `malloc`'d C++ buffers for pending vertices).
pub trait EmitTriangleHost: FoamParticleHost {
    fn read_vertex_position(&self, id: u16) -> Vec3;
    fn write_vertex(&mut self, id: u16, vertex: &MarineVertex);
    fn write_index(&mut self, wave_buffer: bool, slot: u32, index: u16);
}

/// Result of [`emit_triangle`]: updated index-buffer count and optional new
/// `g_mv_normal` value (set only when `depth > 7` and at least one vertex was pending).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmitResult {
    pub new_index_count: u32,
    pub updated_normal: Option<Vec3>,
}

/// Reflection UV calculation for wave vertices (`MarineVertex_Reflection`).
///
/// Preserves the `Vec3::dot` (`(z*z + y*y) + x*x`) and `f32`-rounded
/// `Vec3::scale` chain distinct from `MarineGrid_ReflectionUV`.
#[must_use]
fn vertex_reflection_uv(position: Vec3, camera: Vec3, surface_normal: Vec3) -> (f32, f32) {
    let input = Vec3::new(
        surface_normal.x,
        surface_normal.y,
        (f64::from(surface_normal.z) * f64::from(NORMAL_Z_SCALE)) as f32,
    );
    let normal = input.normalized();
    let difference = camera - position;
    let direction = difference.normalized();
    let dot = normal.dot(direction) as f32;
    let twice = normal.scale(2.0_f32);
    let scaled = twice.scale(dot);
    let reflection = scaled - direction;
    project_reflection_uv(reflection.x, reflection.y, reflection.z)
}

/// Emits the 17-point foam burst sequence when a wave crest exceeds `0.95`.
fn emit_foam_burst(x: f32, y: f32, params: &WaveGridParams, foam: &mut impl FoamParticleHost) {
    let velocity = Vec3::new(
        (f64::from(params.vel_x) * f64::from(params.cos_angle)
            + f64::from(params.vel_y) * f64::from(params.sin_angle)) as f32,
        (f64::from(params.vel_y) * f64::from(params.cos_angle)
            - f64::from(params.vel_x) * f64::from(params.sin_angle)) as f32,
        0.0,
    );
    foam.add_particle(Vec3::new(x, y, 0.0), velocity);
    for (i, &offset) in FOAM_OFFSETS.iter().enumerate() {
        // Retail order subtracts first on i == 0 || i == 4 and adds first otherwise.
        let subtract_first = i == 0 || i == 4;
        let first_x = if subtract_first {
            (f64::from(x) - f64::from(offset)) as f32
        } else {
            (f64::from(x) + f64::from(offset)) as f32
        };
        let second_x = if subtract_first {
            (f64::from(x) + f64::from(offset)) as f32
        } else {
            (f64::from(x) - f64::from(offset)) as f32
        };
        foam.add_particle(Vec3::new(first_x, y, 0.0), velocity);
        foam.add_particle(Vec3::new(second_x, y, 0.0), velocity);
    }
}

/// Computes a wave-displaced vertex and emits foam particles when eligible
/// (`MarineGrid_UpdateVertex`).
///
/// Returns `(vertex, updated_normal)` so the caller can persist `g_mv_normal`.
#[must_use]
pub fn update_vertex(
    params: &WaveGridParams,
    trig: &MarineTrigTable<'_>,
    point: [u32; 2],
    foam: &mut impl FoamParticleHost,
) -> (MarineVertex, Vec3) {
    let x = params.coords.map_x(point[0]) as f32;
    let unrounded_y = params.coords.map_y(point[1]);
    let y = unrounded_y as f32;
    let cos_a = f64::from(params.cos_angle);
    let sin_a = f64::from(params.sin_angle);
    let ticks = f64::from(params.ticks);

    let rotated_x = (unrounded_y * sin_a + f64::from(x) * cos_a) as f32;
    let rotated_y = f64::from(y) * cos_a - f64::from(x) * sin_a;
    let phase =
        (ticks / f64::from(params.period_y) + rotated_y / f64::from(params.wave_len_y)) as f32;
    let sine = trig.angle_sine(phase) as f32;
    let phase = (ticks / f64::from(params.period_x)
        + f64::from(rotated_x) / f64::from(params.wave_len_x)) as f32;
    let height = (trig.angle_cosine(phase) * f64::from(sine)) as f32;

    let rotated_x = (f64::from(y) * sin_a + f64::from(x) * cos_a) as f32;
    let rounded_y = (f64::from(y) * cos_a - f64::from(x) * sin_a) as f32;
    let phase = (ticks / f64::from(params.period_y)
        + f64::from(rounded_y) / f64::from(params.wave_len_y)) as f32;
    let sine = trig.angle_sine(phase) as f32;
    let phase = (ticks / f64::from(params.period_x)
        + f64::from(rotated_x) / f64::from(params.wave_len_x)) as f32;
    let derivative =
        (trig.angle_sine(phase) * f64::from(sine) * f64::from(params.amplitude)) as f32;

    let phase = (ticks / f64::from(params.period_y)
        + f64::from(rounded_y) / f64::from(params.wave_len_y)) as f32;
    let cosine = trig.angle_cosine(phase) as f32;
    let phase = (ticks / f64::from(params.period_x)
        + f64::from(rotated_x) / f64::from(params.wave_len_x)) as f32;
    let other = trig.angle_cosine(phase) * f64::from(cosine) * f64::from(params.amplitude);

    let raw_normal = Vec3::new(
        (-(other * sin_a + f64::from(derivative) * cos_a)) as f32,
        (-(f64::from(derivative) * sin_a - other * cos_a)) as f32,
        params.normal_z,
    );
    let normal = vec3_div_by_length(raw_normal);

    let (grid_u, grid_v) = params.coords.unmap(point);
    let texture_u = (f64::from(grid_u) / f64::from(TEXTURE_WIDTH)) as f32;
    let texture_v = (f64::from(grid_v) / f64::from(TEXTURE_HEIGHT)) as f32;
    let position = Vec3::new(
        x,
        y,
        (f64::from(height) * f64::from(params.amplitude)) as f32,
    );
    let (reflection_u, reflection_v) = vertex_reflection_uv(position, params.camera, normal);

    // Strictly short-circuit can_add_particles() when height <= 0.95 (or NaN).
    if height > FOAM_HEIGHT_THRESHOLD && foam.can_add_particles() {
        emit_foam_burst(x, y, params, foam);
    }

    let vertex = MarineVertex {
        position,
        normal,
        grid_u,
        grid_v,
        texture_u,
        texture_v,
        reflection_u,
        reflection_v,
    };
    (vertex, normal)
}

/// Computes a flat water vertex for `depth <= 7` triangles.
#[must_use]
pub fn compute_flat_vertex(params: &WaveGridParams, point: [u32; 2]) -> MarineVertex {
    let x = params.coords.map_x(point[0]) as f32;
    let y = params.coords.map_y(point[1]) as f32;
    let (grid_u, grid_v) = params.coords.unmap(point);
    let texture_u = (f64::from(grid_u) / f64::from(TEXTURE_WIDTH)) as f32;
    let texture_v = (f64::from(grid_v) / f64::from(TEXTURE_HEIGHT)) as f32;
    let position = Vec3::new(x, y, 0.0);
    let (reflection_u, reflection_v) =
        crate::refinement::reflection_uv(params.camera, position, params.flat_normal);
    MarineVertex {
        position,
        normal: params.flat_normal,
        grid_u,
        grid_v,
        texture_u,
        texture_v,
        reflection_u,
        reflection_v,
    }
}

/// Resolves any pending vertices of `(a, b, c)` and emits triangle indices in
/// retail `[a, c, b]` order (`MarineGrid_EmitTriangle`).
#[must_use]
pub fn emit_triangle(
    params: &WaveGridParams,
    trig: &MarineTrigTable<'_>,
    ids: [u32; 3],
    depth: u32,
    idx_count: u32,
    host: &mut impl EmitTriangleHost,
) -> EmitResult {
    let [a, b, c] = ids;
    let wave_buffer = depth > 7;
    let mut updated_normal = None;

    for id in ids {
        let slot = (id & 0xffff) as u16;
        let pos = host.read_vertex_position(slot);
        if !is_pending_vertex(pos.x) {
            continue;
        }
        let point = [
            f64::from(pos.y) as i64 as u32,
            f64::from(pos.z) as i64 as u32,
        ];
        if wave_buffer {
            let (vertex, normal) = update_vertex(params, trig, point, host);
            updated_normal = Some(normal);
            host.write_vertex(slot, &vertex);
        } else {
            let vertex = compute_flat_vertex(params, point);
            host.write_vertex(slot, &vertex);
        }
    }

    let order = [a as u16, c as u16, b as u16];
    for (i, index) in order.into_iter().enumerate() {
        host.write_index(wave_buffer, idx_count.wrapping_add(i as u32), index);
    }

    EmitResult {
        new_index_count: idx_count.wrapping_add(3),
        updated_normal,
    }
}

#[cfg(test)]
mod tests {
    use core::cell::Cell;

    use super::*;
    use crate::trig::OwnedMarineTrigTable;

    struct MockEmitHost {
        verts: [MarineVertex; 8],
        allow_particles: bool,
        can_add_calls: Cell<u32>,
        particles: Vec<(Vec3, Vec3)>,
        wave_indices: Vec<(u32, u16)>,
        flat_indices: Vec<(u32, u16)>,
        write_counts: [u32; 8],
    }

    impl MockEmitHost {
        fn new(allow_particles: bool) -> Self {
            Self {
                verts: [MarineVertex::default(); 8],
                allow_particles,
                can_add_calls: Cell::new(0),
                particles: Vec::new(),
                wave_indices: Vec::new(),
                flat_indices: Vec::new(),
                write_counts: [0; 8],
            }
        }

        fn set_pending(&mut self, slot: usize, gx: u32, gy: u32) {
            self.verts[slot].position = Vec3::new(PENDING_VERTEX_SENTINEL, gx as f32, gy as f32);
        }
    }

    impl FoamParticleHost for MockEmitHost {
        fn can_add_particles(&self) -> bool {
            self.can_add_calls.set(self.can_add_calls.get() + 1);
            self.allow_particles
        }

        fn add_particle(&mut self, position: Vec3, velocity: Vec3) {
            self.particles.push((position, velocity));
        }
    }

    impl EmitTriangleHost for MockEmitHost {
        fn read_vertex_position(&self, id: u16) -> Vec3 {
            self.verts[id as usize].position
        }

        fn write_vertex(&mut self, id: u16, vertex: &MarineVertex) {
            self.verts[id as usize] = *vertex;
            self.write_counts[id as usize] += 1;
        }

        fn write_index(&mut self, wave_buffer: bool, slot: u32, index: u16) {
            if wave_buffer {
                self.wave_indices.push((slot, index));
            } else {
                self.flat_indices.push((slot, index));
            }
        }
    }

    fn sample_params() -> WaveGridParams {
        WaveGridParams {
            camera: Vec3::new(0.0, 0.0, 30.0),
            coords: MarineGridCoords {
                min_x: -500.0,
                min_y: -500.0,
                step_x: 2.0,
                step_y: 2.0,
                origin_u: 100.0,
                origin_v: 100.0,
                uv_scale_x: 10.0,
                uv_scale_y: 10.0,
            },
            flat_normal: Vec3::AXIS_Z,
            ticks: 0,
            wave_len_x: 100.0,
            wave_len_y: 100.0,
            period_x: 1000.0,
            period_y: 1000.0,
            amplitude: 2.0,
            sin_angle: 0.0,
            cos_angle: 1.0,
            normal_z: 1.0,
            vel_x: 3.0,
            vel_y: 4.0,
        }
    }

    #[test]
    fn pending_vertex_matches_sentinel_and_nan() {
        assert!(is_pending_vertex(PENDING_VERTEX_SENTINEL));
        assert!(is_pending_vertex(f32::NAN));
        assert!(is_pending_vertex(-f32::NAN));
        assert!(!is_pending_vertex(0.0));
        assert!(!is_pending_vertex(99999.0));
    }

    #[test]
    fn emit_triangle_flat_does_not_update_normal_and_resolves_duplicates_once() {
        let owned = OwnedMarineTrigTable::build_default();
        let trig = owned.as_ref();
        let params = sample_params();
        let mut host = MockEmitHost::new(true);
        host.set_pending(1, 250, 250);
        host.verts[2].position = Vec3::new(f32::NAN, 260.0, 250.0);

        // Degenerate triangle (1, 1, 2): slot 1 must resolve only once, slot 2 via NaN pending.
        let res = emit_triangle(&params, &trig, [1, 1, 2], 7, 12, &mut host);
        assert_eq!(res.new_index_count, 15);
        assert_eq!(res.updated_normal, None);
        assert_eq!(host.write_counts[1], 1);
        assert_eq!(host.write_counts[2], 1);
        assert_eq!(host.verts[1].normal, Vec3::AXIS_Z);
        // Retail index winding order: [a, c, b] == [1, 2, 1]
        assert_eq!(host.flat_indices, vec![(12, 1), (13, 2), (14, 1)]);
        assert!(host.wave_indices.is_empty());
    }

    #[test]
    fn emit_triangle_wave_updates_normal_and_emits_17_foam_particles_in_order() {
        // Construct a table where angle_sine == 1.0 and angle_cosine == 1.0 -> height == 1.0 > 0.95
        let ones = [1.0_f32; 360];
        let trig = MarineTrigTable {
            sine_lookup: &ones,
            cosine_lookup: &ones,
            rad_to_deg: 57.29578,
        };
        let params = sample_params();
        let mut host = MockEmitHost::new(true);
        host.set_pending(3, 300, 300); // world (100, 100)

        let res = emit_triangle(&params, &trig, [3, 4, 5], 8, 6, &mut host);
        assert_eq!(res.new_index_count, 9);
        assert_eq!(res.updated_normal, Some(host.verts[3].normal));
        assert_eq!(host.wave_indices, vec![(6, 3), (7, 5), (8, 4)]);
        assert_eq!(host.particles.len(), 17);
        // Check retail offset ordering: [0], [-1, +1], [+2, -2], [+3, -3], [+4, -4], [-5, +5], ...
        let xs: Vec<f32> = host.particles.iter().map(|(p, _)| p.x).collect();
        assert_eq!(
            xs,
            vec![
                100.0, 99.0, 101.0, 102.0, 98.0, 103.0, 97.0, 104.0, 96.0, 95.0, 105.0, 106.0,
                94.0, 107.0, 93.0, 108.0, 92.0
            ]
        );
        // No pending vertices -> updated_normal must stay None even at depth > 7
        assert_eq!(host.can_add_calls.get(), 1);
        let res2 = emit_triangle(&params, &trig, [3, 4, 5], 8, 9, &mut host);
        assert_eq!(res2.updated_normal, None);
        assert_eq!(host.can_add_calls.get(), 1);
    }

    #[test]
    fn update_vertex_short_circuits_can_add_particles_when_low_height() {
        struct PanicFoamHost;
        impl FoamParticleHost for PanicFoamHost {
            fn can_add_particles(&self) -> bool {
                panic!("can_add_particles must not be called when height <= 0.95");
            }
            fn add_particle(&mut self, _position: Vec3, _velocity: Vec3) {
                panic!("add_particle must not be called");
            }
        }

        let zeros = [0.0_f32; 360];
        let trig = MarineTrigTable {
            sine_lookup: &zeros,
            cosine_lookup: &zeros,
            rad_to_deg: 57.29578,
        };
        let params = sample_params();
        let mut foam = PanicFoamHost;
        let (v, n) = update_vertex(&params, &trig, [250, 250], &mut foam);
        assert_eq!(v.normal, n);
        assert_eq!(v.position.z, 0.0);
    }
}
