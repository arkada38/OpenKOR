//! Terrain sphere-sweep and 5-meter segment ground collision (`Ground_SweepSphere`
//! and `Terrain_SegmentHits`).

use openkor_math::Vec3;

use crate::heightfield::{GridBounds, TerrainCell, sample_height};
use crate::tile::TILE_CELLS;

const SWEEP_BEHIND_EPS: f64 = -0.0001;
const SWEEP_RADIUS_EPS: f64 = 0.0001;
const SEGMENT_STEP_METERS: f64 = 5.0;

/// Contact point (offset back along the plane normal by sphere radius) and plane normal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SweepHit {
    pub at: [f32; 3],
    pub normal: [f32; 3],
}

/// Tests whether a sphere of `radius` sweeping from `a` to `b` intersects the ground
/// plane fitted through four finite-difference probes (`probe_x`, `probe_y`) around the
/// move midpoint (`Ground_SweepSphere`).
///
/// Uses upward normal `e2.cross(e1)` matching retail `Ground_SweepSphere` and preserves retail
/// `NaN` polarity on the grazing check (`!(fabs(da) > r + 0.0001)`).
pub fn ground_sweep_sphere(
    tiles: &[&[TerrainCell; TILE_CELLS]; 3],
    bounds: &GridBounds,
    a: [f32; 3],
    b: [f32; 3],
    radius: f32,
    probe_x: [f32; 3],
    probe_y: [f32; 3],
) -> Option<SweepHit> {
    let sum = [b[0] + a[0], b[1] + a[1], b[2] + a[2]];
    let mut m = [sum[0] * 0.5_f32, sum[1] * 0.5_f32, sum[2] * 0.5_f32];

    let ha = sample_height(tiles, bounds, a[0], a[1]) as f32;
    let hb = sample_height(tiles, bounds, b[0], b[1]) as f32;
    m[2] = (hb + ha) * 0.5_f32;

    let mut p1 = [m[0] - probe_x[0], m[1] - probe_x[1], m[2] - probe_x[2]];
    let mut p2 = [probe_y[0] + m[0], m[1] + probe_y[1], probe_y[2] + m[2]];
    let mut p3 = [probe_x[0] + m[0], m[1] + probe_x[1], probe_x[2] + m[2]];
    let mut p4 = [m[0] - probe_y[0], m[1] - probe_y[1], m[2] - probe_y[2]];

    p1[2] = sample_height(tiles, bounds, p1[0], p1[1]) as f32;
    p2[2] = sample_height(tiles, bounds, p2[0], p2[1]) as f32;
    p3[2] = sample_height(tiles, bounds, p3[0], p3[1]) as f32;
    p4[2] = sample_height(tiles, bounds, p4[0], p4[1]) as f32;

    let e1 = [p1[0] - p3[0], p1[1] - p3[1], p1[2] - p3[2]];
    let e2 = [p2[0] - p4[0], p2[1] - p4[1], p2[2] - p4[2]];
    // Upward ground normal: e2 x e1 (NOT e1 x e2).
    let nr = [
        e1[2] * e2[1] - e1[1] * e2[2],
        e1[0] * e2[2] - e2[0] * e1[2],
        e2[0] * e1[1] - e1[0] * e2[1],
    ];
    let len_sq = ((nr[0] as f64) * (nr[0] as f64) + (nr[1] as f64) * (nr[1] as f64))
        + (nr[2] as f64) * (nr[2] as f64);
    let len = openkor_math::safe_sqrt(len_sq) as f32;
    let nn = [
        ((nr[0] as f64) / (len as f64)) as f32,
        ((nr[1] as f64) / (len as f64)) as f32,
        ((nr[2] as f64) / (len as f64)) as f32,
    ];

    let d = -((m[1] as f64) * (nn[1] as f64)
        + (m[0] as f64) * (nn[0] as f64)
        + (nn[2] as f64) * (m[2] as f64));
    let da = ((nn[0] as f64) * (a[0] as f64)
        + (nn[1] as f64) * (a[1] as f64)
        + (nn[2] as f64) * (a[2] as f64)
        + d) as f32;
    let db = ((b[2] as f64) * (nn[2] as f64)
        + (b[1] as f64) * (nn[1] as f64)
        + (b[0] as f64) * (nn[0] as f64)
        + d) as f32;

    if (da as f64) < SWEEP_BEHIND_EPS {
        return None;
    }

    let re = (radius as f64) + SWEEP_RADIUS_EPS;
    if (da as f64).abs() > re {
        if (da as f64) > re && (radius as f64) - SWEEP_RADIUS_EPS > (db as f64) {
            let t = ((da - radius) / (da - db)).clamp(0.0_f32, 1.0_f32);
            let bt = Vec3::new(b[0] * t, b[1] * t, b[2] * t);
            let at2 = Vec3::new(a[0], a[1], a[2]) * (1.0_f32 - t);
            let w = at2 + bt;
            let nn_v = Vec3::new(nn[0], nn[1], nn[2]);
            let at_v = w - nn_v * radius;
            Some(SweepHit {
                at: [at_v.x, at_v.y, at_v.z],
                normal: nn,
            })
        } else {
            None
        }
    } else {
        // Includes NaN (`!(fabs(da) > re)`), matching retail `Ground_SweepSphere`.
        let at = [
            a[0] - radius * nn[0],
            a[1] - radius * nn[1],
            a[2] - radius * nn[2],
        ];
        Some(SweepHit { at, normal: nn })
    }
}

/// Tests segment `a`→`b` against the terrain in 5-meter sub-segments plus the tail
/// segment (`Terrain_SegmentHits`), returning the first hit.
pub fn segment_hits(
    tiles: &[&[TerrainCell; TILE_CELLS]; 3],
    bounds: &GridBounds,
    a: [f32; 3],
    b: [f32; 3],
    radius: f32,
    probe_x: [f32; 3],
    probe_y: [f32; 3],
) -> Option<SweepHit> {
    let v = Vec3::new(
        ((b[0] as f64) - (a[0] as f64)) as f32,
        ((b[1] as f64) - (a[1] as f64)) as f32,
        ((b[2] as f64) - (a[2] as f64)) as f32,
    );
    let steps_f = v.length() / SEGMENT_STEP_METERS;
    let n = if steps_f.is_finite() && steps_f >= 1.0 {
        (steps_f as i32).max(0) as u32
    } else {
        0
    };
    let dn = v.normalized();
    let sx = ((dn.x as f64) * SEGMENT_STEP_METERS) as f32;
    let sy = ((dn.y as f64) * SEGMENT_STEP_METERS) as f32;
    let sz = ((dn.z as f64) * SEGMENT_STEP_METERS) as f32;

    let mut pb = a;
    for i in 0..n {
        let t = i as f64;
        let x = ((sx as f64) * t) as f32;
        let y = ((sy as f64) * t) as f32;
        let z = (sz as f64) * t;
        let pa = [
            ((x as f64) + (a[0] as f64)) as f32,
            ((y as f64) + (a[1] as f64)) as f32,
            (z + (a[2] as f64)) as f32,
        ];

        let t1 = (i + 1) as f64;
        let x1 = ((sx as f64) * t1) as f32;
        let y1 = ((sy as f64) * t1) as f32;
        let z1 = (sz as f64) * t1;
        pb = [
            ((x1 as f64) + (a[0] as f64)) as f32,
            ((y1 as f64) + (a[1] as f64)) as f32,
            (z1 + (a[2] as f64)) as f32,
        ];

        if let Some(hit) = ground_sweep_sphere(tiles, bounds, pa, pb, radius, probe_x, probe_y) {
            return Some(hit);
        }
    }

    ground_sweep_sphere(tiles, bounds, pb, b, radius, probe_x, probe_y)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_tiles(height: f32) -> (Vec<TerrainCell>, Vec<TerrainCell>, Vec<TerrainCell>) {
        let cell = TerrainCell {
            height,
            normal: [0.0, 0.0, 1.0],
        };
        (
            vec![cell; TILE_CELLS],
            vec![cell; TILE_CELLS],
            vec![cell; TILE_CELLS],
        )
    }

    #[test]
    fn ground_sweep_sphere_handles_retail_probes_grazing_behind_and_zero_probes() {
        let (t0, t1, t2) = flat_tiles(100.0);
        let tiles: [&[TerrainCell; TILE_CELLS]; 3] = [
            t0.as_slice().try_into().unwrap(),
            t1.as_slice().try_into().unwrap(),
            t2.as_slice().try_into().unwrap(),
        ];
        let bounds = GridBounds {
            origin_x: 0.0,
            max_x: 200.0,
            origin_y: 0.0,
            max_y: 200.0,
            scale_x: 1.0,
            scale_y: 1.0,
        };
        let px = [0.1_f32, 0.0, 0.0];
        let py = [0.0, 0.1_f32, 0.0];

        // Downward penetration onto flat z = 100 plane with radius 2.0
        let hit = ground_sweep_sphere(
            &tiles,
            &bounds,
            [50.0, 50.0, 110.0],
            [50.0, 50.0, 95.0],
            2.0,
            px,
            py,
        )
        .expect("expected penetration hit");
        assert_eq!(hit.normal, [0.0, 0.0, 1.0]);
        assert!((hit.at[2] - 100.0).abs() < 1e-4);

        // Grazing at distance <= r + 0.0001 hits immediately at A - r * n
        let graze = ground_sweep_sphere(
            &tiles,
            &bounds,
            [50.0, 50.0, 102.0],
            [50.0, 50.0, 105.0],
            2.0,
            px,
            py,
        )
        .expect("expected grazing hit");
        assert_eq!(graze.normal, [0.0, 0.0, 1.0]);
        assert!((graze.at[2] - 100.0).abs() < 1e-4);

        // Starting behind plane (da < -0.0001) returns None
        assert!(
            ground_sweep_sphere(
                &tiles,
                &bounds,
                [50.0, 50.0, 99.0],
                [50.0, 50.0, 105.0],
                2.0,
                px,
                py
            )
            .is_none()
        );

        // Staying above ground returns None
        assert!(
            ground_sweep_sphere(
                &tiles,
                &bounds,
                [50.0, 50.0, 110.0],
                [50.0, 50.0, 105.0],
                2.0,
                px,
                py
            )
            .is_none()
        );

        // Zero probes (original parity) produce NaN normal and grazing hit
        let zero_hit = ground_sweep_sphere(
            &tiles,
            &bounds,
            [50.0, 50.0, 110.0],
            [50.0, 50.0, 95.0],
            2.0,
            [0.0; 3],
            [0.0; 3],
        )
        .expect("zero probes yield NaN grazing hit per retail Ground_SweepSphere");
        assert!(zero_hit.normal.iter().all(|c| c.is_nan()));
    }

    #[test]
    fn segment_hits_steps_in_5m_chunks_and_terminates_safely_on_nan() {
        let (t0, t1, t2) = flat_tiles(100.0);
        let tiles: [&[TerrainCell; TILE_CELLS]; 3] = [
            t0.as_slice().try_into().unwrap(),
            t1.as_slice().try_into().unwrap(),
            t2.as_slice().try_into().unwrap(),
        ];
        let bounds = GridBounds {
            origin_x: 0.0,
            max_x: 200.0,
            origin_y: 0.0,
            max_y: 200.0,
            scale_x: 1.0,
            scale_y: 1.0,
        };
        let px = [0.1_f32, 0.0, 0.0];
        let py = [0.0, 0.1_f32, 0.0];

        // 18-meter diagonal descent -> hits on 3rd/4th 5m step
        let hit = segment_hits(
            &tiles,
            &bounds,
            [20.0, 20.0, 112.0],
            [32.0, 20.0, 98.0],
            1.5,
            px,
            py,
        )
        .expect("expected multi-step segment hit");
        assert_eq!(hit.normal, [0.0, 0.0, 1.0]);
        assert!((hit.at[2] - 100.0).abs() < 1e-4);

        // Clean miss well above ground returns None across multi-step segment
        assert!(
            segment_hits(
                &tiles,
                &bounds,
                [20.0, 20.0, 120.0],
                [40.0, 20.0, 115.0],
                1.5,
                px,
                py,
            )
            .is_none()
        );

        // NaN endpoints terminate immediately without huge step loop
        let nan_hit = segment_hits(
            &tiles,
            &bounds,
            [f32::NAN, 20.0, 110.0],
            [30.0, 20.0, 90.0],
            1.0,
            px,
            py,
        );
        assert!(nan_hit.is_some());
    }
}
