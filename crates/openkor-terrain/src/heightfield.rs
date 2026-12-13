//! Terrain 257×257 heightfield tile decoding, 771×771 normal synthesis, and 4×4
//! checkered height / bilinear normal surface sampling.

use openkor_math::Vec3;

use crate::tile::{TILE_CELLS, tile_location};

const HEIGHT_SCALE: f32 = f32::from_bits(0x3780_0080); // 1.5259021893143654e-05f (1/65535)
const HEIGHT_BASE: f32 = 474.9_f32; // 0x43ed7333 == 474.8999938964844f
const NORMAL_GRID_STEP: f32 = 3.891_050_6_f32; // 0x407906f9 == 3.8910505771636963f
const LEVEL_NORMAL_NEG: f32 = -0.1_f32; // 0xbdcccccd == -0.10000000149011612f
const LEVEL_NORMAL_POS: f32 = 0.1_f32; // 0x3dcccccd == 0.10000000149011612f
const RAND_INV_32767: f32 = f32::from_bits(0x3800_0100); // 3.0518509447574615e-05f (1/32767)
const OUTSIDE_HEIGHT: f64 = 450.0;
const CELL_STEP: f64 = 4.0;
const NORMAL_GRID_DIM: u32 = 771;

/// Single 257×257 terrain tile sample (`TerrainCell`: height + normal).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct TerrainCell {
    pub height: f32,
    pub normal: [f32; 3],
}

/// World-space bounds and cell scales of a `TerrainGrid` used for surface queries.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GridBounds {
    pub origin_x: f32,
    pub max_x: f32,
    pub origin_y: f32,
    pub max_y: f32,
    pub scale_x: f32,
    pub scale_y: f32,
}

/// Decodes one 16-bit tile height sample (`Tile_ReadHeights`).
#[inline]
pub fn decode_tile_height(raw: u16) -> f32 {
    ((((raw as f64) * (HEIGHT_SCALE as f64) - 0.5_f64) * 100.0_f64) + (HEIGHT_BASE as f64)) as f32
}

/// Decodes all 257×257 16-bit tile heights into `cells[..].height` (`Tile_ReadHeights`).
pub fn decode_tile_heights(raw: &[u16; TILE_CELLS], cells: &mut [TerrainCell; TILE_CELLS]) {
    for (dst, &sample) in cells.iter_mut().zip(raw.iter()) {
        dst.height = decode_tile_height(sample);
    }
}

#[inline]
fn height_at_mut(tiles: &[&mut [TerrainCell; TILE_CELLS]; 3], x: u32, y: u32) -> f32 {
    let loc = tile_location(x, y);
    tiles[loc.tile_index][loc.cell_offset].height
}

#[inline]
fn height_at(tiles: &[&[TerrainCell; TILE_CELLS]; 3], x: u32, y: u32) -> f32 {
    let loc = tile_location(x, y);
    tiles[loc.tile_index][loc.cell_offset].height
}

#[inline]
fn normal_at(tiles: &[&[TerrainCell; TILE_CELLS]; 3], x: u32, y: u32) -> [f32; 3] {
    let loc = tile_location(x, y);
    tiles[loc.tile_index][loc.cell_offset].normal
}

/// Computes neighbor-slope normals over the 771×771 grid (`Terrain_ReadTiles`), applying
/// small random tilts via `rng_next` (15-bit host PRNG) to nearly-level normals.
///
/// MUST execute in strict `(i = 0..771, j = 0..771)` sequential order because 3×3 tile
/// addressing maps 594,441 coordinates onto 198,147 unique cells (last write wins) and
/// PRNG draws depend on traversal order.
pub fn compute_tile_normals(
    tiles: &mut [&mut [TerrainCell; TILE_CELLS]; 3],
    mut rng_next: impl FnMut() -> i32,
) {
    let rand_scale = RAND_INV_32767 as f64;
    for i in 0..NORMAL_GRID_DIM {
        let fi = i as f32;
        let xm = (fi - 1.0_f32) * NORMAL_GRID_STEP;
        let xp = (fi + 1.0_f32) * NORMAL_GRID_STEP;

        for j in 0..NORMAL_GRID_DIM {
            let fj = j as f32;
            let yp = (fj + 1.0_f32) * NORMAL_GRID_STEP;
            let ym = (fj - 1.0_f32) * NORMAL_GRID_STEP;

            let a = if j != 0 {
                let h0 = height_at_mut(tiles, i, j - 1);
                let h1 = height_at_mut(tiles, i, j + 1);
                [0.0_f32, yp - ym, h1 - h0]
            } else {
                let h0 = height_at_mut(tiles, i, 0);
                let h1 = height_at_mut(tiles, i, 1);
                [0.0_f32, yp - ym, h1 - h0]
            };

            let b = if i != 0 {
                let hn = height_at_mut(tiles, i + 1, j);
                let hp = height_at_mut(tiles, i - 1, j);
                [xm - xp, 0.0_f32, hp - hn]
            } else {
                let h1 = height_at_mut(tiles, 1, j);
                let h0 = height_at_mut(tiles, 0, j);
                [xm - xp, 0.0_f32, h0 - h1]
            };

            let n = [
                b[2] * a[1] - b[1] * a[2],
                b[0] * a[2] - a[0] * b[2],
                a[0] * b[1] - b[0] * a[1],
            ];
            let len_sq = ((n[0] as f64) * (n[0] as f64) + (n[1] as f64) * (n[1] as f64))
                + (n[2] as f64) * (n[2] as f64);
            let len = openkor_math::safe_sqrt(len_sq) as f32;
            let mut nn = [
                ((n[0] as f64) / (len as f64)) as f32,
                ((n[1] as f64) / (len as f64)) as f32,
                ((n[2] as f64) / (len as f64)) as f32,
            ];

            if nn[0] > LEVEL_NORMAL_NEG
                && nn[0] < LEVEL_NORMAL_POS
                && nn[1] > LEVEL_NORMAL_NEG
                && nn[1] < LEVEL_NORMAL_POS
            {
                let r1 = ((rng_next() as f64) * rand_scale) as f32;
                nn[0] = ((((rng_next() as f64) * rand_scale) - (r1 as f64)) * 0.5_f64) as f32;
                let r2 = ((rng_next() as f64) * rand_scale) as f32;
                nn[1] = ((((rng_next() as f64) * rand_scale) - (r2 as f64)) * 0.5_f64) as f32;
                let l_sq = ((nn[0] as f64) * (nn[0] as f64) + (nn[1] as f64) * (nn[1] as f64))
                    + (nn[2] as f64) * (nn[2] as f64);
                let l = openkor_math::safe_sqrt(l_sq);
                nn = [
                    ((nn[0] as f64) / l) as f32,
                    ((nn[1] as f64) / l) as f32,
                    ((nn[2] as f64) / l) as f32,
                ];
            }

            let loc = tile_location(i, j);
            tiles[loc.tile_index][loc.cell_offset].normal = nn;
        }
    }
}

/// Samples the terrain height at world `(x, y)` over the 4×4 checkered triangle mesh
/// (`Terrain_HeightAt` / `Grid_HeightAt`), returning `450.0` outside bounds or on `NaN`.
pub fn sample_height(
    tiles: &[&[TerrainCell; TILE_CELLS]; 3],
    bounds: &GridBounds,
    x: f32,
    y: f32,
) -> f64 {
    if !(x < bounds.max_x && x > bounds.origin_x && y < bounds.max_y && y > bounds.origin_y) {
        return OUTSIDE_HEIGHT;
    }

    let u = (((x as f64) - (bounds.origin_x as f64)) / (bounds.scale_x as f64)) as f32;
    let v = (((y as f64) - (bounds.origin_y as f64)) / (bounds.scale_y as f64)) as f32;

    let x0 = (((u as f64) / CELL_STEP).floor() * CELL_STEP) as i32 as u32;
    let y0 = (((v as f64) / CELL_STEP).floor() * CELL_STEP) as i32 as u32;
    let x1 = (((u as f64) / CELL_STEP).ceil() * CELL_STEP) as i32 as u32;
    let y1 = (((v as f64) / CELL_STEP).ceil() * CELL_STEP) as i32 as u32;

    let fu0 = ((u as f64) - (x0 as f64)) / CELL_STEP;
    let fu = fu0 as f32;
    let fv = (((v as f64) - (y0 as f64)) / CELL_STEP) as f32;

    let cross = ((x0 ^ y0) & 4) != 0;
    let tri = if cross {
        if fu0 < 1.0_f64 - (fv as f64) { 2 } else { 3 }
    } else if fu0 < (fv as f64) {
        3
    } else {
        2
    };

    if fv == 0.0 || fv == 1.0 {
        let row_y = if fv == 0.0 { y0 } else { y1 };
        let h0 = height_at(tiles, x0, row_y);
        let h1 = height_at(tiles, x1, row_y);
        return ((h1 as f64) - (h0 as f64)) * (fu as f64) + (h0 as f64);
    }

    let (ha, hb, w, e) = if !cross {
        let ha = height_at(tiles, x0, y0);
        let hb = height_at(tiles, x1, y1);
        if tri == 3 {
            let hc = height_at(tiles, x0, y1);
            let w = (fu as f64) / (fv as f64);
            let e = ((hc as f64) - (ha as f64)) * (fv as f64) + (ha as f64);
            (ha, hb, w, e)
        } else {
            let hc = height_at(tiles, x1, y0);
            let w = ((fu as f64) - (fv as f64)) / (1.0_f64 - (fv as f64));
            let e = ((hb as f64) - (hc as f64)) * (fv as f64) + (hc as f64);
            (ha, hb, w, e)
        }
    } else {
        let ha = height_at(tiles, x1, y0);
        let hb = height_at(tiles, x0, y1);
        if tri == 3 {
            let hc = height_at(tiles, x1, y1);
            let w = ((fv as f64) + (fu as f64) - 1.0_f64) / (fv as f64);
            let e = ((hc as f64) - (ha as f64)) * (fv as f64) + (ha as f64);
            (ha, hb, w, e)
        } else {
            let hc = height_at(tiles, x0, y0);
            let w = (fu as f64) / (1.0_f64 - (fv as f64));
            let e = ((hb as f64) - (hc as f64)) * (fv as f64) + (hc as f64);
            (ha, hb, w, e)
        }
    };

    let ww = w as f32;
    let m = (((hb as f64) - (ha as f64)) * (fv as f64) + (ha as f64)) as f32;
    if (tri == 2 && cross) || (!cross && tri == 3) {
        e + ((m as f64) - e) * (ww as f64)
    } else {
        (m as f64) + (e - (m as f64)) * (ww as f64)
    }
}

/// Bilinearly blends the four surrounding 4×4 grid normals at world `(x, y)` without
/// renormalization (`Terrain_NormalAt`), returning `[0.0, 0.0, 1.0]` outside bounds.
pub fn sample_normal(
    tiles: &[&[TerrainCell; TILE_CELLS]; 3],
    bounds: &GridBounds,
    x: f32,
    y: f32,
) -> [f32; 3] {
    if !(x < bounds.max_x && x > bounds.origin_x && y < bounds.max_y && y > bounds.origin_y) {
        return [0.0, 0.0, 1.0];
    }

    let u = (((x as f64) - (bounds.origin_x as f64)) / (bounds.scale_x as f64)) as f32;
    let v = (((y as f64) - (bounds.origin_y as f64)) / (bounds.scale_y as f64)) as f32;

    let i0 = (((u as f64) / CELL_STEP).floor() * CELL_STEP) as i32 as u32;
    let j0 = (((v as f64) / CELL_STEP).floor() * CELL_STEP) as i32 as u32;
    let i1 = (((u as f64) / CELL_STEP).ceil() * CELL_STEP) as i32 as u32;
    let j1 = (((v as f64) / CELL_STEP).ceil() * CELL_STEP) as i32 as u32;

    let fu = (((u as f64) - (i0 as f64)) / CELL_STEP) as f32;
    let fv = (((v as f64) - (j0 as f64)) / CELL_STEP) as f32;

    let to_v = |n: [f32; 3]| Vec3::new(n[0], n[1], n[2]);
    let n00 = to_v(normal_at(tiles, i0, j0));
    let n10 = to_v(normal_at(tiles, i1, j0));
    let n01 = to_v(normal_at(tiles, i0, j1));
    let n11 = to_v(normal_at(tiles, i1, j1));

    let c = (n10 - n00) * fu + n00;
    let f = n01 + (n11 - n01) * fu;
    let r = c + (f - c) * fv;
    [r.x, r.y, r.z]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_tile_vecs() -> (Vec<TerrainCell>, Vec<TerrainCell>, Vec<TerrainCell>) {
        (
            vec![TerrainCell::default(); TILE_CELLS],
            vec![TerrainCell::default(); TILE_CELLS],
            vec![TerrainCell::default(); TILE_CELLS],
        )
    }

    fn as_tile_refs<'a>(
        t0: &'a [TerrainCell],
        t1: &'a [TerrainCell],
        t2: &'a [TerrainCell],
    ) -> [&'a [TerrainCell; TILE_CELLS]; 3] {
        [
            t0.try_into().unwrap(),
            t1.try_into().unwrap(),
            t2.try_into().unwrap(),
        ]
    }

    #[test]
    fn decode_tile_heights_matches_endpoints_and_midpoint() {
        assert!((decode_tile_height(0) - 424.9).abs() < 1e-4);
        assert!((decode_tile_height(65535) - 524.9).abs() < 1e-4);
        let raw = vec![32768u16; TILE_CELLS];
        let mut cells = vec![TerrainCell::default(); TILE_CELLS];
        decode_tile_heights(
            raw.as_slice().try_into().unwrap(),
            cells.as_mut_slice().try_into().unwrap(),
        );
        assert!((cells[0].height - 474.9).abs() < 1e-2);
        assert_eq!(cells[0].height, cells[TILE_CELLS - 1].height);
    }

    #[test]
    fn sample_height_covers_both_diagonals_row_edges_and_outside_nan() {
        let (mut t0, mut t1, mut t2) = make_tile_vecs();
        let bounds = GridBounds {
            origin_x: 0.0,
            max_x: 100.0,
            origin_y: 0.0,
            max_y: 100.0,
            scale_x: 1.0,
            scale_y: 1.0,
        };
        // Cell (0,0)-(4,4): diag=0 (`((0 ^ 0) & 4) == 0`), cell (4,0)-(8,4): diag=1
        let set_h = |t0: &mut [TerrainCell],
                     t1: &mut [TerrainCell],
                     t2: &mut [TerrainCell],
                     x: u32,
                     y: u32,
                     h: f32| {
            let loc = tile_location(x, y);
            match loc.tile_index {
                0 => t0[loc.cell_offset].height = h,
                1 => t1[loc.cell_offset].height = h,
                _ => t2[loc.cell_offset].height = h,
            }
        };
        // Plane z = 10 + 2*x + 3*y over (0..8, 0..4) — exact linear surface must reproduce identically
        for x in [0u32, 4, 8] {
            for y in [0u32, 4] {
                set_h(
                    &mut t0,
                    &mut t1,
                    &mut t2,
                    x,
                    y,
                    10.0 + 2.0 * (x as f32) + 3.0 * (y as f32),
                );
            }
        }
        let tiles = as_tile_refs(&t0, &t1, &t2);

        // Outside bounds and NaN return 450.0
        assert_eq!(sample_height(&tiles, &bounds, 0.0, 1.0), 450.0);
        assert_eq!(sample_height(&tiles, &bounds, 100.0, 1.0), 450.0);
        assert_eq!(sample_height(&tiles, &bounds, f32::NAN, 1.0), 450.0);

        // Row edge fv == 0.0 (y = 4.0 -> y0 = 4, y1 = 4, fv = 0)
        assert!((sample_height(&tiles, &bounds, 2.0, 4.0) - 26.0).abs() < 1e-6);

        // diag == 0: tri == 3 (fu < fv) and tri == 2 (fu >= fv)
        assert!((sample_height(&tiles, &bounds, 1.0, 3.0) - 21.0).abs() < 1e-6);
        assert!((sample_height(&tiles, &bounds, 3.0, 1.0) - 19.0).abs() < 1e-6);

        // diag == 1: tri == 2 (fu < 1 - fv) and tri == 3 (fu >= 1 - fv)
        assert!((sample_height(&tiles, &bounds, 5.0, 1.0) - 23.0).abs() < 1e-6);
        assert!((sample_height(&tiles, &bounds, 7.0, 3.0) - 33.0).abs() < 1e-6);
    }

    #[test]
    fn sample_normal_blends_without_renormalizing_and_handles_outside() {
        let (mut t0, mut t1, mut t2) = make_tile_vecs();
        let bounds = GridBounds {
            origin_x: 0.0,
            max_x: 100.0,
            origin_y: 0.0,
            max_y: 100.0,
            scale_x: 1.0,
            scale_y: 1.0,
        };
        let set_n = |t0: &mut [TerrainCell],
                     t1: &mut [TerrainCell],
                     t2: &mut [TerrainCell],
                     x: u32,
                     y: u32,
                     n: [f32; 3]| {
            let loc = tile_location(x, y);
            match loc.tile_index {
                0 => t0[loc.cell_offset].normal = n,
                1 => t1[loc.cell_offset].normal = n,
                _ => t2[loc.cell_offset].normal = n,
            }
        };
        set_n(&mut t0, &mut t1, &mut t2, 0, 0, [1.0, 0.0, 0.0]);
        set_n(&mut t0, &mut t1, &mut t2, 4, 0, [0.0, 1.0, 0.0]);
        set_n(&mut t0, &mut t1, &mut t2, 0, 4, [0.0, 0.0, 1.0]);
        set_n(&mut t0, &mut t1, &mut t2, 4, 4, [0.0, 0.0, 1.0]);
        let tiles = as_tile_refs(&t0, &t1, &t2);

        assert_eq!(sample_normal(&tiles, &bounds, -1.0, 2.0), [0.0, 0.0, 1.0]);
        assert_eq!(
            sample_normal(&tiles, &bounds, f32::NAN, 2.0),
            [0.0, 0.0, 1.0]
        );
        let mid = sample_normal(&tiles, &bounds, 2.0, 2.0);
        // Average of (1,0,0), (0,1,0), (0,0,1), (0,0,1) = (0.25, 0.25, 0.5), NOT unit length!
        assert_eq!(mid, [0.25, 0.25, 0.5]);
    }

    #[test]
    fn compute_tile_normals_tilts_level_cells_in_strict_order() {
        let (mut t0, mut t1, mut t2) = make_tile_vecs();
        // Flat plane triggers level-normal tilt on every cell (594,441 * 4 PRNG draws)
        let mut rng_calls = 0usize;
        let mut state = 1u32;
        let mut rand15 = || -> i32 {
            rng_calls += 1;
            state = state.wrapping_mul(214_013).wrapping_add(2_531_011);
            ((state >> 16) & 0x7fff) as i32
        };
        {
            let mut planes: [&mut [TerrainCell; TILE_CELLS]; 3] = [
                t0.as_mut_slice().try_into().unwrap(),
                t1.as_mut_slice().try_into().unwrap(),
                t2.as_mut_slice().try_into().unwrap(),
            ];
            compute_tile_normals(&mut planes, &mut rand15);
        }
        assert_eq!(rng_calls, 771 * 771 * 4);
        // Resulting normal must be unit-length and pointing upward (+z)
        let n = t2[0].normal;
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        assert!((len - 1.0).abs() < 1e-5);
        assert!(n[2] > 0.8);
    }

    #[test]
    fn compute_tile_normals_steep_slope_sign_border_wrap_and_aliasing_order() {
        let (mut t0, mut t1, mut t2) = make_tile_vecs();
        // Steep +X ramp in tile 0 (interior of 3x3 center tile), distinct heights in tile 1 & 2.
        for lx in 0..257usize {
            for ly in 0..257usize {
                t0[lx * 257 + ly].height = 400.0 + 20.0 * (lx as f32);
                t1[lx * 257 + ly].height = 600.0;
                t2[lx * 257 + ly].height = 300.0 + 20.0 * (ly as f32);
            }
        }
        // At (0, 0), A.z = h(0,1) - h(0,0) = +20 -> ny < -0.9; at the last aliased pass (514, 514),
        // (514, 513) wraps to tile2[0*257 + 256] (h = 5420) so A.z = 320 - 5420 = -5100 -> ny > +0.9,
        // and (513, 514) -> tile2[256*257 + 0] vs (515, 514) -> tile2[1*257 + 0] (set to 900) gives nx < -0.1.
        t2[257].height = 900.0;

        let mut rng_calls = 0usize;
        {
            let mut planes: [&mut [TerrainCell; TILE_CELLS]; 3] = [
                t0.as_mut_slice().try_into().unwrap(),
                t1.as_mut_slice().try_into().unwrap(),
                t2.as_mut_slice().try_into().unwrap(),
            ];
            compute_tile_normals(&mut planes, || {
                rng_calls += 1;
                16384
            });
        }

        // Steep cells must skip the level-normal PRNG branch!
        assert!(rng_calls < 771 * 771 * 4);

        // Interior of tile0 ((267, 267) -> tile0[10*257 + 10]): +X uphill slope tilts normal toward -X, +Z.
        let n_slope = t0[10 * 257 + 10].normal;
        assert!(
            n_slope[0] < -0.9,
            "expected negative nx for +X uphill, got {:?}",
            n_slope
        );
        assert_eq!(n_slope[1], 0.0);
        assert!(n_slope[2] > 0.1);

        // Border (770, 770) wraps (771, 770) and (770, 771) into tile1 (height 600 vs tile2[256,256] = 5420)
        // producing a steep non-PRNG normal at tile2[256*257 + 256].
        let n_corner = t2[256 * 257 + 256].normal;
        assert!(n_corner[0] > 0.5 && n_corner[1] > 0.5 && n_corner[2] > 0.0);

        // Last-write-wins aliasing on tile2[0]: (514, 514) produces ny > +0.9 (opposite sign of (0,0)) & nx < -0.1.
        let n_alias = t2[0].normal;
        assert!(
            n_alias[0] < -0.1 && n_alias[1] > 0.9,
            "expected (514,514) to overwrite tile2[0], got {:?}",
            n_alias
        );
    }
}
