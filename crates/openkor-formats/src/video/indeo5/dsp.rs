//! Integer DSP routines for Indeo 5: inverse Slant 8x8/4x4, DC transforms, 5/3 wavelet recomposition, and half-pel MC.

#[inline]
fn slant_bfly(s1: i32, s2: i32) -> (i32, i32) {
    (s1.wrapping_add(s2), s1.wrapping_sub(s2))
}

#[inline]
fn ireflect(s1: i32, s2: i32) -> (i32, i32) {
    let o1 = (s1.wrapping_add(s2.wrapping_mul(2)).wrapping_add(2) >> 2).wrapping_add(s1);
    let o2 = (s1.wrapping_mul(2).wrapping_sub(s2).wrapping_add(2) >> 2).wrapping_sub(s2);
    (o1, o2)
}

#[inline]
fn slant_part4(s1: i32, s2: i32) -> (i32, i32) {
    let o1 = s2.wrapping_add(s1.wrapping_mul(4).wrapping_sub(s2).wrapping_add(4) >> 3);
    let o2 = s1.wrapping_add(
        s1.wrapping_neg()
            .wrapping_sub(s2.wrapping_mul(4))
            .wrapping_add(4)
            >> 3,
    );
    (o1, o2)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn inv_slant8(s1: i32, s4: i32, s8: i32, s5: i32, s2: i32, s6: i32, s3: i32, s7: i32) -> [i32; 8] {
    let (t4, t5) = slant_part4(s4, s5);

    let (t1, t5) = slant_bfly(s1, t5);
    let (t2, t6) = slant_bfly(s2, s6);
    let (t7, t3) = slant_bfly(s7, s3);
    let (t4, t8) = slant_bfly(t4, s8);

    let (t1, t2) = slant_bfly(t1, t2);
    let (t4, t3) = ireflect(t4, t3);
    let (t5, t6) = slant_bfly(t5, t6);
    let (t8, t7) = ireflect(t8, t7);

    let (t1, t4) = slant_bfly(t1, t4);
    let (t2, t3) = slant_bfly(t2, t3);
    let (t5, t8) = slant_bfly(t5, t8);
    let (t6, t7) = slant_bfly(t6, t7);

    [t1, t2, t3, t4, t5, t6, t7, t8]
}

#[inline]
fn inv_slant4(s1: i32, s4: i32, s2: i32, s3: i32) -> [i32; 4] {
    let (t1, t2) = slant_bfly(s1, s2);
    let (t4, t3) = ireflect(s4, s3);
    let (t1, t4) = slant_bfly(t1, t4);
    let (t2, t3) = slant_bfly(t2, t3);
    [t1, t2, t3, t4]
}

#[inline]
fn comp_half(x: i32) -> i16 {
    (x.wrapping_add(1) >> 1) as i16
}

/// 2D inverse Slant 8x8 transform.
pub(crate) fn inverse_slant_8x8(
    input: &[i32; 64],
    out: &mut [i16],
    offs: usize,
    pitch: usize,
    col_flags: &[u8; 8],
) {
    let mut tmp = [0i32; 64];
    for c in 0..8 {
        if col_flags[c] != 0 {
            let d = inv_slant8(
                input[c],
                input[c + 8],
                input[c + 16],
                input[c + 24],
                input[c + 32],
                input[c + 40],
                input[c + 48],
                input[c + 56],
            );
            for r in 0..8 {
                tmp[r * 8 + c] = d[r];
            }
        }
    }

    for r in 0..8 {
        let row_in = &tmp[r * 8..r * 8 + 8];
        let row_out = &mut out[offs + r * pitch..offs + r * pitch + 8];
        if row_in.iter().all(|&v| v == 0) {
            row_out.fill(0);
        } else {
            let d = inv_slant8(
                row_in[0], row_in[1], row_in[2], row_in[3], row_in[4], row_in[5], row_in[6],
                row_in[7],
            );
            for c in 0..8 {
                row_out[c] = comp_half(d[c]);
            }
        }
    }
}

/// 2D inverse Slant 4x4 transform.
pub(crate) fn inverse_slant_4x4(
    input: &[i32; 64],
    out: &mut [i16],
    offs: usize,
    pitch: usize,
    col_flags: &[u8; 8],
) {
    let mut tmp = [0i32; 16];
    for c in 0..4 {
        if col_flags[c] != 0 {
            let d = inv_slant4(input[c], input[c + 4], input[c + 8], input[c + 12]);
            for r in 0..4 {
                tmp[r * 4 + c] = d[r];
            }
        }
    }

    for r in 0..4 {
        let row_in = &tmp[r * 4..r * 4 + 4];
        let row_out = &mut out[offs + r * pitch..offs + r * pitch + 4];
        if row_in.iter().all(|&v| v == 0) {
            row_out.fill(0);
        } else {
            let d = inv_slant4(row_in[0], row_in[1], row_in[2], row_in[3]);
            for c in 0..4 {
                row_out[c] = comp_half(d[c]);
            }
        }
    }
}

/// 1D row-only inverse Slant 8x8 transform (band 1 in 4-band wavelet mode).
pub(crate) fn row_slant_8x8(input: &[i32; 64], out: &mut [i16], offs: usize, pitch: usize) {
    for r in 0..8 {
        let row_in = &input[r * 8..r * 8 + 8];
        let row_out = &mut out[offs + r * pitch..offs + r * pitch + 8];
        if row_in.iter().all(|&v| v == 0) {
            row_out.fill(0);
        } else {
            let d = inv_slant8(
                row_in[0], row_in[1], row_in[2], row_in[3], row_in[4], row_in[5], row_in[6],
                row_in[7],
            );
            for c in 0..8 {
                row_out[c] = comp_half(d[c]);
            }
        }
    }
}

/// 1D column-only inverse Slant 8x8 transform (band 2 in 4-band wavelet mode).
pub(crate) fn col_slant_8x8(
    input: &[i32; 64],
    out: &mut [i16],
    offs: usize,
    pitch: usize,
    col_flags: &[u8; 8],
) {
    for c in 0..8 {
        if col_flags[c] != 0 {
            let d = inv_slant8(
                input[c],
                input[c + 8],
                input[c + 16],
                input[c + 24],
                input[c + 32],
                input[c + 40],
                input[c + 48],
                input[c + 56],
            );
            for r in 0..8 {
                out[offs + r * pitch + c] = comp_half(d[r]);
            }
        } else {
            for r in 0..8 {
                out[offs + r * pitch + c] = 0;
            }
        }
    }
}

/// Direct pixel copy for 8x8 HH wavelet band (band 3).
pub(crate) fn put_pixels_8x8(input: &[i32; 64], out: &mut [i16], offs: usize, pitch: usize) {
    for r in 0..8 {
        for c in 0..8 {
            out[offs + r * pitch + c] = input[r * 8 + c] as i16;
        }
    }
}

/// DC-only 2D Slant fill (`(dc + 1) >> 1`).
pub(crate) fn dc_slant_2d(dc: i32, out: &mut [i16], offs: usize, pitch: usize, blk_size: usize) {
    let v = comp_half(dc);
    for r in 0..blk_size {
        out[offs + r * pitch..offs + r * pitch + blk_size].fill(v);
    }
}

/// DC-only 1D row Slant fill.
pub(crate) fn dc_row_slant(dc: i32, out: &mut [i16], offs: usize, pitch: usize, blk_size: usize) {
    let v = comp_half(dc);
    out[offs..offs + blk_size].fill(v);
    for r in 1..blk_size {
        out[offs + r * pitch..offs + r * pitch + blk_size].fill(0);
    }
}

/// DC-only 1D column Slant fill.
pub(crate) fn dc_col_slant(dc: i32, out: &mut [i16], offs: usize, pitch: usize, blk_size: usize) {
    let v = comp_half(dc);
    for r in 0..blk_size {
        let row = &mut out[offs + r * pitch..offs + r * pitch + blk_size];
        row[0] = v;
        row[1..].fill(0);
    }
}

/// DC-only pixel fill for HH band 3.
pub(crate) fn put_dc_pixel_8x8(dc: i32, out: &mut [i16], offs: usize, pitch: usize) {
    out[offs] = dc as i16;
    out[offs + 1..offs + 8].fill(0);
    for r in 1..8 {
        out[offs + r * pitch..offs + r * pitch + 8].fill(0);
    }
}

/// Motion compensation (`8x8` or `4x4`) with optional delta addition and half-pel interpolation.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mc_block(
    buf: &mut [i16],
    dst_offs: usize,
    ref_buf: &[i16],
    ref_offs: usize,
    pitch: usize,
    size: usize,
    mc_type: u8,
    add_delta: bool,
) {
    for r in 0..size {
        let d_row = dst_offs + r * pitch;
        let s_row = ref_offs + r * pitch;
        match mc_type {
            0 => {
                for c in 0..size {
                    let v = ref_buf[s_row + c];
                    if add_delta {
                        buf[d_row + c] = buf[d_row + c].wrapping_add(v);
                    } else {
                        buf[d_row + c] = v;
                    }
                }
            }
            1 => {
                for c in 0..size {
                    let v =
                        ((ref_buf[s_row + c] as i32 + ref_buf[s_row + c + 1] as i32) >> 1) as i16;
                    if add_delta {
                        buf[d_row + c] = buf[d_row + c].wrapping_add(v);
                    } else {
                        buf[d_row + c] = v;
                    }
                }
            }
            2 => {
                let s_next = s_row + pitch;
                for c in 0..size {
                    let v = ((ref_buf[s_row + c] as i32 + ref_buf[s_next + c] as i32) >> 1) as i16;
                    if add_delta {
                        buf[d_row + c] = buf[d_row + c].wrapping_add(v);
                    } else {
                        buf[d_row + c] = v;
                    }
                }
            }
            _ => {
                let s_next = s_row + pitch;
                for c in 0..size {
                    let v = ((ref_buf[s_row + c] as i32
                        + ref_buf[s_row + c + 1] as i32
                        + ref_buf[s_next + c] as i32
                        + ref_buf[s_next + c + 1] as i32)
                        >> 2) as i16;
                    if add_delta {
                        buf[d_row + c] = buf[d_row + c].wrapping_add(v);
                    } else {
                        buf[d_row + c] = v;
                    }
                }
            }
        }
    }
}

/// 5/3 inverse wavelet recomposition combining 4 half-resolution bands (`LL`, `HL`, `LH`, `HH`)
/// into a full-resolution `u8` plane biased by `+128`.
pub(crate) fn recompose_53(
    bands: [&[i16]; 4],
    band_pitch: usize,
    width: usize,
    height: usize,
    dst: &mut [u8],
) {
    let half_w = width.div_ceil(2);
    let half_h = height.div_ceil(2);
    let get = |b: usize, x: usize, y: usize| -> i32 {
        let cx = x.min(half_w.saturating_sub(1));
        let cy = y.min(half_h.saturating_sub(1));
        bands[b][cy * band_pitch + cx] as i32
    };

    for (by, y) in (0..height).step_by(2).enumerate() {
        let ym1 = by.saturating_sub(1);
        let yp1 = (by + 1).min(half_h.saturating_sub(1));

        let mut b0_1 = get(0, 0, by);
        let mut b0_2 = get(0, 0, yp1);

        let mut b1_1 = get(1, 0, ym1);
        let mut b1_2 = get(1, 0, by);
        let mut b1_3 = b1_1 - b1_2 * 6 + get(1, 0, yp1);

        let mut b2_2 = get(2, 0, by);
        let mut b2_3 = b2_2;
        let mut b2_5 = get(2, 0, yp1);
        let mut b2_6 = b2_5;

        let mut b3_2 = get(3, 0, ym1);
        let mut b3_3 = b3_2;
        let mut b3_5 = get(3, 0, by);
        let mut b3_6 = b3_5;
        let mut b3_8 = b3_2 - b3_5 * 6 + get(3, 0, yp1);
        let mut b3_9 = b3_8;

        for (bx, x) in (0..width).step_by(2).enumerate() {
            let xp1 = (bx + 1).min(half_w.saturating_sub(1));

            let b2_1 = b2_2;
            b2_2 = b2_3;
            let b2_4 = b2_5;
            b2_5 = b2_6;

            let b3_1 = b3_2;
            b3_2 = b3_3;
            let b3_4 = b3_5;
            b3_5 = b3_6;
            let b3_7 = b3_8;
            b3_8 = b3_9;

            // LL band
            let tmp0 = b0_1;
            let tmp2 = b0_2;
            b0_1 = get(0, xp1, by);
            b0_2 = get(0, xp1, yp1);
            let tmp1 = tmp0 + b0_1;
            let mut p0 = tmp0 * 16;
            let mut p1 = tmp1 * 8;
            let mut p2 = (tmp0 + tmp2) * 8;
            let mut p3 = (tmp1 + tmp2 + b0_2) * 4;

            // HL band
            let tmp0 = b1_2;
            let tmp1 = b1_1;
            b1_2 = get(1, xp1, by);
            b1_1 = get(1, xp1, ym1);
            let tmp2 = b1_3;
            b1_3 = b1_1 - b1_2 * 6 + get(1, xp1, yp1);
            p0 += (tmp0 + tmp1) * 8;
            p1 += (tmp0 + tmp1 + b1_1 + b1_2) * 4;
            p2 += tmp2 * 4;
            p3 += (tmp2 + b1_3) * 2;

            // LH band
            b2_3 = get(2, xp1, by);
            b2_6 = get(2, xp1, yp1);
            let tmp0 = b2_1 + b2_2;
            let tmp1 = b2_1 - b2_2 * 6 + b2_3;
            p0 += tmp0 * 8;
            p1 += tmp1 * 4;
            p2 += (tmp0 + b2_4 + b2_5) * 4;
            p3 += (tmp1 + b2_4 - b2_5 * 6 + b2_6) * 2;

            // HH band
            b3_6 = get(3, xp1, by);
            b3_3 = get(3, xp1, ym1);
            let tmp0 = b3_1 + b3_4;
            let tmp1 = b3_2 + b3_5;
            let tmp2 = b3_3 + b3_6;
            b3_9 = b3_3 - b3_6 * 6 + get(3, xp1, yp1);
            p0 += (tmp0 + tmp1) * 4;
            p1 += (tmp0 - tmp1 * 6 + tmp2) * 2;
            p2 += (b3_7 + b3_8) * 2;
            p3 += b3_7 - b3_8 * 6 + b3_9;

            dst[y * width + x] = ((p0 >> 6) + 128).clamp(0, 255) as u8;
            if x + 1 < width {
                dst[y * width + x + 1] = ((p1 >> 6) + 128).clamp(0, 255) as u8;
            }
            if y + 1 < height {
                dst[(y + 1) * width + x] = ((p2 >> 6) + 128).clamp(0, 255) as u8;
                if x + 1 < width {
                    dst[(y + 1) * width + x + 1] = ((p3 >> 6) + 128).clamp(0, 255) as u8;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_slant_dc_matches_dc_fill() {
        let mut input = [0i32; 64];
        input[0] = 64;
        let col_flags = [1, 0, 0, 0, 0, 0, 0, 0];

        let mut out_full = [0i16; 64];
        inverse_slant_8x8(&input, &mut out_full, 0, 8, &col_flags);

        let mut out_dc = [0i16; 64];
        dc_slant_2d(64, &mut out_dc, 0, 8, 8);
        assert_eq!(out_full, out_dc);
        assert!(out_full.iter().all(|&v| v == 32));

        let mut out_4_full = [0i16; 16];
        inverse_slant_4x4(&input, &mut out_4_full, 0, 4, &col_flags);
        let mut out_4_dc = [0i16; 16];
        dc_slant_2d(64, &mut out_4_dc, 0, 4, 4);
        assert_eq!(out_4_full, out_4_dc);
    }

    #[test]
    fn halfpel_mc_interpolates_and_adds_delta() {
        let ref_buf = [
            10i16, 20, 30, 40, 50, 30, 40, 50, 60, 70, 50, 60, 70, 80, 90, 70, 80, 90, 100, 110,
            90, 100, 110, 120, 130,
        ];
        let mut dst = [1i16; 25];
        mc_block(&mut dst, 0, &ref_buf, 0, 5, 4, 3, true);
        // (10 + 20 + 30 + 40) >> 2 = 25, plus delta 1 = 26
        assert_eq!(dst[0], 26);
        // (20 + 30 + 40 + 50) >> 2 = 35, plus delta 1 = 36
        assert_eq!(dst[1], 36);
    }

    #[test]
    fn recompose_53_constant_ll_band_reconstructs_flat_plane() {
        let ll = [40i16; 4];
        let zero = [0i16; 4];
        let mut out = [0u8; 16];
        recompose_53([&ll, &zero, &zero, &zero], 2, 4, 4, &mut out);
        // (40 * 16) >> 6 = 10, + 128 = 138
        assert!(out.iter().all(|&v| v == 138));
    }

    #[test]
    fn recompose_53_hl_and_lh_bands_preserve_transpose_symmetry() {
        let c = [8i16; 4];
        let zero = [0i16; 4];
        let mut hl_out = [0u8; 16];
        let mut lh_out = [0u8; 16];
        let mut hh_out = [0u8; 16];
        recompose_53([&zero, &c, &zero, &zero], 2, 4, 4, &mut hl_out);
        recompose_53([&zero, &zero, &c, &zero], 2, 4, 4, &mut lh_out);
        recompose_53([&zero, &zero, &zero, &c], 2, 4, 4, &mut hh_out);

        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(
                    hl_out[y * 4 + x],
                    lh_out[x * 4 + y],
                    "HL({x},{y}) must equal LH({y},{x})"
                );
            }
        }
        // Even rows of constant HL=+8 get +16*8/64 = +2 (130), odd rows get -16*8/64 = -2 (126).
        assert_eq!(&hl_out[0..4], &[130, 130, 130, 130]);
        assert_eq!(&hl_out[4..8], &[126, 126, 126, 126]);
        // HH is symmetric under transpose too.
        for y in 0..4 {
            for x in 0..4 {
                assert_eq!(hh_out[y * 4 + x], hh_out[x * 4 + y]);
            }
        }
    }

    #[test]
    fn inverse_slant_handles_extreme_coefficients_without_overflow_panic() {
        let mut input = [i32::MAX / 2; 64];
        input[1] = i32::MIN / 2;
        let col_flags = [1u8; 8];
        let mut out8 = [0i16; 64];
        inverse_slant_8x8(&input, &mut out8, 0, 8, &col_flags);
        let mut out4 = [0i16; 16];
        inverse_slant_4x4(&input, &mut out4, 0, 4, &col_flags);
    }
}
