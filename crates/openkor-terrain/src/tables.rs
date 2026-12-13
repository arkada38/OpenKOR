//! Retail terrain startup constants, degree trigonometry and linear lookup
//! tables, and DirectX/DirectDraw/App error name formatting.

use std::borrow::Cow;

/// Retail single-precision pi approximation (`3.1415999f`, `0x40490ff9`).
pub const PI_RETAIL: f32 = f32::from_bits(0x4049_0ff9);

/// Retail `1.0 / 180.0` factor (`0.0055555556900799274f`, `0x3bb60b61`).
pub const DEG_TO_RAD_FACTOR: f32 = f32::from_bits(0x3bb6_0b61);

/// Retail `2 * PI_RETAIL` (`(PI_RETAIL as f64 + PI_RETAIL as f64) as f32`, `0x40c90ff9`).
pub const TWO_PI_RETAIL: f32 = f32::from_bits(0x40c9_0ff9);

/// Retail water blend height (`((474.89999f - 15.0) - 0.5) as f32`, `0x43e5b333`).
pub const WATER_BLEND_HEIGHT: f32 = f32::from_bits(0x43e5_b333);

/// Retail degrees-per-radian constant (`(180.0 / PI_RETAIL as f64) as f32`, `0x42652ebe`).
pub const DEG_PER_RAD_RETAIL: f32 = f32::from_bits(0x4265_2ebe);

const LINEAR_STEP: f32 = f32::from_bits(0x3c23_d70a); // 0.0099999998f
const LINEAR_SCALE: f32 = f32::from_bits(0x3eaa_aaab); // 0.33333334f

/// Populates the 360-entry retail degree sine table (`Tables_InitSin`).
///
/// Note: retail C++ stores sine values in `g_mc_cosine.v` due to swapped global names.
pub fn fill_sin_table(out: &mut [f32; 360]) {
    let pi = PI_RETAIL as f64;
    let factor = DEG_TO_RAD_FACTOR as f64;
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (((i as f64) * pi) * factor).sin() as f32;
    }
}

/// Populates the 360-entry retail degree cosine table (`Tables_InitCos`).
///
/// Note: retail C++ stores cosine values in `g_mc_sine.v` due to swapped global names.
pub fn fill_cos_table(out: &mut [f32; 360]) {
    let pi = PI_RETAIL as f64;
    let factor = DEG_TO_RAD_FACTOR as f64;
    for (i, slot) in out.iter_mut().enumerate() {
        *slot = (((i as f64) * pi) * factor).cos() as f32;
    }
}

/// Populates the 300-entry linear ramp table (`Tables_InitLinear`).
///
/// Accumulates `x += 0.0099999998f` in `f64` starting from `0.0` before each
/// element, matching retail x87 pre-increment semantics.
pub fn fill_linear_table(out: &mut [f32; 300]) {
    let step = LINEAR_STEP as f64;
    let scale = LINEAR_SCALE as f64;
    let mut x = 0.0_f64;
    for slot in out.iter_mut() {
        x += step;
        *slot = (1.0_f64 - x * scale) as f32;
    }
}

/// Complete sorted 169-entry DirectX/DirectDraw/App error table matching retail
/// `Grd_DxErrorName` (preserving retail typos `D3DERR_MAXTRIX_GETDATA_FAILED`
/// and `DDERR_CONFLICTINGTEXTUREFILTER`).
pub const DX_ERROR_NAMES: &[(u32, &str)] = &[
    (0x0000_0000, "DD_OK"),
    (0x8000_4001, "DDERR_UNSUPPORTED"),
    (0x8000_4005, "DDERR_GENERIC"),
    (0x8004_01F0, "DDERR_NOTINITIALIZED"),
    (0x8007_000E, "DDERR_OUTOFMEMORY"),
    (0x8007_0057, "DDERR_INVALIDPARAMS"),
    (0x8876_0005, "DDERR_ALREADYINITIALIZED"),
    (0x8876_000A, "DDERR_CANNOTATTACHSURFACE"),
    (0x8876_0014, "DDERR_CANNOTDETACHSURFACE"),
    (0x8876_0028, "DDERR_CURRENTLYNOTAVAIL"),
    (0x8876_0037, "DDERR_EXCEPTION"),
    (0x8876_005A, "DDERR_HEIGHTALIGN"),
    (0x8876_005F, "DDERR_INCOMPATIBLEPRIMARY"),
    (0x8876_0064, "DDERR_INVALIDCAPS"),
    (0x8876_006E, "DDERR_INVALIDCLIPLIST"),
    (0x8876_0078, "DDERR_INVALIDMODE"),
    (0x8876_0082, "DDERR_INVALIDOBJECT"),
    (0x8876_0091, "DDERR_INVALIDPIXELFORMAT"),
    (0x8876_0096, "DDERR_INVALIDRECT"),
    (0x8876_00A0, "DDERR_LOCKEDSURFACES"),
    (0x8876_00AA, "DDERR_NO3D"),
    (0x8876_00B4, "DDERR_NOALPHAHW"),
    (0x8876_00CD, "DDERR_NOCLIPLIST"),
    (0x8876_00D2, "DDERR_NOCOLORCONVHW"),
    (0x8876_00D4, "DDERR_NOCOOPERATIVELEVELSET"),
    (0x8876_00D7, "DDERR_NOCOLORKEY"),
    (0x8876_00DC, "DDERR_NOCOLORKEYHW"),
    (0x8876_00DE, "DDERR_NODIRECTDRAWSUPPORT"),
    (0x8876_00E1, "DDERR_NOEXCLUSIVEMODE"),
    (0x8876_00E6, "DDERR_NOFLIPHW"),
    (0x8876_00F0, "DDERR_NOGDI"),
    (0x8876_00FA, "DDERR_NOMIRRORHW"),
    (0x8876_00FF, "DDERR_NOTFOUND"),
    (0x8876_0104, "DDERR_NOOVERLAYHW"),
    (0x8876_0118, "DDERR_NORASTEROPHW"),
    (0x8876_0122, "DDERR_NOROTATIONHW"),
    (0x8876_0136, "DDERR_NOSTRETCHHW"),
    (0x8876_013C, "DDERR_NOT4BITCOLOR"),
    (0x8876_013D, "DDERR_NOT4BITCOLORINDEX"),
    (0x8876_0140, "DDERR_NOT8BITCOLOR"),
    (0x8876_014A, "DDERR_NOTEXTUREHW"),
    (0x8876_014F, "DDERR_NOVSYNCHW"),
    (0x8876_0154, "DDERR_NOZBUFFERHW"),
    (0x8876_015E, "DDERR_NOZOVERLAYHW"),
    (0x8876_0168, "DDERR_OUTOFCAPS"),
    (0x8876_017C, "DDERR_OUTOFVIDEOMEMORY"),
    (0x8876_017E, "DDERR_OVERLAYCANTCLIP"),
    (0x8876_0180, "DDERR_OVERLAYCOLORKEYONLYONEACTIVE"),
    (0x8876_0183, "DDERR_PALETTEBUSY"),
    (0x8876_0190, "DDERR_COLORKEYNOTSET"),
    (0x8876_019A, "DDERR_SURFACEALREADYATTACHED"),
    (0x8876_01A4, "DDERR_SURFACEALREADYDEPENDENT"),
    (0x8876_01AE, "DDERR_SURFACEBUSY"),
    (0x8876_01B3, "DDERR_CANTLOCKSURFACE"),
    (0x8876_01B8, "DDERR_SURFACEISOBSCURED"),
    (0x8876_01C2, "DDERR_SURFACELOST"),
    (0x8876_01CC, "DDERR_SURFACENOTATTACHED"),
    (0x8876_01D6, "DDERR_TOOBIGHEIGHT"),
    (0x8876_01E0, "DDERR_TOOBIGSIZE"),
    (0x8876_01EA, "DDERR_TOOBIGWIDTH"),
    (0x8876_01FE, "DDERR_UNSUPPORTEDFORMAT"),
    (0x8876_0208, "DDERR_UNSUPPORTEDMASK"),
    (0x8876_0219, "DDERR_VERTICALBLANKINPROGRESS"),
    (0x8876_021C, "DDERR_WASSTILLDRAWING"),
    (0x8876_0230, "DDERR_XALIGN"),
    (0x8876_0231, "DDERR_INVALIDDIRECTDRAWGUID"),
    (0x8876_0232, "DDERR_DIRECTDRAWALREADYCREATED"),
    (0x8876_0233, "DDERR_NODIRECTDRAWHW"),
    (0x8876_0234, "DDERR_PRIMARYSURFACEALREADYEXISTS"),
    (0x8876_0235, "DDERR_NOEMULATION"),
    (0x8876_0236, "DDERR_REGIONTOOSMALL"),
    (0x8876_0237, "DDERR_CLIPPERISUSINGHWND"),
    (0x8876_0238, "DDERR_NOCLIPPERATTACHED"),
    (0x8876_0239, "DDERR_NOHWND"),
    (0x8876_023A, "DDERR_HWNDSUBCLASSED"),
    (0x8876_023B, "DDERR_HWNDALREADYSET"),
    (0x8876_023C, "DDERR_NOPALETTEATTACHED"),
    (0x8876_023D, "DDERR_NOPALETTEHW"),
    (0x8876_023E, "DDERR_BLTFASTCANTCLIP"),
    (0x8876_023F, "DDERR_NOBLTHW"),
    (0x8876_0240, "DDERR_NODDROPSHW"),
    (0x8876_0241, "DDERR_OVERLAYNOTVISIBLE"),
    (0x8876_0242, "DDERR_NOOVERLAYDEST"),
    (0x8876_0243, "DDERR_INVALIDPOSITION"),
    (0x8876_0244, "DDERR_NOTAOVERLAYSURFACE"),
    (0x8876_0245, "DDERR_EXCLUSIVEMODEALREADYSET"),
    (0x8876_0246, "DDERR_NOTFLIPPABLE"),
    (0x8876_0247, "DDERR_CANTDUPLICATE"),
    (0x8876_0248, "DDERR_NOTLOCKED"),
    (0x8876_0249, "DDERR_CANTCREATEDC"),
    (0x8876_024A, "DDERR_NODC"),
    (0x8876_024B, "DDERR_WRONGMODE"),
    (0x8876_024C, "DDERR_IMPLICITLYCREATED"),
    (0x8876_024D, "DDERR_NOTPALETTIZED"),
    (0x8876_024E, "DDERR_UNSUPPORTEDMODE"),
    (0x8876_024F, "DDERR_NOMIPMAPHW"),
    (0x8876_0250, "DDERR_INVALIDSURFACETYPE"),
    (0x8876_026C, "DDERR_DCALREADYCREATED"),
    (0x8876_0276, "DDERR_NONONLOCALVIDMEM"),
    (0x8876_0280, "DDERR_CANTPAGELOCK"),
    (0x8876_0294, "DDERR_CANTPAGEUNLOCK"),
    (0x8876_02A8, "DDERR_NOTPAGELOCKED"),
    (0x8876_02B2, "DDERR_MOREDATA"),
    (0x8876_02B7, "DDERR_VIDEONOTACTIVE"),
    (0x8876_02BC, "D3DERR_BADMAJORVERSION"),
    (0x8876_02BD, "D3DERR_BADMINORVERSION"),
    (0x8876_02C1, "D3DERR_INVALID_DEVICE"),
    (0x8876_02C2, "D3DERR_INITFAILED"),
    (0x8876_02C6, "D3DERR_EXECUTE_CREATE_FAILED"),
    (0x8876_02C7, "D3DERR_EXECUTE_DESTROY_FAILED"),
    (0x8876_02C8, "D3DERR_EXECUTE_LOCK_FAILED"),
    (0x8876_02C9, "D3DERR_EXECUTE_UNLOCK_FAILED"),
    (0x8876_02CA, "D3DERR_EXECUTE_LOCKED"),
    (0x8876_02CB, "D3DERR_EXECUTE_NOT_LOCKED"),
    (0x8876_02CC, "D3DERR_EXECUTE_FAILED"),
    (0x8876_02CD, "D3DERR_CLIPPED_FAILED"),
    (0x8876_02D0, "D3DERR_TEXTURE_NO_SUPPORT"),
    (0x8876_02D1, "D3DERR_TEXTURE_CREATE_FAILED"),
    (0x8876_02D2, "D3DERR_TEXTURE_DESTROY_FAILED"),
    (0x8876_02D3, "D3DERR_TEXTURE_LOCK_FAILED"),
    (0x8876_02D4, "D3DERR_TEXTURE_UNLOCK_FAILED"),
    (0x8876_02D5, "D3DERR_LOAD_FAILED"),
    (0x8876_02D6, "D3DERR_SWAP_FAILED"),
    (0x8876_02D7, "D3DERR_TEXTURE_LOCKED"),
    (0x8876_02D8, "D3DERR_TEXTURE_NOT_LOCKED"),
    (0x8876_02D9, "D3DERR_TEXTURE_GETSURF_FAILED"),
    (0x8876_02DA, "D3DERR_MATRIX_CREATE_FAILED"),
    (0x8876_02DB, "D3DERR_MATRIX_DESTROY_FAILED"),
    (0x8876_02DC, "D3DERR_MATRIX_SETDATA_FAILED"),
    (0x8876_02DD, "D3DERR_MAXTRIX_GETDATA_FAILED"),
    (0x8876_02DE, "D3DERR_SETVIEWPORTDATA_FAILED"),
    (0x8876_02DF, "D3DERR_INVALIDCURRENTVIEWPORT"),
    (0x8876_02E0, "D3DERR_INVALIDPRIMITIVETYPE"),
    (0x8876_02E1, "D3DERR_INVALIDVERTEXTYPE"),
    (0x8876_02E2, "D3DERR_TEXTURE_BADSIZE"),
    (0x8876_02E4, "D3DERR_MATERIAL_CREATE_FAILED"),
    (0x8876_02E5, "D3DERR_MATERIAL_DESTROY_FAILED"),
    (0x8876_02E6, "D3DERR_MATERIAL_SETDATA_FAILED"),
    (0x8876_02E7, "D3DERR_MATERIAL_GETDATA_FAILED"),
    (0x8876_02E8, "D3DERR_INVALIDPALETTE"),
    (0x8876_02E9, "D3DERR_ZBUFF_NEEDS_SYSTEMMEMORY"),
    (0x8876_02EA, "D3DERR_ZBUFF_NEEDS_VIDEOMEMORY"),
    (0x8876_02EB, "D3DERR_SURFACENOTINVIDMEM"),
    (0x8876_02EE, "D3DERR_LIGHT_SET_FAILED"),
    (0x8876_02EF, "D3DERR_LIGHTHASVIEWPORT"),
    (0x8876_02F0, "D3DERR_LIGHTNOTINTHISVIEWPORT"),
    (0x8876_02F8, "D3DERR_SCENE_IN_SCENE"),
    (0x8876_02F9, "D3DERR_SCENE_NOT_IN_SCENE"),
    (0x8876_02FA, "D3DERR_SCENE_BEGIN_FAILED"),
    (0x8876_02FB, "D3DERR_SCENE_END_FAILED"),
    (0x8876_0302, "D3DERR_INBEGIN"),
    (0x8876_0303, "D3DERR_NOTINBEGIN"),
    (0x8876_0304, "D3DERR_NOVIEWPORTS"),
    (0x8876_0305, "D3DERR_VIEWPORTDATANOTSET"),
    (0x8876_0306, "D3DERR_VIEWPORTHASNODEVICE"),
    (0x8876_0819, "D3DERR_UNSUPPORTEDCOLOROPERATION"),
    (0x8876_081A, "D3DERR_UNSUPPORTEDCOLORARG"),
    (0x8876_081B, "D3DERR_UNSUPPORTEDALPHAOPERATION"),
    (0x8876_081C, "D3DERR_UNSUPPORTEDALPHAARG"),
    (0x8876_081D, "D3DERR_TOOMANYOPERATIONS"),
    (0x8876_081E, "DDERR_CONFLICTINGTEXTUREFILTER"),
    (0x8876_081F, "D3DERR_UNSUPPORTEDFACTORVALUE"),
    (0x8876_0822, "D3DERR_UNSUPPORTEDTEXTUREFILTER"),
    (0x8876_0826, "D3DERR_CONFLICTINGTEXTUREPALETTE"),
    (0x8876_2711, "APPERR_GENERIC"),
    (0x8876_2712, "APPERR_INVALIDPARAMS"),
    (0x8876_2713, "APPERR_NOT_INITIALIZED"),
    (0x8876_2714, "APPERR_OUTOFMEMORY"),
    (0x8876_2715, "APPERR_NOTFOUND"),
];

/// Returns the DirectX/DirectDraw/App error name for `hr`, or
/// `"Unknown Error #<low16>"` when not present in [`DX_ERROR_NAMES`].
pub fn dx_error_name(hr: u32) -> Cow<'static, str> {
    match DX_ERROR_NAMES.binary_search_by_key(&hr, |&(code, _)| code) {
        Ok(idx) => Cow::Borrowed(DX_ERROR_NAMES[idx].1),
        Err(_) => Cow::Owned(format!("Unknown Error #{}", hr & 0xffff)),
    }
}

/// Computes the number of non-NUL bytes `Grd_DxErrorName` copies into a buffer
/// of `buf_size` bytes (`0` when `buf_size <= 1` or `name_len == 0`).
///
/// Matches retail behavior: when `copy_len == 0` (e.g., `buf_size == 1`), the
/// destination buffer is left untouched without writing a NUL terminator.
#[inline]
pub const fn dx_error_copy_len(name_len: usize, buf_size: usize) -> usize {
    if buf_size == 0 {
        return 0;
    }
    let max_copy = buf_size - 1;
    if name_len < max_copy {
        name_len
    } else {
        max_copy
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_constants_match_exact_retail_bits() {
        assert_eq!(
            ((PI_RETAIL as f64) + (PI_RETAIL as f64)) as f32,
            TWO_PI_RETAIL
        );
        assert_eq!(
            ((f32::from_bits(0x43ed_7333) as f64 - 15.0) - 0.5) as f32,
            WATER_BLEND_HEIGHT
        );
        assert_eq!((180.0_f64 / (PI_RETAIL as f64)) as f32, DEG_PER_RAD_RETAIL);
    }

    #[test]
    fn trig_and_linear_tables_match_retail_formulas() {
        let mut sines = [0.0_f32; 360];
        let mut cosines = [0.0_f32; 360];
        let mut linear = [0.0_f32; 300];
        fill_sin_table(&mut sines);
        fill_cos_table(&mut cosines);
        fill_linear_table(&mut linear);

        assert_eq!(sines[0], 0.0);
        assert_eq!(cosines[0], 1.0);
        assert!((sines[90] - 1.0).abs() < 1e-5);
        assert!(cosines[90].abs() < 1e-5);
        assert!((sines[180]).abs() < 2e-5);
        assert!((cosines[180] + 1.0).abs() < 1e-5);

        let expected_0 = (1.0_f64 - (LINEAR_STEP as f64) * (LINEAR_SCALE as f64)) as f32;
        assert_eq!(linear[0].to_bits(), expected_0.to_bits());
        assert!(linear[299] < 0.001 && linear[299] > -0.001);
        for w in linear.windows(2) {
            assert!(w[1] < w[0]);
        }
    }

    #[test]
    fn dx_error_table_has_169_sorted_unique_entries_and_formats_unknowns() {
        assert_eq!(DX_ERROR_NAMES.len(), 169);
        for w in DX_ERROR_NAMES.windows(2) {
            assert!(w[0].0 < w[1].0, "unsorted/duplicate code {:08x}", w[1].0);
        }
        for &(code, name) in DX_ERROR_NAMES {
            assert_eq!(dx_error_name(code).as_ref(), name);
        }
        assert_eq!(dx_error_name(0x8876_02DD), "D3DERR_MAXTRIX_GETDATA_FAILED");
        assert_eq!(dx_error_name(0x8876_081E), "DDERR_CONFLICTINGTEXTUREFILTER");
        assert_eq!(dx_error_name(0x8876_2715), "APPERR_NOTFOUND");
        assert_eq!(dx_error_name(0x8876_0112), "Unknown Error #274");
        assert_eq!(dx_error_name(0x1234_FFFF), "Unknown Error #65535");
        assert_eq!(dx_error_name(0xDEAD_0000), "Unknown Error #0");
    }

    #[test]
    fn dx_error_copy_len_matches_truncation_and_size_one_quirk() {
        assert_eq!(dx_error_copy_len(5, 0), 0);
        assert_eq!(dx_error_copy_len(5, 1), 0);
        assert_eq!(dx_error_copy_len(5, 2), 1);
        assert_eq!(dx_error_copy_len(5, 5), 4);
        assert_eq!(dx_error_copy_len(5, 6), 5);
        assert_eq!(dx_error_copy_len(5, 256), 5);
    }
}
