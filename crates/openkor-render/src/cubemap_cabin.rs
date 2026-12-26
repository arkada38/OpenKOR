//! Pure-Rust native CubeMap interior cabin bank (`CubeMapCabinBank`, Deviation DEV-051).
//!
//! Discovers and renders optional per-cabin standard 90°×90° perspective CubeMap overrides from
//! `COMMON/cabs/<CabPrefix>/` (`front.png`, `left.png`, `right.png`, `top.png`, optional
//! `bottom.png` / `back.png`, optional `*_normal.png`, `*_roughness.png`, `*_emissive.png`, and
//! optional `cabin_cube.ini` via [`openkor_formats::ini`] over [`Vfs`]).
//!
//! Renders present faces as 1–6 depth-disabled quads on a `half_extent = cab_radius` cube through
//! the existing `ForwardHemi` PBR pipeline (`scene_3d.wgsl`) with zero new WGSL shaders or SSBOs,
//! heterogeneous per-face resolutions (keeping Android VRAM compact), half-texel-inset
//! `TexAddress::Clamp` UVs (seamless `±45°` edges), alpha-weighted mipmaps, Porter-Duff Over
//! cutout blending (`CabMsaa` and TBDR safe), and leak-free atomic hot reload.

use std::collections::{BTreeMap, BTreeSet};

use openkor_formats::ini::IniDocument;
use openkor_formats::png::decode_png_rgba8;
use openkor_vfs::Vfs;

use crate::engine::RenderEngine;
use crate::semantic_material::{SemanticMaterial, SurfaceClass, SurfaceFlags};
use crate::types::{
    BlendFactor, CompareFunc, CullMode, Draw3DState, FilterMode, LogicalViewport, MaterialDesc,
    PBR_MAP_EMISSIVE, PBR_MAP_NORMAL, PBR_MAP_ROUGHNESS, PbrTextureMaps, PixelViewport,
    PrimitiveType, RenderError, Rgba8MipLevel, StageState, TexAddress, TextureColorSpace,
    TextureId, Vertex3D,
};

/// Supported `cabin_cube.ini` `[CUBEMAP] schema_version`.
pub const CUBEMAP_CABIN_SCHEMA_VERSION: u32 = 1;

/// One of the 6 standard axis-aligned 90°×90° CubeMap faces in OpenKOR cab-local coordinates
/// (`+X` right, `+Y` forward, `+Z` up).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CubeMapFace {
    Front,
    Right,
    Back,
    Left,
    Top,
    Bottom,
}

impl CubeMapFace {
    /// Deterministic iteration order across all 6 standard CubeMap faces.
    pub const ALL: [Self; 6] = [
        Self::Front,
        Self::Right,
        Self::Back,
        Self::Left,
        Self::Top,
        Self::Bottom,
    ];

    /// Canonical lowercase filename stem (without `.png` extension).
    #[must_use]
    pub const fn stem(self) -> &'static str {
        match self {
            Self::Front => "front",
            Self::Right => "right",
            Self::Back => "back",
            Self::Left => "left",
            Self::Top => "top",
            Self::Bottom => "bottom",
        }
    }

    /// Static index buffer for the `4×4`-subdivided CubeMap face mesh (`32` triangles = `96` indices).
    pub const FACE_INDICES: [u32; 96] = {
        const N: u32 = 4;
        const ROW: u32 = N + 1;
        let mut idx = [0u32; 96];
        let mut out = 0usize;
        let mut iy = 0u32;
        while iy < N {
            let mut ix = 0u32;
            while ix < N {
                let i00 = iy * ROW + ix;
                let i10 = i00 + 1;
                let i01 = (iy + 1) * ROW + ix;
                let i11 = i01 + 1;
                idx[out] = i00;
                idx[out + 1] = i10;
                idx[out + 2] = i11;
                idx[out + 3] = i00;
                idx[out + 4] = i11;
                idx[out + 5] = i01;
                out += 6;
                ix += 1;
            }
            iy += 1;
        }
        idx
    };

    /// Builds a stack-allocated `4×4`-subdivided mesh (`25` vertices; pair with [`Self::FACE_INDICES`],
    /// 1 draw call per face with zero heap allocations) on a cube of `half_extent` centered at
    /// `(0, 0, 0)` with half-texel-inset UVs (`[0.5/W, 1 - 0.5/W] × [0.5/H, 1 - 0.5/H]`) and
    /// **continuous inward radial vertex normals** (`normalize(-pos)`) so adjacent faces share
    /// bit-identical normals along all 12 cube edges with zero `±45°` shading creases.
    ///
    /// On every face: `dP/du = +screen_right`, `-dP/dv = +screen_up`, and `dot(T × B, N) >= 1/sqrt(3) > 0`,
    /// matching `common_cotangent.wgsl`'s OpenGL `+Y` convention with zero per-face flip.
    #[must_use]
    pub fn build_mesh(self, half_extent: f32, width: u32, height: u32) -> [Vertex3D; 25] {
        const N: usize = 4;
        let h = if half_extent.is_finite() && half_extent > 0.05 {
            half_extent
        } else {
            1.0
        };
        let (tl, tr, br, bl) = match self {
            Self::Front => ([-h, h, h], [h, h, h], [h, h, -h], [-h, h, -h]),
            Self::Right => ([h, h, h], [h, -h, h], [h, -h, -h], [h, h, -h]),
            Self::Back => ([h, -h, h], [-h, -h, h], [-h, -h, -h], [h, -h, -h]),
            Self::Left => ([-h, -h, h], [-h, h, h], [-h, h, -h], [-h, -h, -h]),
            Self::Top => ([-h, -h, h], [h, -h, h], [h, h, h], [-h, h, h]),
            Self::Bottom => ([-h, h, -h], [h, h, -h], [h, -h, -h], [-h, -h, -h]),
        };
        let u0 = 0.5 / (width.max(1) as f32);
        let u1 = 1.0 - u0;
        let v0 = 0.5 / (height.max(1) as f32);
        let v1 = 1.0 - v0;

        let bilerp = |fu: f32, fv: f32| -> [f32; 3] {
            let mut out = [0.0f32; 3];
            for k in 0..3 {
                let top = tl[k] * (1.0 - fu) + tr[k] * fu;
                let bot = bl[k] * (1.0 - fu) + br[k] * fu;
                out[k] = top * (1.0 - fv) + bot * fv;
            }
            out
        };

        let mut verts = [Vertex3D::default(); 25];
        for iy in 0..=N {
            let fv = (iy as f32) / (N as f32);
            let v = v0 * (1.0 - fv) + v1 * fv;
            for ix in 0..=N {
                let fu = (ix as f32) / (N as f32);
                let u = u0 * (1.0 - fu) + u1 * fu;
                let pos = bilerp(fu, fv);
                let len = (pos[0] * pos[0] + pos[1] * pos[1] + pos[2] * pos[2])
                    .sqrt()
                    .max(1e-6);
                let normal = [-pos[0] / len, -pos[1] / len, -pos[2] / len];
                verts[iy * (N + 1) + ix] = Vertex3D {
                    pos,
                    normal,
                    color: [255, 255, 255, 255],
                    uv0: [u, v],
                    uv1: [0.0, 0.0],
                };
            }
        }
        verts
    }
}

/// Compact 1°-resolution angular transparency map (`240 × 70 = 16,800` cells) covering
/// `yaw ∈ [-120°, +120°)` (`-` = left, `+` = right) and `pitch ∈ [-35°, +35°)` (`-` = down,
/// `+` = up).
///
/// Built once per cabin on load (from retail `CABINES.B3D`/`CABINES.RES` cylinder cutout tiles
/// or `CubeMapCabinBank` face PNGs) so Modern 3D side mirrors automatically clear A-pillars and
/// door/roof frames (`Peterbilt`, `International`, `Mack`, `Bus`, `Gazelle`, sloped cars) while
/// leaving already-clear mirrors (`Zil`, `Kamaz`, `Scania`, `Volvo`, `Storm`) untouched.
#[derive(Debug, Clone)]
pub struct CabinWindowMap {
    /// Row-major `[pitch_bin * YAW_BINS + yaw_bin]`: `true` = transparent glass (`alpha < 128`).
    clear: Vec<bool>,
}

impl CabinWindowMap {
    pub const YAW_MIN_DEG: i32 = -120;
    pub const YAW_BINS: usize = 240;
    pub const PITCH_MIN_DEG: i32 = -35;
    pub const PITCH_BINS: usize = 70;

    /// Creates an all-opaque map (used by CubeMap face sampling, which paints transparent texels).
    #[must_use]
    pub fn new_opaque() -> Self {
        Self {
            clear: vec![false; Self::PITCH_BINS * Self::YAW_BINS],
        }
    }

    /// Creates an all-clear map (used by retail cylinder rasterization, where open windows have no
    /// mesh triangles and opaque/cutout shell triangles punch out solid regions).
    #[must_use]
    pub fn new_clear() -> Self {
        Self {
            clear: vec![true; Self::PITCH_BINS * Self::YAW_BINS],
        }
    }

    /// Marks every cell outside `[min_yaw..max_yaw] × [min_pitch..max_pitch]` opaque so mirrors
    /// never wander past a retail cylinder shell's angular span.
    pub fn clip_to_bounds(&mut self, min_yaw: f32, max_yaw: f32, min_pitch: f32, max_pitch: f32) {
        for pb in 0..Self::PITCH_BINS {
            let p = (Self::PITCH_MIN_DEG + pb as i32) as f32 + 0.5;
            let p_in = p >= min_pitch && p <= max_pitch;
            for yb in 0..Self::YAW_BINS {
                let y = (Self::YAW_MIN_DEG + yb as i32) as f32 + 0.5;
                if !(p_in && y >= min_yaw && y <= max_yaw) {
                    self.clear[Self::idx(yb, pb)] = false;
                }
            }
        }
    }

    /// Returns `true` if at least 16 angular cells are transparent glass and at least 16 are
    /// opaque cabin structure (so an empty or unrasterized map never masquerades as valid).
    #[must_use]
    pub fn has_windows(&self) -> bool {
        let clear_n = self.clear.iter().filter(|&&c| c).take(16).count();
        let opaque_n = self.clear.iter().filter(|&&c| !c).take(16).count();
        clear_n >= 16 && opaque_n >= 16
    }

    #[inline]
    fn idx(yaw_bin: usize, pitch_bin: usize) -> usize {
        pitch_bin * Self::YAW_BINS + yaw_bin
    }

    #[inline]
    pub fn set_clear(&mut self, yaw_bin: usize, pitch_bin: usize, is_clear: bool) {
        if yaw_bin < Self::YAW_BINS && pitch_bin < Self::PITCH_BINS {
            self.clear[Self::idx(yaw_bin, pitch_bin)] = is_clear;
        }
    }

    #[inline]
    #[must_use]
    pub fn is_clear_bin(&self, yaw_bin: usize, pitch_bin: usize) -> bool {
        if yaw_bin < Self::YAW_BINS && pitch_bin < Self::PITCH_BINS {
            self.clear[Self::idx(yaw_bin, pitch_bin)]
        } else {
            false
        }
    }

    /// Builds a [`CabinWindowMap`] from loaded CubeMap face alpha masks (`true` = transparent).
    #[must_use]
    pub fn from_cubemap_masks(faces: &[(CubeMapFace, u32, u32, &[bool])]) -> Option<Self> {
        if faces.is_empty() {
            return None;
        }
        let mut map = Self::new_opaque();
        for pb in 0..Self::PITCH_BINS {
            let p_rad = ((Self::PITCH_MIN_DEG + pb as i32) as f32 + 0.5).to_radians();
            let (sp, cp) = p_rad.sin_cos();
            for yb in 0..Self::YAW_BINS {
                let y_rad = ((Self::YAW_MIN_DEG + yb as i32) as f32 + 0.5).to_radians();
                let (sy, cy) = y_rad.sin_cos();
                let x = cp * sy;
                let y = cp * cy;
                let z = sp;
                let ax = x.abs();
                let ay = y.abs();
                let az = z.abs();
                let (hit_face, u, v) = if ay >= ax && ay >= az {
                    if y >= 0.0 {
                        (CubeMapFace::Front, 0.5 * (1.0 + x / y), 0.5 * (1.0 - z / y))
                    } else {
                        let my = -y;
                        (
                            CubeMapFace::Back,
                            0.5 * (1.0 - x / my),
                            0.5 * (1.0 - z / my),
                        )
                    }
                } else if ax >= az {
                    if x >= 0.0 {
                        (CubeMapFace::Right, 0.5 * (1.0 - y / x), 0.5 * (1.0 - z / x))
                    } else {
                        let mx = -x;
                        (
                            CubeMapFace::Left,
                            0.5 * (1.0 + y / mx),
                            0.5 * (1.0 - z / mx),
                        )
                    }
                } else if z >= 0.0 {
                    (CubeMapFace::Top, 0.5 * (1.0 + x / z), 0.5 * (1.0 + y / z))
                } else {
                    let mz = -z;
                    (
                        CubeMapFace::Bottom,
                        0.5 * (1.0 + x / mz),
                        0.5 * (1.0 - y / mz),
                    )
                };
                if let Some(&(_, w, h, mask)) = faces.iter().find(|(f, _, _, _)| *f == hit_face)
                    && w > 0
                    && h > 0
                {
                    let px = ((u.clamp(0.0, 1.0) * (w as f32)).floor() as u32).min(w - 1) as usize;
                    let py = ((v.clamp(0.0, 1.0) * (h as f32)).floor() as u32).min(h - 1) as usize;
                    if mask.get(py * (w as usize) + px).copied().unwrap_or(false) {
                        map.set_clear(yb, pb, true);
                    }
                }
            }
        }
        map.has_windows().then_some(map)
    }

    /// Rasterizes one cylinder-shell triangle (`p0..p2` in cab-local meters, `uv0..uv2` texture UVs)
    /// onto the 1° `(yaw, pitch)` transparency grid. Pass `transparent_mask = None` for fully
    /// opaque materials.
    #[allow(clippy::too_many_arguments)]
    pub fn rasterize_cylinder_triangle(
        &mut self,
        p0: [f32; 3],
        uv0: [f32; 2],
        p1: [f32; 3],
        uv1: [f32; 2],
        p2: [f32; 3],
        uv2: [f32; 2],
        tex_w: u32,
        tex_h: u32,
        transparent_mask: Option<&[bool]>,
    ) {
        let to_yp = |p: [f32; 3]| -> Option<(f32, f32)> {
            if !(p[0].is_finite() && p[1].is_finite() && p[2].is_finite()) {
                return None;
            }
            let horiz = p[0].hypot(p[1]);
            if horiz < 1e-4 {
                return None;
            }
            Some((
                p[0].atan2(p[1]).to_degrees(),
                p[2].atan2(horiz).to_degrees(),
            ))
        };
        let (Some((y0, z0)), Some((y1, z1)), Some((y2, z2))) = (to_yp(p0), to_yp(p1), to_yp(p2))
        else {
            return;
        };
        let min_y = y0.min(y1).min(y2);
        let max_y = y0.max(y1).max(y2);
        if max_y - min_y > 120.0 {
            return;
        }
        let min_p = z0.min(z1).min(z2);
        let max_p = z0.max(z1).max(z2);
        let denom = (z1 - z2) * (y0 - y2) + (y2 - y1) * (z0 - z2);
        if denom.abs() < 1e-6 {
            return;
        }
        let inv_denom = 1.0 / denom;

        let yb0 = ((min_y.floor() as i32) - Self::YAW_MIN_DEG).max(0) as usize;
        let yb1 = ((max_y.ceil() as i32) - Self::YAW_MIN_DEG).min(Self::YAW_BINS as i32 - 1);
        let pb0 = ((min_p.floor() as i32) - Self::PITCH_MIN_DEG).max(0) as usize;
        let pb1 = ((max_p.ceil() as i32) - Self::PITCH_MIN_DEG).min(Self::PITCH_BINS as i32 - 1);
        if yb1 < yb0 as i32 || pb1 < pb0 as i32 {
            return;
        }
        let yb1 = yb1 as usize;
        let pb1 = pb1 as usize;

        for pb in pb0..=pb1 {
            let py = (Self::PITCH_MIN_DEG + pb as i32) as f32 + 0.5;
            for yb in yb0..=yb1 {
                let px = (Self::YAW_MIN_DEG + yb as i32) as f32 + 0.5;
                let w0 = ((z1 - z2) * (px - y2) + (y2 - y1) * (py - z2)) * inv_denom;
                let w1 = ((z2 - z0) * (px - y2) + (y0 - y2) * (py - z2)) * inv_denom;
                let w2 = 1.0 - w0 - w1;
                if w0 < -1e-3 || w1 < -1e-3 || w2 < -1e-3 {
                    continue;
                }
                let is_clear = if let Some(mask) = transparent_mask
                    && tex_w > 0
                    && tex_h > 0
                {
                    let raw_u = w0 * uv0[0] + w1 * uv1[0] + w2 * uv2[0];
                    let raw_v = w0 * uv0[1] + w1 * uv1[1] + w2 * uv2[1];
                    let u = if (-0.02..=1.02).contains(&raw_u) {
                        raw_u.clamp(0.0, 1.0)
                    } else {
                        raw_u.rem_euclid(1.0)
                    };
                    let v = if (-0.02..=1.02).contains(&raw_v) {
                        raw_v.clamp(0.0, 1.0)
                    } else {
                        raw_v.rem_euclid(1.0)
                    };
                    let tx = ((u * (tex_w as f32)).floor() as u32).min(tex_w - 1) as usize;
                    let ty = ((v * (tex_h as f32)).floor() as u32).min(tex_h - 1) as usize;
                    mask.get(ty * (tex_w as usize) + tx)
                        .copied()
                        .unwrap_or(false)
                } else {
                    false
                };
                if !is_clear {
                    self.set_clear(yb, pb, false);
                }
            }
        }
    }

    /// Fraction (`0.0..=1.0`) of angular cells inside `[yaw_deg ± hw_deg] × [pitch_deg ± hh_deg]`
    /// that are transparent glass. Out-of-grid cells count as opaque; non-finite inputs return `0.0`.
    #[must_use]
    pub fn box_visibility(&self, yaw_deg: f32, pitch_deg: f32, hw_deg: f32, hh_deg: f32) -> f32 {
        if !(yaw_deg.is_finite()
            && pitch_deg.is_finite()
            && hw_deg.is_finite()
            && hh_deg.is_finite())
        {
            return 0.0;
        }
        let hw = hw_deg.max(0.5);
        let hh = hh_deg.max(0.5);
        let raw_yb0 =
            ((f64::from(yaw_deg) - f64::from(hw)).floor() as i64) - i64::from(Self::YAW_MIN_DEG);
        let raw_yb1 = (((f64::from(yaw_deg) + f64::from(hw)).ceil() as i64)
            - 1
            - i64::from(Self::YAW_MIN_DEG))
        .max(raw_yb0);
        let raw_pb0 = ((f64::from(pitch_deg) - f64::from(hh)).floor() as i64)
            - i64::from(Self::PITCH_MIN_DEG);
        let raw_pb1 = (((f64::from(pitch_deg) + f64::from(hh)).ceil() as i64)
            - 1
            - i64::from(Self::PITCH_MIN_DEG))
        .max(raw_pb0);
        let total_n = (raw_yb1 - raw_yb0 + 1).saturating_mul(raw_pb1 - raw_pb0 + 1);
        if total_n <= 0 {
            return 0.0;
        }
        let yb0 = raw_yb0.max(0);
        let yb1 = raw_yb1.min(Self::YAW_BINS as i64 - 1);
        let pb0 = raw_pb0.max(0);
        let pb1 = raw_pb1.min(Self::PITCH_BINS as i64 - 1);
        if yb1 < yb0 || pb1 < pb0 {
            return 0.0;
        }
        let mut clear_n = 0u64;
        for pb in (pb0 as usize)..=(pb1 as usize) {
            for yb in (yb0 as usize)..=(yb1 as usize) {
                if self.clear[Self::idx(yb, pb)] {
                    clear_n += 1;
                }
            }
        }
        (clear_n as f64 / total_n as f64) as f32
    }

    /// Nudges an occluded mirror `(yaw_deg, pitch_deg)` minimally outward past the A-pillar and
    /// into the transparent side-window glass. Leaves already-clear mirrors (`vis >= 0.90`)
    /// untouched; prefers horizontal A-pillar exit (`1.0×` cost) over vertical shifts (`2.5×` cost)
    /// so sloped A-pillars (`Oka`, `Van`, `Fiat`, `Marera`) slide outward instead of jumping high.
    #[must_use]
    pub fn fit_mirror_in_window(
        &self,
        yaw_deg: f32,
        pitch_deg: f32,
        hw_deg: f32,
        hh_deg: f32,
        is_left: bool,
    ) -> (f32, f32) {
        if !(yaw_deg.is_finite()
            && pitch_deg.is_finite()
            && hw_deg.is_finite()
            && hh_deg.is_finite())
        {
            return (yaw_deg, pitch_deg);
        }
        let v0 = self.box_visibility(yaw_deg, pitch_deg, hw_deg, hh_deg);
        if v0 >= 0.90 {
            return (yaw_deg, pitch_deg);
        }
        let step_sign = if is_left { -1.0_f32 } else { 1.0_f32 };
        let hw = hw_deg.max(0.5);
        let hh = hh_deg.max(0.5);
        let mut best_clear: Option<(f32, f32, f32)> = None; // (cost, yc, pc)
        let mut best_partial: Option<(f32, f32, f32, f32)> = None; // (vis, cost, yc, pc)

        for dy in 0..=28_u32 {
            let yc = yaw_deg + step_sign * (dy as f32);
            let raw_yb0 =
                ((f64::from(yc) - f64::from(hw)).floor() as i64) - i64::from(Self::YAW_MIN_DEG);
            let raw_yb1 = (((f64::from(yc) + f64::from(hw)).ceil() as i64)
                - 1
                - i64::from(Self::YAW_MIN_DEG))
            .max(raw_yb0);
            let yb0 = raw_yb0.max(0);
            let yb1 = raw_yb1.min(Self::YAW_BINS as i64 - 1);
            if yb1 < yb0 {
                continue;
            }
            let cols = (raw_yb1 - raw_yb0 + 1) as f32;
            let mut row_clear = [false; Self::PITCH_BINS];
            for (pb, rc) in row_clear.iter_mut().enumerate() {
                let mut c = 0u32;
                for yb in (yb0 as usize)..=(yb1 as usize) {
                    if self.clear[Self::idx(yb, pb)] {
                        c += 1;
                    }
                }
                *rc = (c as f32) / cols >= 0.85;
            }
            let mut pb = 0usize;
            while pb < Self::PITCH_BINS {
                if !row_clear[pb] {
                    pb += 1;
                    continue;
                }
                let start = pb;
                while pb < Self::PITCH_BINS && row_clear[pb] {
                    pb += 1;
                }
                let end = pb; // exclusive
                let p_bot = (Self::PITCH_MIN_DEG + start as i32) as f32;
                let p_top = (Self::PITCH_MIN_DEG + end as i32) as f32;
                let span_h = p_top - p_bot;
                if span_h < 2.0 {
                    continue;
                }
                let margin = 0.5_f32;
                let pc = if span_h >= 2.0 * (hh + margin) {
                    pitch_deg.clamp(p_bot + hh + margin, p_top - hh - margin)
                } else {
                    0.5 * (p_bot + p_top)
                };
                let dp = (pc - pitch_deg).abs();
                if dp > 14.0 {
                    continue;
                }
                let vis = self.box_visibility(yc, pc, hw, hh);
                let cost = (dy as f32) + dp * 2.5;
                if vis >= 0.92 {
                    if best_clear.is_none_or(|(bc, _, _)| cost < bc) {
                        best_clear = Some((cost, yc, pc));
                    }
                } else if vis > v0 + 0.05
                    && best_partial.is_none_or(|(bv, bc, _, _)| {
                        vis > bv + 0.02 || (vis >= bv - 0.02 && cost < bc)
                    })
                {
                    best_partial = Some((vis, cost, yc, pc));
                }
            }
        }
        if let Some((_, yc, pc)) = best_clear {
            (yc, pc)
        } else if let Some((_, _, yc, pc)) = best_partial {
            (yc, pc)
        } else {
            (yaw_deg, pitch_deg)
        }
    }
}

/// Optional per-side mirror placement override parsed from `[MIRROR_L]` / `[MIRROR_R]` in
/// `COMMON/cabs/<Prefix>/cabin_cube.ini` (backward-compatible with `schema_version = 1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubeMapMirrorOverride {
    /// Whether this side mirror renders (`false` skips both Pass 1.5 RTT and Pass 5.25b).
    /// Defaults to `true` when omitted.
    pub enabled: bool,
    /// Horizontal direction in degrees (`+` = right, `-` = left, `0` = forward `+Y`; clamped `-170..=170`).
    pub yaw_deg: Option<f32>,
    /// Vertical elevation in degrees (`+` = up, `-` = down; clamped `-60..=60`).
    pub pitch_deg: Option<f32>,
    /// Optional mirror glass width in meters at `1.0 m` reference distance (clamped `0.04..=0.60`),
    /// scaled onto the CubeMap shell (`width * shell_dist`).
    pub width: Option<f32>,
    /// Optional mirror glass height in meters at `1.0 m` reference distance (clamped `0.04..=0.80`),
    /// scaled onto the CubeMap shell (`height * shell_dist`).
    pub height: Option<f32>,
    /// Optional horizontal mirror-plane toe-in in degrees (positive = angled inward toward the
    /// driver on both sides; clamped `-60..=60`).
    pub tilt_deg: Option<f32>,
}

impl Default for CubeMapMirrorOverride {
    fn default() -> Self {
        Self {
            enabled: true,
            yaw_deg: None,
            pitch_deg: None,
            width: None,
            height: None,
            tilt_deg: None,
        }
    }
}

/// Parsed optional `COMMON/cabs/<Prefix>/cabin_cube.ini` (`[CUBEMAP]` + optional `[MIRROR_L]`/`[MIRROR_R]`).
#[derive(Debug, Clone, PartialEq)]
pub struct CubeMapCabinManifest {
    pub schema_version: u32,
    pub allow_360: bool,
    pub backlight_gain: f32,
    pub roughness: f32,
    pub mirror_left: Option<CubeMapMirrorOverride>,
    pub mirror_right: Option<CubeMapMirrorOverride>,
}

impl Default for CubeMapCabinManifest {
    fn default() -> Self {
        Self {
            schema_version: CUBEMAP_CABIN_SCHEMA_VERSION,
            allow_360: false,
            backlight_gain: 1.4,
            roughness: 0.82,
            mirror_left: None,
            mirror_right: None,
        }
    }
}

impl CubeMapCabinManifest {
    /// Parses `[CUBEMAP]` and optional `[MIRROR_L]` / `[MIRROR_R]` sections from `cabin_cube.ini`,
    /// rejecting unknown `schema_version` values.
    pub fn parse(text: &str) -> Result<Self, String> {
        let stripped = text.strip_prefix('\u{feff}').unwrap_or(text);
        let doc = IniDocument::parse(stripped.as_bytes());
        let mut out = Self::default();
        if let Some(raw_ver) = doc.get_utf8("CUBEMAP", "schema_version") {
            let trimmed = raw_ver.trim();
            let ver = trimmed
                .parse::<u32>()
                .map_err(|_| format!("invalid [CUBEMAP] schema_version '{trimmed}'"))?;
            if ver != CUBEMAP_CABIN_SCHEMA_VERSION {
                return Err(format!(
                    "unsupported [CUBEMAP] schema_version {ver} (expected {CUBEMAP_CABIN_SCHEMA_VERSION})"
                ));
            }
            out.schema_version = ver;
        }
        if let Some(raw_360) = doc.get_utf8("CUBEMAP", "allow_360") {
            out.allow_360 = parse_ini_bool(&raw_360);
        }
        if let Some(raw_bg) = doc.get_utf8("CUBEMAP", "backlight_gain")
            && let Ok(val) = raw_bg.trim().parse::<f32>()
            && val.is_finite()
        {
            out.backlight_gain = val.clamp(0.0, 8.0);
        }
        if let Some(raw_r) = doc.get_utf8("CUBEMAP", "roughness")
            && let Ok(val) = raw_r.trim().parse::<f32>()
            && val.is_finite()
        {
            out.roughness = val.clamp(0.04, 1.0);
        }
        out.mirror_left = parse_mirror_override_section(&doc, "MIRROR_L");
        out.mirror_right = parse_mirror_override_section(&doc, "MIRROR_R");
        Ok(out)
    }
}

fn parse_mirror_override_section(
    doc: &IniDocument,
    section: &str,
) -> Option<CubeMapMirrorOverride> {
    let mut ov = CubeMapMirrorOverride::default();
    let mut any_valid = false;
    if let Some(raw_en) = doc.get_utf8(section, "enabled") {
        ov.enabled = parse_ini_bool(&raw_en);
        any_valid = true;
    }
    let parse_clamped = |key: &str, lo: f32, hi: f32| -> Option<f32> {
        let raw = doc.get_utf8(section, key)?;
        let val = raw.trim().parse::<f32>().ok()?;
        val.is_finite().then_some(val.clamp(lo, hi))
    };
    if let Some(v) = parse_clamped("yaw_deg", -170.0, 170.0) {
        ov.yaw_deg = Some(v);
        any_valid = true;
    }
    if let Some(v) = parse_clamped("pitch_deg", -60.0, 60.0) {
        ov.pitch_deg = Some(v);
        any_valid = true;
    }
    if let Some(v) = parse_clamped("width", 0.04, 0.60) {
        ov.width = Some(v);
        any_valid = true;
    }
    if let Some(v) = parse_clamped("height", 0.04, 0.80) {
        ov.height = Some(v);
        any_valid = true;
    }
    if let Some(v) = parse_clamped("tilt_deg", -60.0, 60.0) {
        ov.tilt_deg = Some(v);
        any_valid = true;
    }
    any_valid.then_some(ov)
}

fn parse_ini_bool(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on"
    )
}

/// Per-frame render inputs for [`CubeMapCabinBank::render`].
#[derive(Debug, Clone)]
pub struct CubeMapCabinFrameState {
    pub view_matrix: [f32; 16],
    pub proj_matrix: [f32; 16],
    pub viewport: PixelViewport,
    pub logical_viewport: LogicalViewport,
    /// Cube half-extent in cab-local meters (`cab_radius`, fallback `1.0`).
    pub half_extent: f32,
    /// Shared headlight + dusk/night cabin backlight intensity (`0.0..=1.0`).
    pub backlight_intensity: f32,
}

/// Angular subdivision count for the procedural lower cabin floor skirt & bottom cap.
const FLOOR_SKIRT_SEGS: usize = 32;
/// Vertex count for the stack-allocated lower cabin floor skirt mesh (`3` rings + center cap).
pub const CABIN_FLOOR_SKIRT_VERT_COUNT: usize = FLOOR_SKIRT_SEGS * 3 + 1;
/// Index count for the stack-allocated lower cabin floor skirt mesh (`2` bands + cap fan).
pub const CABIN_FLOOR_SKIRT_INDEX_COUNT: usize = FLOOR_SKIRT_SEGS * 15;

/// Per-frame render inputs for [`render_cabin_floor_skirt`].
#[derive(Debug, Clone)]
pub struct CabinFloorSkirtFrameState {
    pub view_matrix: [f32; 16],
    pub proj_matrix: [f32; 16],
    pub viewport: PixelViewport,
    pub logical_viewport: LogicalViewport,
    /// Measured retail cylinder radius in cab-local meters (`> 0.25`).
    pub cab_radius: f32,
    /// Measured lowest retail cylinder vertex `z` in cab-local meters (`< -0.05`).
    pub cyl_z_min: f32,
}

/// Builds a stack-allocated 360° dark matte lower cabin skirt and closed floor disk tucked
/// slightly behind `cyl_z_min` (`+0.025 * r`, strictly inside the opaque bottom dashboard band
/// across all 28 retail cabins) and extending deep below the floor (`cyl_z_min - 1.40 * r`).
///
/// Drawn with `z_enable = false` strictly BEFORE the retail cylinder or CubeMap faces in Modern
/// mode so wide zoom (`cab_xpyramid` up to `2.0`, `unified_zoom` up to `2.4`), braking pitch, or
/// downward look never exposes empty road/underbody void beneath shallow cylinders (`Storm`,
/// `Kamaz`, `Volvo`, `Scania`, `Reno`, `Mack`, `Gazel`) or partial CubeMap packs.
#[must_use]
pub fn build_cabin_floor_skirt_mesh(
    cab_radius: f32,
    cyl_z_min: f32,
) -> (
    [Vertex3D; CABIN_FLOOR_SKIRT_VERT_COUNT],
    [u32; CABIN_FLOOR_SKIRT_INDEX_COUNT],
) {
    let r = if cab_radius.is_finite() && cab_radius > 0.25 {
        cab_radius
    } else {
        1.75
    };
    let z_base = if cyl_z_min.is_finite() && cyl_z_min < -0.05 {
        cyl_z_min
    } else {
        -1.40
    };
    let z_rings = [z_base + 0.025 * r, z_base - 0.35 * r, z_base - 1.40 * r];
    let ring_colors: [[u8; 4]; 3] = [[36, 37, 40, 255], [18, 19, 22, 255], [10, 11, 13, 255]];

    let mut verts = [Vertex3D::default(); CABIN_FLOOR_SKIRT_VERT_COUNT];
    let n_z = 0.25_f32;
    let n_horiz_inv = 1.0_f32 / (1.0_f32 + n_z * n_z).sqrt();
    let n_up = n_z * n_horiz_inv;

    for ring in 0..3 {
        let z = z_rings[ring];
        let color = ring_colors[ring];
        for i in 0..FLOOR_SKIRT_SEGS {
            let theta = (i as f32) * (core::f32::consts::TAU / (FLOOR_SKIRT_SEGS as f32));
            let (st, ct) = theta.sin_cos();
            let pos = [r * st, r * ct, z];
            let normal = [-st * n_horiz_inv, -ct * n_horiz_inv, n_up];
            verts[ring * FLOOR_SKIRT_SEGS + i] = Vertex3D {
                pos,
                normal,
                color,
                uv0: [0.0, 0.0],
                uv1: [0.0, 0.0],
            };
        }
    }
    let center_idx = FLOOR_SKIRT_SEGS * 3;
    verts[center_idx] = Vertex3D {
        pos: [0.0, 0.0, z_rings[2]],
        normal: [0.0, 0.0, 1.0],
        color: ring_colors[2],
        uv0: [0.0, 0.0],
        uv1: [0.0, 0.0],
    };

    let mut indices = [0u32; CABIN_FLOOR_SKIRT_INDEX_COUNT];
    let mut out = 0usize;
    for band in 0..2 {
        let r0 = (band * FLOOR_SKIRT_SEGS) as u32;
        let r1 = ((band + 1) * FLOOR_SKIRT_SEGS) as u32;
        for i in 0..FLOOR_SKIRT_SEGS {
            let ni = ((i + 1) % FLOOR_SKIRT_SEGS) as u32;
            let a = r0 + (i as u32);
            let b = r0 + ni;
            let c = r1 + (i as u32);
            let d = r1 + ni;
            indices[out] = a;
            indices[out + 1] = b;
            indices[out + 2] = d;
            indices[out + 3] = a;
            indices[out + 4] = d;
            indices[out + 5] = c;
            out += 6;
        }
    }
    let bot_ring = (2 * FLOOR_SKIRT_SEGS) as u32;
    let c_idx = center_idx as u32;
    for i in 0..FLOOR_SKIRT_SEGS {
        let ni = ((i + 1) % FLOOR_SKIRT_SEGS) as u32;
        indices[out] = bot_ring + (i as u32);
        indices[out + 1] = bot_ring + ni;
        indices[out + 2] = c_idx;
        out += 3;
    }
    (verts, indices)
}

/// Renders the procedural lower cabin floor skirt & bottom cap inside an already-open
/// `ForwardHemi` view (`CabMsaa` or `SceneHDR`) using a single untextured opaque draw call.
pub fn render_cabin_floor_skirt(
    engine: &mut RenderEngine,
    state: &CabinFloorSkirtFrameState,
) -> Result<usize, RenderError> {
    if !(state.cab_radius.is_finite()
        && state.cab_radius > 0.25
        && state.cyl_z_min.is_finite()
        && state.cyl_z_min < -0.05)
    {
        return Ok(0);
    }
    let (verts, indices) = build_cabin_floor_skirt_mesh(state.cab_radius, state.cyl_z_min);
    let mut sem = SemanticMaterial::from_class(SurfaceClass::Default, SurfaceFlags::NONE);
    sem.roughness = 0.90;
    sem.metallic = 0.0;
    sem.clearcoat = 0.0;
    sem.emissive_gain = 0.0;

    let stage0 = StageState {
        color_op: 1,
        alpha_op: 1,
        ..StageState::default_stage(0)
    };
    let draw_state = Draw3DState {
        primitive: PrimitiveType::TriangleList,
        is_rhw: false,
        has_normal: true,
        has_diffuse: true,
        world_matrix: StageState::identity_matrix(),
        view_matrix: state.view_matrix,
        proj_matrix: state.proj_matrix,
        pixel_viewport: state.viewport,
        logical_viewport: state.logical_viewport,
        material: MaterialDesc {
            diffuse: [1.0, 1.0, 1.0, 1.0],
            ambient: [1.0, 1.0, 1.0, 1.0],
            emissive: [0.0, 0.0, 0.0, 0.0],
        },
        semantic_material: sem,
        stages: [stage0, StageState::default_stage(1)],
        pbr_maps: PbrTextureMaps::default(),
        lighting_enable: true,
        color_vertex: true,
        diff_mat_src: 1,
        amb_mat_src: 1,
        fog_enable: false,
        z_enable: false,
        z_write_enable: false,
        z_func: CompareFunc::Always,
        cull_mode: CullMode::None,
        alpha_blend_enable: false,
        src_blend: BlendFactor::One,
        dst_blend: BlendFactor::Zero,
        alpha_test_enable: false,
        alpha_to_coverage: false,
        ..Draw3DState::default()
    };
    engine.draw_3d(&draw_state, &verts, Some(&indices))?;
    Ok(1)
}

#[derive(Debug)]
struct UploadedCubeFace {
    face: CubeMapFace,
    albedo: TextureId,
    width: u32,
    height: u32,
    has_alpha: bool,
    pbr_maps: PbrTextureMaps,
}

impl UploadedCubeFace {
    fn texture_count(&self) -> usize {
        let mut n = usize::from(self.albedo.is_valid());
        if self.pbr_maps.normal.is_valid() {
            n += 1;
        }
        if self.pbr_maps.roughness_metallic.is_valid() {
            n += 1;
        }
        if self.pbr_maps.emissive.is_valid() {
            n += 1;
        }
        n
    }

    fn destroy(&mut self, engine: &mut RenderEngine) {
        let albedo = std::mem::replace(&mut self.albedo, TextureId::INVALID);
        destroy_face_textures(engine, albedo, &mut self.pbr_maps);
    }
}

#[derive(Debug)]
struct LoadedCubeMapCabin {
    prefix: String,
    cache_key: String,
    manifest: CubeMapCabinManifest,
    faces: Vec<UploadedCubeFace>,
    /// Precomputed 1° angular transparency map built from face PNG alpha channels on load.
    window_map: Option<CabinWindowMap>,
    /// Deterministic map of every watched VFS path (`cabin_cube.ini` + 6 faces + PBR sidecars)
    /// to `Some((size, mtime_nanos))` when present or `None` when absent.
    tracked_files: BTreeMap<String, Option<(u64, i128)>>,
}

impl LoadedCubeMapCabin {
    fn destroy_gpu(&mut self, engine: &mut RenderEngine) {
        for f in &mut self.faces {
            f.destroy(engine);
        }
        self.faces.clear();
    }

    fn has_face(&self, face: CubeMapFace) -> bool {
        self.faces.iter().any(|f| f.face == face)
    }

    fn texture_count(&self) -> usize {
        self.faces.iter().map(UploadedCubeFace::texture_count).sum()
    }
}

/// Pure-Rust bank managing optional `COMMON/cabs/<Prefix>/` CubeMap cabin overrides.
#[derive(Debug, Default)]
pub struct CubeMapCabinBank {
    active: Option<LoadedCubeMapCabin>,
    missing_prefixes: BTreeSet<String>,
}

impl CubeMapCabinBank {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns `true` when a CubeMap cabin is currently loaded and ready to render.
    #[must_use]
    pub fn has_active_cabin(&self) -> bool {
        self.active.is_some()
    }

    /// Returns the active cabin prefix (e.g., `"Zil"`), if any.
    #[must_use]
    pub fn active_prefix(&self) -> Option<&str> {
        self.active.as_ref().map(|c| c.prefix.as_str())
    }

    /// Returns the active cabin manifest, if any.
    #[must_use]
    pub fn active_manifest(&self) -> Option<&CubeMapCabinManifest> {
        self.active.as_ref().map(|c| &c.manifest)
    }

    /// Returns the active cabin's optional `[MIRROR_L]` / `[MIRROR_R]` override, if any.
    #[must_use]
    pub fn active_mirror_override(&self, is_left: bool) -> Option<CubeMapMirrorOverride> {
        let m = &self.active.as_ref()?.manifest;
        if is_left {
            m.mirror_left
        } else {
            m.mirror_right
        }
    }

    /// Returns the active CubeMap cabin's cached 1° angular window transparency map, if any.
    #[must_use]
    pub fn active_window_map(&self) -> Option<&CabinWindowMap> {
        self.active.as_ref()?.window_map.as_ref()
    }

    /// Returns `true` only when `allow_360 = true` AND `back.png` is actually loaded.
    #[must_use]
    pub fn allows_360(&self) -> bool {
        self.active
            .as_ref()
            .is_some_and(|c| c.manifest.allow_360 && c.has_face(CubeMapFace::Back))
    }

    /// Returns `true` when the active cabin loaded `face`.
    #[must_use]
    pub fn has_face(&self, face: CubeMapFace) -> bool {
        self.active.as_ref().is_some_and(|c| c.has_face(face))
    }

    /// Number of uploaded faces on the active cabin (`0..=6`).
    #[must_use]
    pub fn active_face_count(&self) -> usize {
        self.active.as_ref().map_or(0, |c| c.faces.len())
    }

    /// Total number of live GPU textures owned by the active cabin (albedo + PBR sidecars).
    #[must_use]
    pub fn active_texture_count(&self) -> usize {
        self.active
            .as_ref()
            .map_or(0, LoadedCubeMapCabin::texture_count)
    }

    /// Clears the negative cache so newly added `COMMON/cabs/<Prefix>/` packs are rediscovered.
    pub fn invalidate_missing_cache(&mut self) {
        self.missing_prefixes.clear();
    }

    /// Destroys all owned GPU textures and resets active state.
    pub fn unload_all(&mut self, engine: &mut RenderEngine) {
        if let Some(mut cur) = self.active.take() {
            cur.destroy_gpu(engine);
        }
    }

    /// Ensures the CubeMap cabin for `cab_prefix` (e.g., `"Zil"`) is loaded if
    /// `COMMON/cabs/<cab_prefix>/front.png` exists in `vfs`. Returns `true` if active.
    pub fn ensure_loaded_for_prefix(
        &mut self,
        engine: &mut RenderEngine,
        vfs: &dyn Vfs,
        cab_prefix: &str,
    ) -> bool {
        let trimmed = cab_prefix.trim();
        if trimmed.is_empty() {
            self.unload_all(engine);
            return false;
        }
        let cache_key = trimmed.to_ascii_lowercase();
        if let Some(cur) = &self.active
            && cur.cache_key == cache_key
        {
            return true;
        }
        if self.missing_prefixes.contains(&cache_key) {
            self.unload_all(engine);
            return false;
        }

        match load_cubemap_cabin_from_vfs(engine, vfs, trimmed, &cache_key) {
            Ok(Some(loaded)) => {
                self.unload_all(engine);
                self.active = Some(loaded);
                true
            }
            Ok(None) => {
                self.unload_all(engine);
                self.missing_prefixes.insert(cache_key);
                false
            }
            Err(err) => {
                log::warn!("CubeMapCabinBank: failed loading 'COMMON/cabs/{trimmed}': {err}");
                self.unload_all(engine);
                self.missing_prefixes.insert(cache_key);
                false
            }
        }
    }

    /// Returns `true` when any watched file in the active cabin's `COMMON/cabs/<Prefix>/`
    /// directory changed `(size, mtime_nanos)`, was deleted, or was newly created.
    ///
    /// Safely ignores files reporting `mtime_nanos == 0` (Android APK assets) so polling is a
    /// strict no-op when timestamps are unavailable.
    #[must_use]
    pub fn has_changed_on_disk(&self, vfs: &dyn Vfs) -> bool {
        let Some(cur) = &self.active else {
            return false;
        };
        for (path, prev) in &cur.tracked_files {
            match (prev, vfs.stat(path).ok()) {
                (Some((prev_size, prev_mtime)), Some(meta)) => {
                    if meta.mtime_nanos == 0 || *prev_mtime == 0 {
                        continue;
                    }
                    if meta.size != *prev_size || meta.mtime_nanos != *prev_mtime {
                        return true;
                    }
                }
                (Some((_, prev_mtime)), None) => {
                    if *prev_mtime != 0 {
                        return true;
                    }
                }
                (None, Some(meta)) => {
                    if meta.mtime_nanos != 0 {
                        return true;
                    }
                }
                (None, None) => {}
            }
        }
        false
    }

    /// Reloads the active CubeMap cabin atomically: uploads replacement GPU textures before
    /// destroying prior ones, keeping the previous cabin intact (with refreshed file metadata)
    /// if a mid-write PNG is momentarily unreadable. Unloads if `front.png` was removed.
    pub fn reload_active(&mut self, engine: &mut RenderEngine, vfs: &dyn Vfs) -> bool {
        self.missing_prefixes.clear();
        let Some((prefix, cache_key)) = self
            .active
            .as_ref()
            .map(|c| (c.prefix.clone(), c.cache_key.clone()))
        else {
            return false;
        };
        match load_cubemap_cabin_from_vfs(engine, vfs, &prefix, &cache_key) {
            Ok(Some(replacement)) => {
                if let Some(mut old) = self.active.replace(replacement) {
                    old.destroy_gpu(engine);
                }
                true
            }
            Ok(None) => {
                self.unload_all(engine);
                self.missing_prefixes.insert(cache_key);
                false
            }
            Err(err) => {
                log::warn!(
                    "CubeMapCabinBank: hot reload failed for 'COMMON/cabs/{prefix}' (keeping previous cabin): {err}"
                );
                if let Some(cur) = &mut self.active {
                    cur.tracked_files = collect_tracked_metadata(vfs, &prefix);
                }
                true
            }
        }
    }

    /// Submits all present CubeMap faces inside an already-open `ForwardHemi` view (`CabMsaa` or
    /// `SceneHDR`), returning the number of submitted face draw calls.
    pub fn render(
        &self,
        engine: &mut RenderEngine,
        state: &CubeMapCabinFrameState,
    ) -> Result<usize, RenderError> {
        let Some(cur) = &self.active else {
            return Ok(0);
        };
        let eff_emissive = (state.backlight_intensity.clamp(0.0, 1.0)
            * cur.manifest.backlight_gain)
            .clamp(0.0, 8.0);
        let enable_emissive = eff_emissive > 1e-4;
        let mut submitted = 0usize;

        for face in &cur.faces {
            if !face.albedo.is_valid() {
                continue;
            }
            let verts = face
                .face
                .build_mesh(state.half_extent, face.width, face.height);

            let mut pbr_maps = face.pbr_maps;
            if !enable_emissive {
                pbr_maps.mask &= !PBR_MAP_EMISSIVE;
            }
            let mut sem = SemanticMaterial::from_class(SurfaceClass::Default, SurfaceFlags::NONE);
            sem.roughness = cur.manifest.roughness;
            sem.metallic = 0.0;
            sem.clearcoat = 0.0;
            sem.emissive_gain = if enable_emissive && (pbr_maps.mask & PBR_MAP_EMISSIVE) != 0 {
                eff_emissive.clamp(1e-3, 8.0)
            } else {
                0.0
            };

            let stage0 = StageState {
                texture: face.albedo,
                address_u: TexAddress::Clamp,
                address_v: TexAddress::Clamp,
                min_filter: FilterMode::Linear,
                mag_filter: FilterMode::Linear,
                mip_enabled: true,
                ..StageState::default_stage(0)
            };

            let draw_state = Draw3DState {
                primitive: PrimitiveType::TriangleList,
                is_rhw: false,
                has_normal: true,
                has_diffuse: true,
                world_matrix: StageState::identity_matrix(),
                view_matrix: state.view_matrix,
                proj_matrix: state.proj_matrix,
                pixel_viewport: state.viewport,
                logical_viewport: state.logical_viewport,
                material: MaterialDesc {
                    diffuse: [1.0, 1.0, 1.0, 1.0],
                    ambient: [1.0, 1.0, 1.0, 1.0],
                    emissive: [0.0, 0.0, 0.0, 0.0],
                },
                semantic_material: sem,
                stages: [stage0, StageState::default_stage(1)],
                pbr_maps,
                lighting_enable: true,
                fog_enable: false,
                z_enable: false,
                z_write_enable: false,
                z_func: CompareFunc::Always,
                cull_mode: CullMode::None,
                alpha_blend_enable: face.has_alpha,
                src_blend: if face.has_alpha {
                    BlendFactor::SrcAlpha
                } else {
                    BlendFactor::One
                },
                dst_blend: if face.has_alpha {
                    BlendFactor::InvSrcAlpha
                } else {
                    BlendFactor::Zero
                },
                alpha_test_enable: false,
                alpha_to_coverage: false,
                ..Draw3DState::default()
            };

            engine.draw_3d(&draw_state, &verts, Some(&CubeMapFace::FACE_INDICES))?;
            submitted += 1;
        }
        Ok(submitted)
    }
}

fn watched_paths_for_prefix(prefix: &str) -> Vec<String> {
    let base = format!("COMMON/cabs/{prefix}");
    let mut paths = Vec::with_capacity(1 + CubeMapFace::ALL.len() * 4);
    paths.push(format!("{base}/cabin_cube.ini"));
    for face in CubeMapFace::ALL {
        let stem = face.stem();
        paths.push(format!("{base}/{stem}.png"));
        paths.push(format!("{base}/{stem}_normal.png"));
        paths.push(format!("{base}/{stem}_roughness.png"));
        paths.push(format!("{base}/{stem}_emissive.png"));
    }
    paths
}

fn collect_tracked_metadata(vfs: &dyn Vfs, prefix: &str) -> BTreeMap<String, Option<(u64, i128)>> {
    let mut map = BTreeMap::new();
    for path in watched_paths_for_prefix(prefix) {
        let meta = vfs.stat(&path).ok().map(|m| (m.size, m.mtime_nanos));
        map.insert(path, meta);
    }
    map
}

fn load_cubemap_cabin_from_vfs(
    engine: &mut RenderEngine,
    vfs: &dyn Vfs,
    prefix: &str,
    cache_key: &str,
) -> Result<Option<LoadedCubeMapCabin>, String> {
    let base = format!("COMMON/cabs/{prefix}");
    let front_path = format!("{base}/front.png");
    if vfs.stat(&front_path).is_err() {
        return Ok(None);
    }

    let ini_path = format!("{base}/cabin_cube.ini");
    let manifest = if vfs.stat(&ini_path).is_ok() {
        let bytes = vfs
            .read(&ini_path)
            .map_err(|e| format!("failed reading '{ini_path}': {e}"))?;
        let text = String::from_utf8_lossy(&bytes);
        CubeMapCabinManifest::parse(&text)?
    } else {
        CubeMapCabinManifest::default()
    };

    let tracked_files = collect_tracked_metadata(vfs, prefix);
    let max_dim = engine.adapter_info().max_texture_dimension_2d.max(64);
    let mut uploaded: Vec<UploadedCubeFace> = Vec::new();
    let mut face_masks: Vec<(CubeMapFace, u32, u32, Vec<bool>)> = Vec::new();

    for face in CubeMapFace::ALL {
        let stem = face.stem();
        let albedo_path = format!("{base}/{stem}.png");
        if vfs.stat(&albedo_path).is_err() {
            continue;
        }
        match upload_cube_face(engine, vfs, &base, face, max_dim) {
            Ok((f, mask_opt)) => {
                if let Some((mw, mh, mask)) = mask_opt {
                    face_masks.push((face, mw, mh, mask));
                }
                uploaded.push(f);
            }
            Err(err) => {
                for mut done in uploaded {
                    done.destroy(engine);
                }
                return Err(format!("face '{albedo_path}': {err}"));
            }
        }
    }

    if uploaded.is_empty() {
        return Ok(None);
    }

    let mask_refs: Vec<(CubeMapFace, u32, u32, &[bool])> = face_masks
        .iter()
        .map(|(f, w, h, m)| (*f, *w, *h, m.as_slice()))
        .collect();
    let window_map = CabinWindowMap::from_cubemap_masks(&mask_refs);

    Ok(Some(LoadedCubeMapCabin {
        prefix: prefix.to_owned(),
        cache_key: cache_key.to_owned(),
        manifest,
        faces: uploaded,
        window_map,
        tracked_files,
    }))
}

type FaceCutoutMask = (u32, u32, Vec<bool>);

fn upload_cube_face(
    engine: &mut RenderEngine,
    vfs: &dyn Vfs,
    base: &str,
    face: CubeMapFace,
    max_dim: u32,
) -> Result<(UploadedCubeFace, Option<FaceCutoutMask>), String> {
    let stem = face.stem();
    let albedo_path = format!("{base}/{stem}.png");
    let raw = vfs
        .read(&albedo_path)
        .map_err(|e| format!("read error: {e}"))?;
    let decoded = decode_png_rgba8(&raw).map_err(|e| format!("PNG decode error: {e}"))?;
    let (w, h, mut rgba) =
        clamp_rgba8_to_max_dim(decoded.width, decoded.height, decoded.rgba, max_dim, true);
    let has_alpha = rgba.as_chunks::<4>().0.iter().any(|px| px[3] < 250);
    let cutout_mask = has_alpha.then(|| {
        let mask: Vec<bool> = rgba
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[3] < 128)
            .collect();
        (w, h, mask)
    });
    let albedo = if has_alpha {
        dilate_opaque_rgb(w, h, &mut rgba, 4);
        let mip_storage = build_alpha_weighted_mip_chain(w, h, &rgba);
        let mip_refs: Vec<Rgba8MipLevel<'_>> = mip_storage
            .iter()
            .map(|(mw, mh, data)| Rgba8MipLevel {
                width: *mw,
                height: *mh,
                data: data.as_slice(),
            })
            .collect();
        engine
            .upload_rgba8_mips_with_space(
                TextureId::INVALID,
                &mip_refs,
                false,
                false,
                TextureColorSpace::Srgb,
            )
            .map_err(|e| format!("GPU albedo upload error: {e}"))?
    } else {
        engine
            .upload_rgba8_mips_with_space(
                TextureId::INVALID,
                &[Rgba8MipLevel {
                    width: w,
                    height: h,
                    data: &rgba,
                }],
                false,
                true,
                TextureColorSpace::Srgb,
            )
            .map_err(|e| format!("GPU albedo upload error: {e}"))?
    };

    let mut pbr_maps = PbrTextureMaps::default();

    // Optional OpenGL +Y normal sidecar (linear)
    let norm_path = format!("{base}/{stem}_normal.png");
    if vfs.stat(&norm_path).is_ok() {
        match upload_sidecar_face_png(engine, vfs, &norm_path, max_dim, TextureColorSpace::Linear) {
            Ok(id) => {
                pbr_maps.normal = id;
                pbr_maps.mask |= PBR_MAP_NORMAL;
            }
            Err(err) => {
                destroy_face_textures(engine, albedo, &mut pbr_maps);
                return Err(format!("normal sidecar '{norm_path}': {err}"));
            }
        }
    }

    // Optional roughness sidecar (linear; packed in R channel, metallic G = 0)
    let rough_path = format!("{base}/{stem}_roughness.png");
    if vfs.stat(&rough_path).is_ok() {
        match upload_roughness_sidecar_png(engine, vfs, &rough_path, max_dim) {
            Ok(id) => {
                pbr_maps.roughness_metallic = id;
                pbr_maps.mask |= PBR_MAP_ROUGHNESS;
            }
            Err(err) => {
                destroy_face_textures(engine, albedo, &mut pbr_maps);
                return Err(format!("roughness sidecar '{rough_path}': {err}"));
            }
        }
    }

    // Optional emissive sidecar (sRGB)
    let em_path = format!("{base}/{stem}_emissive.png");
    if vfs.stat(&em_path).is_ok() {
        match upload_sidecar_face_png(engine, vfs, &em_path, max_dim, TextureColorSpace::Srgb) {
            Ok(id) => {
                pbr_maps.emissive = id;
                pbr_maps.mask |= PBR_MAP_EMISSIVE;
            }
            Err(err) => {
                destroy_face_textures(engine, albedo, &mut pbr_maps);
                return Err(format!("emissive sidecar '{em_path}': {err}"));
            }
        }
    }

    Ok((
        UploadedCubeFace {
            face,
            albedo,
            width: w,
            height: h,
            has_alpha,
            pbr_maps,
        },
        cutout_mask,
    ))
}

fn destroy_face_textures(engine: &mut RenderEngine, albedo: TextureId, pbr: &mut PbrTextureMaps) {
    if albedo.is_valid() {
        engine.destroy_texture(albedo);
    }
    if pbr.normal.is_valid() {
        engine.destroy_texture(pbr.normal);
        pbr.normal = TextureId::INVALID;
    }
    if pbr.roughness_metallic.is_valid() {
        engine.destroy_texture(pbr.roughness_metallic);
        pbr.roughness_metallic = TextureId::INVALID;
    }
    if pbr.emissive.is_valid() {
        engine.destroy_texture(pbr.emissive);
        pbr.emissive = TextureId::INVALID;
    }
    pbr.mask = 0;
}

fn upload_sidecar_face_png(
    engine: &mut RenderEngine,
    vfs: &dyn Vfs,
    path: &str,
    max_dim: u32,
    space: TextureColorSpace,
) -> Result<TextureId, String> {
    let raw = vfs.read(path).map_err(|e| format!("read error: {e}"))?;
    let decoded = decode_png_rgba8(&raw).map_err(|e| format!("PNG decode error: {e}"))?;
    let (w, h, rgba) =
        clamp_rgba8_to_max_dim(decoded.width, decoded.height, decoded.rgba, max_dim, false);
    engine
        .upload_rgba8_mips_with_space(
            TextureId::INVALID,
            &[Rgba8MipLevel {
                width: w,
                height: h,
                data: &rgba,
            }],
            false,
            true,
            space,
        )
        .map_err(|e| format!("GPU upload error: {e}"))
}

fn upload_roughness_sidecar_png(
    engine: &mut RenderEngine,
    vfs: &dyn Vfs,
    path: &str,
    max_dim: u32,
) -> Result<TextureId, String> {
    let raw = vfs.read(path).map_err(|e| format!("read error: {e}"))?;
    let decoded = decode_png_rgba8(&raw).map_err(|e| format!("PNG decode error: {e}"))?;
    let (w, h, mut rgba) =
        clamp_rgba8_to_max_dim(decoded.width, decoded.height, decoded.rgba, max_dim, false);
    // Pack into OpenKOR's (R = roughness, G = metallic = 0, B = 0, A = 255) linear map.
    for px in rgba.as_chunks_mut::<4>().0 {
        px[1] = 0;
        px[2] = 0;
        px[3] = 255;
    }
    engine
        .upload_rgba8_mips_with_space(
            TextureId::INVALID,
            &[Rgba8MipLevel {
                width: w,
                height: h,
                data: &rgba,
            }],
            false,
            true,
            TextureColorSpace::Linear,
        )
        .map_err(|e| format!("GPU upload error: {e}"))
}

/// Repeatedly 2× box-downsamples RGBA8 until both dimensions fit within `max_dim`.
fn clamp_rgba8_to_max_dim(
    mut w: u32,
    mut h: u32,
    mut rgba: Vec<u8>,
    max_dim: u32,
    alpha_weighted: bool,
) -> (u32, u32, Vec<u8>) {
    let limit = max_dim.max(1);
    while w > limit || h > limit {
        let (nw, nh, next) = downsample_rgba8_box_2x(w, h, &rgba, alpha_weighted);
        w = nw;
        h = nh;
        rgba = next;
    }
    (w, h, rgba)
}

/// Bleeds strictly opaque (`alpha >= 200`) RGB into transparent pixels over `passes` 8-neighbor
/// iterations so bilinear filtering and mipmaps never introduce dark fringes on window borders.
fn dilate_opaque_rgb(width: u32, height: u32, rgba: &mut [u8], passes: usize) {
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba.len() < w * h * 4 {
        return;
    }
    let mut valid = vec![false; w * h];
    for i in 0..(w * h) {
        valid[i] = rgba[i * 4 + 3] >= 200;
    }
    let mut next_rgb = vec![0u8; w * h * 3];
    let mut next_valid = valid.clone();
    const OFFSETS: [(isize, isize); 8] = [
        (-1, -1),
        (0, -1),
        (1, -1),
        (-1, 0),
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
    ];

    for _ in 0..passes {
        let mut changed = false;
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if valid[idx] {
                    next_rgb[idx * 3] = rgba[idx * 4];
                    next_rgb[idx * 3 + 1] = rgba[idx * 4 + 1];
                    next_rgb[idx * 3 + 2] = rgba[idx * 4 + 2];
                    continue;
                }
                let mut sr = 0u32;
                let mut sg = 0u32;
                let mut sb = 0u32;
                let mut cnt = 0u32;
                for (dx, dy) in OFFSETS {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                        let nidx = (ny as usize) * w + (nx as usize);
                        if valid[nidx] {
                            sr += u32::from(rgba[nidx * 4]);
                            sg += u32::from(rgba[nidx * 4 + 1]);
                            sb += u32::from(rgba[nidx * 4 + 2]);
                            cnt += 1;
                        }
                    }
                }
                if let Some(r_avg) = (sr + cnt / 2).checked_div(cnt)
                    && let Some(g_avg) = (sg + cnt / 2).checked_div(cnt)
                    && let Some(b_avg) = (sb + cnt / 2).checked_div(cnt)
                {
                    next_rgb[idx * 3] = r_avg as u8;
                    next_rgb[idx * 3 + 1] = g_avg as u8;
                    next_rgb[idx * 3 + 2] = b_avg as u8;
                    next_valid[idx] = true;
                    changed = true;
                } else {
                    next_rgb[idx * 3] = rgba[idx * 4];
                    next_rgb[idx * 3 + 1] = rgba[idx * 4 + 1];
                    next_rgb[idx * 3 + 2] = rgba[idx * 4 + 2];
                }
            }
        }
        if !changed {
            break;
        }
        for i in 0..(w * h) {
            if next_valid[i] && !valid[i] {
                rgba[i * 4] = next_rgb[i * 3];
                rgba[i * 4 + 1] = next_rgb[i * 3 + 1];
                rgba[i * 4 + 2] = next_rgb[i * 3 + 2];
            }
        }
        valid.copy_from_slice(&next_valid);
    }
}

fn downsample_rgba8_box_2x(
    width: u32,
    height: u32,
    src: &[u8],
    alpha_weighted: bool,
) -> (u32, u32, Vec<u8>) {
    let w = width as usize;
    let h = height as usize;
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0u8; nw * nh * 4];

    for dy in 0..nh {
        let sy0 = (dy * 2).min(h - 1);
        let sy1 = (dy * 2 + 1).min(h - 1);
        for dx in 0..nw {
            let sx0 = (dx * 2).min(w - 1);
            let sx1 = (dx * 2 + 1).min(w - 1);
            let samples = [
                (sy0 * w + sx0) * 4,
                (sy0 * w + sx1) * 4,
                (sy1 * w + sx0) * 4,
                (sy1 * w + sx1) * 4,
            ];
            let mut sum_a = 0u32;
            let mut w_r = 0u32;
            let mut w_g = 0u32;
            let mut w_b = 0u32;
            let mut sum_w = 0u32;
            let mut plain_r = 0u32;
            let mut plain_g = 0u32;
            let mut plain_b = 0u32;
            for base in samples {
                let r = u32::from(src[base]);
                let g = u32::from(src[base + 1]);
                let b = u32::from(src[base + 2]);
                let a = u32::from(src[base + 3]);
                sum_a += a;
                plain_r += r;
                plain_g += g;
                plain_b += b;
                if alpha_weighted && a > 0 {
                    w_r += r * a;
                    w_g += g * a;
                    w_b += b * a;
                    sum_w += a;
                }
            }
            let out_base = (dy * nw + dx) * 4;
            if alpha_weighted && sum_w > 0 {
                dst[out_base] = ((w_r + sum_w / 2) / sum_w) as u8;
                dst[out_base + 1] = ((w_g + sum_w / 2) / sum_w) as u8;
                dst[out_base + 2] = ((w_b + sum_w / 2) / sum_w) as u8;
            } else {
                dst[out_base] = ((plain_r + 2) / 4) as u8;
                dst[out_base + 1] = ((plain_g + 2) / 4) as u8;
                dst[out_base + 2] = ((plain_b + 2) / 4) as u8;
            }
            dst[out_base + 3] = ((sum_a + 2) / 4) as u8;
        }
    }
    (nw as u32, nh as u32, dst)
}

fn build_alpha_weighted_mip_chain(
    width: u32,
    height: u32,
    base_rgba: &[u8],
) -> Vec<(u32, u32, Vec<u8>)> {
    let mut levels = vec![(width, height, base_rgba.to_vec())];
    let mut cw = width;
    let mut ch = height;
    while cw > 1 || ch > 1 {
        let prev = &levels.last().expect("non-empty mip chain").2;
        let (nw, nh, next) = downsample_rgba8_box_2x(cw, ch, prev, true);
        levels.push((nw, nh, next));
        cw = nw;
        ch = nh;
    }
    levels
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::scene_submit::build_perspective_proj;
    use crate::types::{
        ClearFlags, ForwardHemiViewDesc, ReadbackFormat, ReadbackSource, ReflectionQuality,
        RenderConfig,
    };
    use openkor_formats::png::encode_rgba_png;
    use openkor_math::Mat3x4;
    use openkor_scene::build_d3d_camera_matrices;
    use openkor_vfs::{MemoryVfs, VfsDirEntry, VfsError, VfsMetadata};

    struct TestMtimeVfs {
        inner: MemoryVfs,
        mtimes: Mutex<BTreeMap<String, i128>>,
    }

    impl TestMtimeVfs {
        fn new() -> Self {
            Self {
                inner: MemoryVfs::new(),
                mtimes: Mutex::new(BTreeMap::new()),
            }
        }

        fn write_with_mtime(&self, path: &str, data: &[u8], mtime_nanos: i128) {
            if let Some((parent, _)) = path.rsplit_once('/') {
                self.inner.create_dir_all(parent).expect("create test dirs");
            }
            self.inner.write(path, data).expect("write test vfs");
            self.mtimes
                .lock()
                .unwrap()
                .insert(path.to_ascii_lowercase(), mtime_nanos);
        }
    }

    impl Vfs for TestMtimeVfs {
        fn read(&self, path: &str) -> Result<Vec<u8>, VfsError> {
            self.inner.read(path)
        }
        fn write(&self, path: &str, data: &[u8]) -> Result<(), VfsError> {
            self.inner.write(path, data)
        }
        fn write_atomic(&self, path: &str, data: &[u8]) -> Result<(), VfsError> {
            self.inner.write_atomic(path, data)
        }
        fn stat(&self, path: &str) -> Result<VfsMetadata, VfsError> {
            let mut m = self.inner.stat(path)?;
            if let Some(&t) = self.mtimes.lock().unwrap().get(&path.to_ascii_lowercase()) {
                m.mtime_nanos = t;
            }
            Ok(m)
        }
        fn list_dir(&self, dir: &str) -> Result<Vec<VfsDirEntry>, VfsError> {
            self.inner.list_dir(dir)
        }
        fn create_dir_all(&self, path: &str) -> Result<(), VfsError> {
            self.inner.create_dir_all(path)
        }
        fn remove_file(&self, path: &str) -> Result<(), VfsError> {
            self.mtimes
                .lock()
                .unwrap()
                .remove(&path.to_ascii_lowercase());
            self.inner.remove_file(path)
        }
    }

    fn solid_png(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
        let mut buf = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            buf.extend_from_slice(&rgba);
        }
        encode_rgba_png(w, h, &buf).expect("encode solid png")
    }

    fn cutout_window_png(w: u32, h: u32, frame: [u8; 4]) -> Vec<u8> {
        let mut buf = vec![0u8; (w * h * 4) as usize];
        let mid_start = (h * 45) / 100;
        let mid_end = (h * 55) / 100;
        for y in 0..h {
            for x in 0..w {
                let idx = ((y * w + x) * 4) as usize;
                // Top transparent window (a=0), middle smooth anti-aliased seal (a=128), bottom opaque frame (a=255).
                if y < mid_start {
                    buf[idx..idx + 4].copy_from_slice(&[0, 0, 0, 0]);
                } else if y < mid_end {
                    buf[idx..idx + 4].copy_from_slice(&[frame[0], frame[1], frame[2], 128]);
                } else {
                    buf[idx..idx + 4].copy_from_slice(&frame);
                }
            }
        }
        encode_rgba_png(w, h, &buf).expect("encode cutout png")
    }

    fn test_frame_state(w: u32, h: u32, backlight: f32) -> CubeMapCabinFrameState {
        let proj_3x4 = build_perspective_proj(1.6, 1.6 * (h as f32 / w as f32), false, None);
        let (view_4x4, _) = build_d3d_camera_matrices(&Mat3x4::IDENTITY, &proj_3x4, 0.05, None);
        let near = 0.05_f32;
        let far = 50.0_f32;
        let d = far - near;
        let mut proj_4x4 = [0.0f32; 16];
        proj_4x4[0] = proj_3x4.m[0];
        proj_4x4[5] = proj_3x4.m[8];
        proj_4x4[10] = far / d;
        proj_4x4[11] = 1.0;
        proj_4x4[14] = -(near * far / d);
        CubeMapCabinFrameState {
            view_matrix: view_4x4,
            proj_matrix: proj_4x4,
            viewport: PixelViewport::full(w, h),
            logical_viewport: LogicalViewport::new(0.0, 0.0, w as f32, h as f32),
            half_extent: 1.75,
            backlight_intensity: backlight,
        }
    }

    #[test]
    fn cubemap_cabin_quads_align_half_texel_and_inward_normals() {
        for face in CubeMapFace::ALL {
            let verts = face.build_mesh(1.75, 1024, 512);
            assert_eq!(verts.len(), 25);
            assert_eq!(CubeMapFace::FACE_INDICES.len(), 96);
            // Verify half-texel inset UVs on outer corners (0=TL, 4=TR, 20=BL, 24=BR).
            let eps = 1e-6;
            assert!((verts[0].uv0[0] - 0.5 / 1024.0).abs() < eps);
            assert!((verts[4].uv0[0] - (1.0 - 0.5 / 1024.0)).abs() < eps);
            assert!((verts[0].uv0[1] - 0.5 / 512.0).abs() < eps);
            assert!((verts[24].uv0[1] - (1.0 - 0.5 / 512.0)).abs() < eps);
            // Verify T x B aligns strictly inward (dot(T x B, N) > 0.55) on every vertex,
            // matching common_cotangent.wgsl OpenGL +Y convention.
            let p0 = verts[0].pos;
            let p1 = verts[4].pos;
            let p3 = verts[20].pos;
            let t = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let b = [p0[0] - p3[0], p0[1] - p3[1], p0[2] - p3[2]];
            let cross = [
                t[1] * b[2] - t[2] * b[1],
                t[2] * b[0] - t[0] * b[2],
                t[0] * b[1] - t[1] * b[0],
            ];
            let len = (cross[0] * cross[0] + cross[1] * cross[1] + cross[2] * cross[2]).sqrt();
            for v in &verts {
                let n = v.normal;
                let dot = (cross[0] * n[0] + cross[1] * n[1] + cross[2] * n[2]) / len;
                assert!(
                    dot > 0.55,
                    "{face:?}: T x B must face strictly inward (dot={dot})"
                );
            }
        }
        // Verify bit-identical shared edge normals between Front TR..BR and Right TL..BL!
        let f_verts = CubeMapFace::Front.build_mesh(1.75, 2048, 2048);
        let r_verts = CubeMapFace::Right.build_mesh(1.75, 1024, 1024);
        for row in 0..=4 {
            let fn_v = f_verts[row * 5 + 4].normal;
            let rn_v = r_verts[row * 5].normal;
            for k in 0..3 {
                assert!(
                    (fn_v[k] - rn_v[k]).abs() < 1e-6,
                    "shared +45° edge normal must be continuous across Front|Right"
                );
            }
        }
    }

    #[test]
    fn cubemap_cabin_manifest_validates_schema_and_defaults() {
        let ok = CubeMapCabinManifest::parse(
            "\u{feff}[CUBEMAP]\nschema_version = 1\nallow_360 = true\nbacklight_gain = 2.0\nroughness = 0.75\n",
        )
        .expect("valid manifest with UTF-8 BOM");
        assert_eq!(ok.schema_version, 1);
        assert!(ok.allow_360);
        assert!((ok.backlight_gain - 2.0).abs() < 1e-6);
        assert!((ok.roughness - 0.75).abs() < 1e-6);

        let err = CubeMapCabinManifest::parse("\u{feff}[CUBEMAP]\nschema_version = 99\n");
        assert!(
            err.is_err(),
            "unsupported schema_version with UTF-8 BOM must be rejected"
        );
    }

    #[test]
    fn cubemap_cabin_clamp_alpha_weighted_prevents_black_cutout_halo() {
        // 8x8 cutout: top 3 rows transparent [0,0,0,0], bottom 5 rows bright opaque [200,180,160,255].
        let mut rgba = vec![0u8; 8 * 8 * 4];
        for y in 3..8 {
            for x in 0..8 {
                let i = (y * 8 + x) * 4;
                rgba[i..i + 4].copy_from_slice(&[200, 180, 160, 255]);
            }
        }
        let (nw, nh, down) = clamp_rgba8_to_max_dim(8, 8, rgba, 4, true);
        assert_eq!((nw, nh), (4, 4));
        // Row 1 straddles transparent row 2 and opaque row 3 -> RGB must stay [200,180,160] (not 100)!
        let edge_px = &down[(4) * 4..(4) * 4 + 4];
        assert!(
            edge_px[0] >= 195 && edge_px[1] >= 175 && edge_px[2] >= 155,
            "alpha-weighted clamp must not bleed black into cutout edge: {edge_px:?}"
        );
    }

    #[test]
    fn cubemap_cabin_offscreen_emissive_gating_cab_msaa_hot_reload_and_teardown() {
        let _gpu_guard = crate::LIB_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (w, h) = (128u32, 128u32);
        let mut engine = RenderEngine::new_offscreen(RenderConfig {
            width: w,
            height: h,
            msaa_samples: 4,
            ..RenderConfig::default()
        })
        .expect("offscreen RenderEngine");
        // Enable High reflections so `cab_1x` is allocated and `begin_cab_msaa_pass()` is active.
        engine.set_reflection_quality(ReflectionQuality::High);

        let vfs = TestMtimeVfs::new();
        // Heterogeneous 4-face pack: front (64x64 smooth cutout + emissive + normal), left/right/top (32x32/16x16)
        vfs.write_with_mtime(
            "COMMON/cabs/Zil/front.png",
            &cutout_window_png(64, 64, [24, 28, 26, 255]),
            1_000,
        );
        vfs.write_with_mtime(
            "COMMON/cabs/Zil/front_normal.png",
            &solid_png(64, 64, [128, 128, 255, 255]),
            1_000,
        );
        vfs.write_with_mtime(
            "COMMON/cabs/Zil/front_emissive.png",
            &solid_png(64, 64, [20, 235, 40, 255]),
            1_000,
        );
        vfs.write_with_mtime(
            "COMMON/cabs/Zil/left.png",
            &solid_png(32, 32, [30, 34, 32, 255]),
            1_000,
        );
        vfs.write_with_mtime(
            "COMMON/cabs/Zil/right.png",
            &solid_png(32, 32, [30, 34, 32, 255]),
            1_000,
        );
        vfs.write_with_mtime(
            "COMMON/cabs/Zil/top.png",
            &solid_png(16, 16, [20, 22, 20, 255]),
            1_000,
        );
        vfs.write_with_mtime(
            "COMMON/cabs/Zil/cabin_cube.ini",
            b"[CUBEMAP]\nschema_version = 1\nallow_360 = true\nbacklight_gain = 1.6\n",
            1_000,
        );

        let mut bank = CubeMapCabinBank::new();
        assert!(bank.ensure_loaded_for_prefix(&mut engine, &vfs, "Zil"));
        assert_eq!(bank.active_face_count(), 4);
        assert!(
            bank.active_window_map().is_some(),
            "CubeMap front face top cutout must populate active_window_map"
        );
        // 4 albedos + front_normal + front_emissive = 6 GPU textures (absent bottom/back allocate 0).
        assert_eq!(bank.active_texture_count(), 6);
        // allow_360=true in ini must stay false while back.png is absent!
        assert!(!bank.allows_360());

        // Render over a bright blue sky backdrop inside `CabMsaa` and read back (top_sky_b, mid_blend_b, bot_dash_g).
        let render_sample = |engine: &mut RenderEngine,
                             bank: &CubeMapCabinBank,
                             backlight: f32,
                             use_cab_msaa: bool|
         -> (f32, f32, f32) {
            engine.clear(
                ClearFlags::COLOR_AND_DEPTH,
                [0.15, 0.35, 0.85, 1.0],
                1.0,
                None,
            );
            let cab_msaa_active = if use_cab_msaa {
                engine.begin_cab_msaa_pass()
            } else {
                false
            };
            let hemi = ForwardHemiViewDesc {
                sky_ambient: [0.05, 0.05, 0.05, 1.0],
                ground_ambient: [0.04, 0.04, 0.04, 1.0],
                hemi_up: [0.0, 0.0, 1.0],
                directional_lights: &[],
                local_lights: &[],
            };
            engine.begin_forward_hemi_view(&hemi);
            let draws = bank
                .render(engine, &test_frame_state(w, h, backlight))
                .expect("render cubemap");
            assert_eq!(draws, bank.active_face_count());
            engine.end_forward_hemi_view();
            if cab_msaa_active {
                engine.end_cab_msaa_pass();
            }
            engine.resolve_hdr_to_ldr();
            engine.present().expect("present");
            let mut rgba = vec![0u8; (w * h * 4) as usize];
            engine
                .readback(
                    ReadbackSource::Scene,
                    None,
                    &mut rgba,
                    w,
                    h,
                    (w * 4) as usize,
                    ReadbackFormat::Rgba8,
                )
                .expect("readback");
            let top_idx = ((20 * w + 64) * 4) as usize;
            let mid_idx = ((64 * w + 64) * 4) as usize;
            let bot_idx = ((104 * w + 64) * 4) as usize;
            (
                f32::from(rgba[top_idx + 2]),
                f32::from(rgba[mid_idx + 2]),
                f32::from(rgba[bot_idx + 1]),
            )
        };

        // Test both CabMsaa (desktop 4x MSAA) and direct SceneHDR paths!
        for use_cab_msaa in [true, false] {
            let (top_b_day, mid_b_day, bot_g_day) =
                render_sample(&mut engine, &bank, 0.0, use_cab_msaa);
            let (top_b_night, _mid_b_night, bot_g_night) =
                render_sample(&mut engine, &bank, 1.0, use_cab_msaa);
            assert!(
                top_b_day > 150.0 && top_b_night > 150.0,
                "cutout window must let sky show cleanly (cab_msaa={use_cab_msaa}, day={top_b_day}, night={top_b_night})"
            );
            assert!(
                mid_b_day > 45.0 && mid_b_day < top_b_day - 20.0,
                "smooth alpha=128 edge must blend smoothly over sky without discard or black halo (cab_msaa={use_cab_msaa}, top={top_b_day}, mid={mid_b_day})"
            );
            assert!(
                bot_g_night > bot_g_day + 80.0,
                "nighttime backlight must illuminate front_emissive.png cleanly (cab_msaa={use_cab_msaa}, day={bot_g_day}, night={bot_g_night})"
            );
        }

        // Hot reload: adding back.png with non-zero mtime triggers has_changed_on_disk and enables allow_360!
        assert!(!bank.has_changed_on_disk(&vfs));
        vfs.write_with_mtime(
            "COMMON/cabs/Zil/back.png",
            &solid_png(16, 16, [25, 25, 25, 255]),
            2_000,
        );
        assert!(bank.has_changed_on_disk(&vfs));
        assert!(bank.reload_active(&mut engine, &vfs));
        assert_eq!(bank.active_face_count(), 5);
        assert!(bank.active_window_map().is_some());
        assert_eq!(bank.active_texture_count(), 7);
        assert!(bank.allows_360());
        assert!(!bank.has_changed_on_disk(&vfs));

        // Hot reload: updating cabin_cube.ini with [MIRROR_L]/[MIRROR_R] updates active_mirror_override!
        assert_eq!(bank.active_mirror_override(true), None);
        assert_eq!(bank.active_mirror_override(false), None);
        vfs.write_with_mtime(
            "COMMON/cabs/Zil/cabin_cube.ini",
            b"[CUBEMAP]\nschema_version = 1\nallow_360 = 1\n\n[MIRROR_L]\nyaw_deg = -49.5\npitch_deg = -7.0\nwidth = 0.11\nheight = 0.26\ntilt_deg = 15.0\n\n[MIRROR_R]\nenabled = 0\n",
            2_500,
        );
        assert!(bank.has_changed_on_disk(&vfs));
        assert!(bank.reload_active(&mut engine, &vfs));
        let ml = bank
            .active_mirror_override(true)
            .expect("left mirror override after reload");
        assert!(ml.enabled);
        assert_eq!(ml.yaw_deg, Some(-49.5));
        assert_eq!(ml.pitch_deg, Some(-7.0));
        assert_eq!(ml.width, Some(0.11));
        assert_eq!(ml.height, Some(0.26));
        assert_eq!(ml.tilt_deg, Some(15.0));
        let mr = bank
            .active_mirror_override(false)
            .expect("right mirror override after reload");
        assert!(!mr.enabled);
        assert_eq!(mr.yaw_deg, None);

        // Mid-write corrupt PNG during hot reload must retain prior active cabin atomically!
        vfs.write_with_mtime("COMMON/cabs/Zil/front.png", b"NOT_A_PNG", 3_000);
        assert!(bank.has_changed_on_disk(&vfs));
        assert!(bank.reload_active(&mut engine, &vfs));
        assert_eq!(bank.active_face_count(), 5);
        assert!(bank.active_window_map().is_some());
        assert_eq!(bank.active_texture_count(), 7);

        // Zero mtime_nanos (Android APK asset) must be a safe no-op for has_changed_on_disk.
        vfs.write_with_mtime(
            "COMMON/cabs/Zil/front.png",
            &cutout_window_png(64, 64, [24, 28, 26, 255]),
            0,
        );
        assert!(!bank.has_changed_on_disk(&vfs));

        // Unsupported schema_version in a separate prefix rejects cleanly without leaking.
        vfs.write_with_mtime(
            "COMMON/cabs/Bad/front.png",
            &solid_png(16, 16, [10, 10, 10, 255]),
            1_000,
        );
        vfs.write_with_mtime(
            "COMMON/cabs/Bad/cabin_cube.ini",
            b"[CUBEMAP]\nschema_version = 99\n",
            1_000,
        );
        assert!(!bank.ensure_loaded_for_prefix(&mut engine, &vfs, "Bad"));
        assert!(!bank.has_active_cabin());
        assert_eq!(bank.active_texture_count(), 0);
    }

    #[test]
    fn manifest_parses_optional_mirror_overrides_and_clamps_safely() {
        // 1. Backward compatibility: no mirror sections or empty [MIRROR_L] yields None.
        let vanilla =
            CubeMapCabinManifest::parse("[CUBEMAP]\nschema_version = 1\n\n[MIRROR_L]\n").unwrap();
        assert_eq!(vanilla.mirror_left, None);
        assert_eq!(vanilla.mirror_right, None);

        // 2. Valid overrides default enabled = true when omitted, clamp out-of-range finite floats,
        //    and safely ignore malformed/non-finite floats.
        let parsed = CubeMapCabinManifest::parse(
            "[CUBEMAP]\nschema_version = 1\n\
             [MIRROR_L]\nyaw_deg = -250.0\npitch_deg = 95.0\nwidth = 0.01\nheight = 5.0\ntilt_deg = -90.0\n\
             [MIRROR_R]\nenabled = false\nyaw_deg = NaN\npitch_deg = inf\nwidth = nope\nheight = 0.22\n",
        )
        .unwrap();
        let ml = parsed.mirror_left.expect("mirror_left");
        assert!(ml.enabled);
        assert_eq!(ml.yaw_deg, Some(-170.0));
        assert_eq!(ml.pitch_deg, Some(60.0));
        assert_eq!(ml.width, Some(0.04));
        assert_eq!(ml.height, Some(0.80));
        assert_eq!(ml.tilt_deg, Some(-60.0));

        let mr = parsed.mirror_right.expect("mirror_right");
        assert!(!mr.enabled);
        assert_eq!(mr.yaw_deg, None);
        assert_eq!(mr.pitch_deg, None);
        assert_eq!(mr.width, None);
        assert_eq!(mr.height, Some(0.22));
        assert_eq!(mr.tilt_deg, None);

        // 3. Section containing solely malformed floats yields None rather than a bogus override.
        let only_bad = CubeMapCabinManifest::parse(
            "[CUBEMAP]\nschema_version = 1\n[MIRROR_L]\nyaw_deg = abc\nwidth = NaN\n",
        )
        .unwrap();
        assert_eq!(only_bad.mirror_left, None);
    }

    #[test]
    fn cabin_window_map_clears_a_pillars_and_leaves_clear_mirrors_untouched() {
        let mut map = CabinWindowMap::new_opaque();
        // Right side window at yaw [+72..+100], pitch [-12..+8] (right A-pillar blocks +66..+71).
        for pb in 0..CabinWindowMap::PITCH_BINS {
            let p = CabinWindowMap::PITCH_MIN_DEG + pb as i32;
            for yb in 0..CabinWindowMap::YAW_BINS {
                let y = CabinWindowMap::YAW_MIN_DEG + yb as i32;
                // Sloped A-pillar at bottom (+72 at pitch <= 0, +68 at pitch > 5).
                let pillar_edge = if p <= 0 { 72 } else { 70 };
                if (pillar_edge..=100).contains(&y) && (-12..=8).contains(&p) {
                    map.set_clear(yb, pb, true);
                }
            }
        }
        assert!(map.has_windows());
        // Already-clear mirror at (+82, -3) stays untouched.
        assert_eq!(
            map.fit_mirror_in_window(82.0, -3.0, 2.0, 3.5, false),
            (82.0, -3.0)
        );

        // Peterbilt-style mirror behind right A-pillar at (+69, -3) must shift minimally outward
        // horizontally (preferring +5..6 deg outward over jumping +10 deg upward!).
        let (yr, pr) = map.fit_mirror_in_window(69.0, -3.0, 2.0, 3.5, false);
        assert!(
            (74.0..=76.0).contains(&yr),
            "expected minimal outward shift past +72 pillar (got yaw={yr})"
        );
        assert!(
            (pr - (-3.0)).abs() <= 1.0,
            "horizontal exit must keep natural mirror height instead of jumping up (got pitch={pr})"
        );
        assert!(map.box_visibility(yr, pr, 2.0, 3.5) >= 0.92);

        // Mirror sitting above the top roof edge (+82, +9) clamps vertically down into the window
        // (window bins [-12..=8] span [-12.0, +9.0), so `9.0 - 3.5 - 0.5 = 5.0`).
        let (yr2, pr2) = map.fit_mirror_in_window(82.0, 9.0, 2.0, 3.5, false);
        assert_eq!(yr2, 82.0);
        assert!(
            (2.0..=5.5).contains(&pr2),
            "expected vertical clamp into window (got {pr2})"
        );
        assert!(map.box_visibility(yr2, pr2, 2.0, 3.5) >= 0.92);
    }

    #[test]
    fn cabin_window_map_cubemap_faces_cylinder_raster_and_border_bounds() {
        // 1. `from_cubemap_masks`: Front (+Y), Left (-X), Right (+X) sign conventions.
        let mut front = vec![false; 8 * 8];
        let mut left = vec![false; 8 * 8];
        let mut right = vec![false; 8 * 8];
        // Front: top-right quadrant clear (yaw > 0, pitch > 0).
        for y in 0..4 {
            for x in 4..8 {
                front[y * 8 + x] = true;
            }
        }
        // Left: full face clear (yaw around -90 deg).
        left.fill(true);
        // Right: upper half clear (yaw around +90 deg, pitch > 0).
        for y in 0..4 {
            for x in 0..8 {
                right[y * 8 + x] = true;
            }
        }
        let cm_map = CabinWindowMap::from_cubemap_masks(&[
            (CubeMapFace::Front, 8, 8, &front),
            (CubeMapFace::Left, 8, 8, &left),
            (CubeMapFace::Right, 8, 8, &right),
        ])
        .expect("cubemap window map");
        assert!(cm_map.box_visibility(20.0, 15.0, 4.0, 4.0) > 0.95);
        assert!(cm_map.box_visibility(-20.0, 15.0, 4.0, 4.0) < 0.05);
        assert!(cm_map.box_visibility(-80.0, 0.0, 5.0, 5.0) > 0.95);
        assert!(cm_map.box_visibility(80.0, 15.0, 5.0, 5.0) > 0.95);
        assert!(cm_map.box_visibility(80.0, -15.0, 5.0, 5.0) < 0.05);

        // 2. Border clamping & non-finite guards: hanging past +120 deg must NOT inflate visibility.
        let border_vis = cm_map.box_visibility(122.0, 15.0, 4.0, 4.0);
        assert!(
            border_vis < 0.35,
            "off-grid mirror must count off-grid columns as opaque (got {border_vis})"
        );
        assert_eq!(cm_map.box_visibility(f32::NAN, 0.0, 2.0, 2.0), 0.0);
        assert_eq!(cm_map.box_visibility(0.0, f32::INFINITY, 2.0, 2.0), 0.0);
        assert_eq!(
            cm_map.fit_mirror_in_window(f32::NAN, 0.0, 2.0, 2.0, true).1,
            0.0
        );

        // 3. `rasterize_cylinder_triangle` + `clip_to_bounds`: opaque vs alpha-cutout triangles.
        let pt = |yaw_deg: f32, pitch_deg: f32| -> [f32; 3] {
            let y = yaw_deg.to_radians();
            let p = pitch_deg.to_radians();
            [p.cos() * y.sin(), p.cos() * y.cos(), p.sin()]
        };
        let mut cyl = CabinWindowMap::new_clear();
        // Opaque pillar covering yaw [60..70], pitch [-20..20].
        cyl.rasterize_cylinder_triangle(
            pt(60.0, -20.0),
            [0.0, 1.0],
            pt(70.0, -20.0),
            [1.0, 1.0],
            pt(70.0, 20.0),
            [1.0, 0.0],
            0,
            0,
            None,
        );
        cyl.rasterize_cylinder_triangle(
            pt(60.0, -20.0),
            [0.0, 1.0],
            pt(70.0, 20.0),
            [1.0, 0.0],
            pt(60.0, 20.0),
            [0.0, 0.0],
            0,
            0,
            None,
        );
        // Cutout window tile covering yaw [70..100], pitch [-20..20]: top half (v < 0.5) clear, bottom opaque.
        let mut cutout = vec![false; 4 * 4];
        for y in 0..2 {
            for x in 0..4 {
                cutout[y * 4 + x] = true;
            }
        }
        cyl.rasterize_cylinder_triangle(
            pt(70.0, -20.0),
            [0.0, 1.0],
            pt(100.0, -20.0),
            [1.0, 1.0],
            pt(100.0, 20.0),
            [1.0, 0.0],
            4,
            4,
            Some(&cutout),
        );
        cyl.rasterize_cylinder_triangle(
            pt(70.0, -20.0),
            [0.0, 1.0],
            pt(100.0, 20.0),
            [1.0, 0.0],
            pt(70.0, 20.0),
            [0.0, 0.0],
            4,
            4,
            Some(&cutout),
        );
        cyl.clip_to_bounds(60.0, 100.0, -20.0, 20.0);
        assert!(cyl.has_windows());
        assert!(cyl.box_visibility(65.0, 5.0, 2.0, 4.0) < 0.05);
        assert!(cyl.box_visibility(85.0, 10.0, 4.0, 4.0) > 0.95);
        assert!(cyl.box_visibility(85.0, -10.0, 4.0, 4.0) < 0.05);
        // Outside clipped bounds must be opaque.
        assert_eq!(cyl.box_visibility(110.0, 10.0, 2.0, 2.0), 0.0);
    }

    #[test]
    fn cabin_floor_skirt_mesh_and_offscreen_render_covers_lower_void() {
        let (verts, indices) = build_cabin_floor_skirt_mesh(1.75, -1.40);
        assert_eq!(verts.len(), CABIN_FLOOR_SKIRT_VERT_COUNT);
        assert_eq!(indices.len(), CABIN_FLOOR_SKIRT_INDEX_COUNT);
        assert!(indices.iter().all(|&i| (i as usize) < verts.len()));
        // Top ring tucks strictly behind the opaque bottom edge of the cylinder (`z_min + 0.025 * r`),
        // and the floor disk closes deep below `-60 deg`.
        let z_top = verts[0].pos[2];
        let z_bot = verts[CABIN_FLOOR_SKIRT_VERT_COUNT - 1].pos[2];
        assert!((z_top - (-1.40 + 0.025 * 1.75)).abs() < 1e-4);
        assert!((z_bot - (-1.40 - 1.40 * 1.75)).abs() < 1e-4);
        for v in &verts {
            let nlen = (v.normal[0].powi(2) + v.normal[1].powi(2) + v.normal[2].powi(2)).sqrt();
            assert!(
                (nlen - 1.0).abs() < 1e-4,
                "skirt normal must be unit length"
            );
            assert_eq!(v.color[3], 255, "skirt must be fully opaque");
        }

        // Real offscreen GPU render test: camera looking downward at -90 deg (below Storm's -38.66 deg
        // cylinder bottom) over a bright magenta clear must be fully covered by the dark floor skirt.
        let _gpu_guard = crate::LIB_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let (w, h) = (32u32, 32u32);
        let mut engine = match RenderEngine::new_offscreen(RenderConfig {
            width: w,
            height: h,
            msaa_samples: 1,
            ..RenderConfig::default()
        }) {
            Ok(e) => e,
            Err(_) => return,
        };
        let invalid = CabinFloorSkirtFrameState {
            view_matrix: StageState::identity_matrix(),
            proj_matrix: StageState::identity_matrix(),
            viewport: PixelViewport::full(w, h),
            logical_viewport: LogicalViewport::new(0.0, 0.0, w as f32, h as f32),
            cab_radius: 0.0,
            cyl_z_min: 0.0,
        };
        assert_eq!(render_cabin_floor_skirt(&mut engine, &invalid).unwrap(), 0);

        // Camera at origin looking straight down (-Z in cab-local Z-up coords):
        // world_to_view: x_v = x, y_v = y, z_v = -z (looking along -Z).
        let look_down_view: [f32; 16] = [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, -1.0, 0.0, //
            0.0, 0.0, 0.0, 1.0, //
        ];
        let proj: [f32; 16] = [
            1.0, 0.0, 0.0, 0.0, //
            0.0, 1.0, 0.0, 0.0, //
            0.0, 0.0, 1.01, 1.0, //
            0.0, 0.0, -0.05, 0.0, //
        ];
        engine.clear(ClearFlags::COLOR_AND_DEPTH, [1.0, 0.0, 1.0, 1.0], 1.0, None);
        engine.begin_forward_hemi_view(&ForwardHemiViewDesc {
            sky_ambient: [0.6, 0.6, 0.6, 1.0],
            ground_ambient: [0.3, 0.3, 0.3, 1.0],
            hemi_up: [0.0, 0.0, 1.0],
            directional_lights: &[],
            local_lights: &[],
        });
        let drawn = render_cabin_floor_skirt(
            &mut engine,
            &CabinFloorSkirtFrameState {
                view_matrix: look_down_view,
                proj_matrix: proj,
                viewport: PixelViewport::full(w, h),
                logical_viewport: LogicalViewport::new(0.0, 0.0, w as f32, h as f32),
                cab_radius: 1.75,
                cyl_z_min: -1.40,
            },
        )
        .expect("render cabin floor skirt");
        assert_eq!(drawn, 1);
        engine.end_forward_hemi_view();
        engine.resolve_hdr_to_ldr();
        engine.present().expect("present");
        let mut px = vec![0u8; (w * h * 4) as usize];
        engine
            .readback(
                ReadbackSource::Scene,
                None,
                &mut px,
                w,
                h,
                (w * 4) as usize,
                ReadbackFormat::Rgba8,
            )
            .expect("readback");
        let center_off = ((16 * w + 16) * 4) as usize;
        // Center pixel looking straight down must be dark charcoal floor, NOT bright magenta clear!
        assert!(
            px[center_off] < 60 && px[center_off + 2] < 60,
            "floor skirt failed to cover bottom void: got RGBA={:?}",
            &px[center_off..center_off + 4]
        );
    }
}
