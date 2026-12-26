//! Direct pure-Rust GPU upload helpers for `openkor-formats` (`.txr`/`.tga`, `.msk`,
//! `.plm`, `.fon`, `.sft`, `BACKFILES`) and deterministic `BTreeMap`-backed
//! [`SceneAssetBank`] with shared `COMMON.RES` palette inheritance.

use std::collections::{BTreeMap, BTreeSet};
use std::time::{Duration, Instant};

use openkor_formats::font::{FonFont, SftFont};
use openkor_formats::msk::{MskImage, parse_msk};
use openkor_formats::plm::Palette256;
use openkor_formats::png::{PngImage, decode_png_rgba8};
use openkor_formats::scene_res::{SceneResFile, parse_scene_res};
use openkor_formats::txr::{
    TxrImage, TxrPixelFormat, dilate_transparent_edges_rgba8, parse_txr, probe_txr_meta,
};
use openkor_scene::{
    ClusterId, MaterialCaps, NodeId, SceneGraph, SceneVertex3D, StaticMeshKey, TextureSlotMeta,
    collect_cluster_static_mesh_keys, compile_static_mesh_into,
};
use openkor_vfs::{Vfs, VfsError};

use crate::engine::RenderEngine;
use crate::semantic_material::{MaterialOverrides, SemanticMaterial, classify_retail_material};
use crate::shaders::VERTEX_3D_STRIDE;
use crate::types::{
    PBR_MAP_EMISSIVE, PBR_MAP_METALLIC, PBR_MAP_NORMAL, PBR_MAP_ROUGHNESS, PbrTextureMaps,
    RenderError, Rgba8MipLevel, StaticBufferId, TextureColorSpace, TextureId, Vertex3D,
};

/// Uploaded `.msk` sprite texture and native pixel dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MaskTexture {
    pub texture: TextureId,
    pub width: u32,
    pub height: u32,
}

/// Uploaded `BACKFILES` horizon backdrop texture and corner texel RGBs
/// (`BackdropBandColor::SampleTopLeft` / `SampleBottomLeft`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackdropTexture {
    pub texture: TextureId,
    pub width: u32,
    pub height: u32,
    pub top_left_rgb: [u8; 3],
    pub bottom_left_rgb: [u8; 3],
}

/// Uploads a decoded [`TxrImage`] into [`RenderEngine`] as linear `Rgba8Unorm` (used by 2D UI
/// packs and fonts), preserving exact `openkor-formats` pixel conversion, 2-pass cutout edge
/// dilation, `has_color_key` alpha-test metadata, and mipmap suppression on alpha/cutout textures.
pub fn upload_txr(
    engine: &mut RenderEngine,
    existing: TextureId,
    txr: &TxrImage,
    color_key_rgb565: Option<u16>,
    generate_mipmaps: bool,
) -> Result<TextureId, RenderError> {
    upload_txr_with_space(
        engine,
        existing,
        txr,
        color_key_rgb565,
        generate_mipmaps,
        TextureColorSpace::Linear,
    )
}

/// Uploads a decoded [`TxrImage`] into [`RenderEngine`] in the requested [`TextureColorSpace`]
/// (forcing `Linear` automatically for `TxrPixelFormat::V8U8` bump/data maps).
pub fn upload_txr_with_space(
    engine: &mut RenderEngine,
    existing: TextureId,
    txr: &TxrImage,
    color_key_rgb565: Option<u16>,
    generate_mipmaps: bool,
    color_space: TextureColorSpace,
) -> Result<TextureId, RenderError> {
    if txr.mips.is_empty() {
        return Err(RenderError::InvalidInput(
            "TxrImage contains zero mip levels".into(),
        ));
    }
    let effective_ckey = if txr.format.has_alpha_channel() || txr.format == TxrPixelFormat::V8U8 {
        None
    } else {
        color_key_rgb565
    };
    let effective_space = if txr.format == TxrPixelFormat::V8U8 {
        TextureColorSpace::Linear
    } else {
        color_space
    };
    let dilate = effective_ckey.is_some() || txr.format.has_alpha_channel();

    let mut decoded_levels: Vec<(u32, u32, Vec<u8>)> = Vec::with_capacity(txr.mips.len());
    for (level, mip) in txr.mips.iter().enumerate() {
        let rgba = txr
            .to_rgba8_mip(level, effective_ckey, dilate)
            .map_err(|e| RenderError::InvalidInput(format!("TxrImage decode failed: {e}")))?;
        decoded_levels.push((mip.width, mip.height, rgba));
    }

    let refs: Vec<Rgba8MipLevel<'_>> = decoded_levels
        .iter()
        .map(|(w, h, data)| Rgba8MipLevel {
            width: *w,
            height: *h,
            data: data.as_slice(),
        })
        .collect();

    let allow_auto_mips =
        generate_mipmaps && effective_ckey.is_none() && !txr.format.has_alpha_channel();
    engine.upload_rgba8_mips_with_space(
        existing,
        &refs,
        effective_ckey.is_some(),
        allow_auto_mips,
        effective_space,
    )
}

/// Uploads a decoded [`MskImage`] RLE sprite mask into [`RenderEngine`] as linear `Rgba8Unorm`
/// (for 2D UI sprites) with 2-pass opaque-RGB edge dilation and `has_color_key = true`.
pub fn upload_msk(
    engine: &mut RenderEngine,
    existing: TextureId,
    msk: &MskImage,
    palette: Option<&Palette256>,
    key_zero_rgb565: bool,
) -> Result<TextureId, RenderError> {
    upload_msk_with_space(
        engine,
        existing,
        msk,
        palette,
        key_zero_rgb565,
        TextureColorSpace::Linear,
    )
}

/// Uploads a decoded [`MskImage`] RLE sprite mask into [`RenderEngine`] in the requested
/// [`TextureColorSpace`] (`Srgb` for in-world `MASKFILES`, `Linear` for 2D UI packs).
pub fn upload_msk_with_space(
    engine: &mut RenderEngine,
    existing: TextureId,
    msk: &MskImage,
    palette: Option<&Palette256>,
    key_zero_rgb565: bool,
    color_space: TextureColorSpace,
) -> Result<TextureId, RenderError> {
    let mut rgba = msk
        .to_rgba8(palette, key_zero_rgb565)
        .map_err(|e| RenderError::InvalidInput(format!("MskImage decode failed: {e}")))?;
    dilate_transparent_edges_rgba8(&mut rgba, msk.width, msk.height);
    let level = Rgba8MipLevel {
        width: msk.width,
        height: msk.height,
        data: &rgba,
    };
    engine.upload_rgba8_mips_with_space(existing, &[level], true, false, color_space)
}

/// Uploads a decoded [`FonFont`] atlas (`16x16` cell sheet) into [`RenderEngine`].
///
/// 8-bit indexed front-end fonts (`MENU.FON`, `LARGE.FON`) render via 1-bit palette-colored masks
/// in retail , so non-zero indices are uploaded as pure white coverage (`[255,255,255,255]`)
/// and transparent background pixels carry `[255,255,255,0]` to prevent dark edge fringes when filtered.
/// 16-bit/truecolor fonts (`matrix*.fon`, `menublk.fon`, `icon.fon`) upload their native RGBA art verbatim.
pub fn upload_fon_atlas(
    engine: &mut RenderEngine,
    existing: TextureId,
    font: &FonFont,
    color_key_rgb565: Option<u16>,
) -> Result<TextureId, RenderError> {
    if font.atlas.format == TxrPixelFormat::Index8 {
        let Some(mip) = font.atlas.mips.first() else {
            return Err(RenderError::InvalidInput(
                "FonFont Index8 atlas contains zero mip levels".into(),
            ));
        };
        let expected = (mip.width as usize)
            .checked_mul(mip.height as usize)
            .ok_or_else(|| RenderError::InvalidInput("FonFont Index8 size overflow".into()))?;
        if mip.data.len() < expected {
            return Err(RenderError::InvalidInput(format!(
                "FonFont Index8 atlas truncated: {} < {expected}",
                mip.data.len()
            )));
        }
        let mut rgba = Vec::with_capacity(expected * 4);
        for &idx in &mip.data[..expected] {
            rgba.extend_from_slice(&[255, 255, 255, if idx != 0 { 255 } else { 0 }]);
        }
        let level = Rgba8MipLevel {
            width: mip.width,
            height: mip.height,
            data: &rgba,
        };
        return engine.upload_rgba8_mips(existing, &[level], true, false);
    }
    upload_txr(engine, existing, &font.atlas, color_key_rgb565, false)
}

/// Packs a decoded 1-bit [`SftFont`] into a `16`-column `RGBA8` glyph atlas (white RGB, `0/255` alpha)
/// and uploads it into [`RenderEngine`], returning `(TextureId, atlas_width, atlas_height)`.
pub fn upload_sft_atlas(
    engine: &mut RenderEngine,
    existing: TextureId,
    font: &SftFont,
) -> Result<(TextureId, u32, u32), RenderError> {
    let glyph_count = font.widths.len().max(1);
    let cell_w = u32::from(font.default_width).max(1);
    let cell_h = u32::from(font.height).max(1);
    let cols = 16u32;
    let rows = u32::try_from(glyph_count)
        .map_err(|_| RenderError::InvalidInput("SftFont glyph count overflow".into()))?
        .div_ceil(cols)
        .max(1);
    let atlas_w = cols
        .checked_mul(cell_w)
        .ok_or_else(|| RenderError::InvalidInput("SftFont atlas width overflow".into()))?;
    let atlas_h = rows
        .checked_mul(cell_h)
        .ok_or_else(|| RenderError::InvalidInput("SftFont atlas height overflow".into()))?;
    let max_dim = engine.adapter_info().max_texture_dimension_2d;
    if atlas_w > max_dim || atlas_h > max_dim {
        return Err(RenderError::InvalidInput(format!(
            "SftFont atlas {atlas_w}x{atlas_h} exceeds GPU limit {max_dim}"
        )));
    }
    let req_glyph_bytes = font
        .widths
        .len()
        .checked_mul(font.row_stride)
        .and_then(|v| v.checked_mul(usize::from(font.height)))
        .ok_or_else(|| RenderError::InvalidInput("SftFont glyph buffer size overflow".into()))?;
    if font.glyphs.len() < req_glyph_bytes {
        return Err(RenderError::InvalidInput(format!(
            "SftFont glyph buffer truncated: {} < {req_glyph_bytes}",
            font.glyphs.len()
        )));
    }
    let rgba_bytes = (atlas_w as usize)
        .checked_mul(atlas_h as usize)
        .and_then(|c| c.checked_mul(4))
        .ok_or_else(|| RenderError::InvalidInput("SftFont RGBA8 size overflow".into()))?;
    let mut rgba = vec![0u8; rgba_bytes];
    // Pre-fill transparent pixels with white RGB (`[255,255,255,0]`) so `sharp_2d` linear filtering
    // never blends bright glyph edges against dark `[0,0,0,0]` background texels.
    for px in rgba.as_chunks_mut::<4>().0 {
        px[0] = 255;
        px[1] = 255;
        px[2] = 255;
    }

    for idx in 0..font.widths.len() {
        let code = font.first_char.saturating_add(idx as u16);
        let gx = ((idx as u32) % cols) * cell_w;
        let gy = ((idx as u32) / cols) * cell_h;
        for y in 0..font.height {
            for x in 0..font.default_width {
                if font.glyph_bit(code, x, y) {
                    let px = (gx + u32::from(x)) as usize;
                    let py = (gy + u32::from(y)) as usize;
                    let off = (py * (atlas_w as usize) + px) * 4;
                    rgba[off..off + 4].copy_from_slice(&[255, 255, 255, 255]);
                }
            }
        }
    }

    let level = Rgba8MipLevel {
        width: atlas_w,
        height: atlas_h,
        data: &rgba,
    };
    let id = engine.upload_rgba8_mips(existing, &[level], true, false)?;
    Ok((id, atlas_w, atlas_h))
}

/// Alpha profile probed once from an alpha-channel texture's (`Argb4444` / `Argb8888`)
/// base mip at `.res` load time.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TextureAlphaKind {
    /// Every texel has high alpha (`>= 128/255`, i.e. `>= 8/15` for `Argb4444`): solid tinted facades (`mat_store_h2`) or opaque water.
    SolidHighAlpha,
    /// Binary/near-binary silhouette cutout (`alpha < 128/255` holes and `>= 85%` of non-zero texels
    /// at `alpha >= 224/255`, i.e. `>= 14/15` for `Argb4444`): `For22_01/02` forest walls, `fon*.txr` horizon cutouts, fences, wires.
    OpaqueCutout,
    /// Semi-transparent soft overlay, decal, shadow, glow, foam, or water (`mat_store_sh`,
    /// `bshadow`, `stos_lrepair`, `h_11`/`h_13`, `wf_hor`, `river*`, `glow*`, particles).
    SoftTranslucent,
}

struct ClusterResPack {
    res: SceneResFile,
    pack_bytes: Vec<u8>,
    base_dir: String,
    own_palette: Option<Palette256>,
    tex_meta: Vec<TextureSlotMeta>,
    tex_alpha_kind: Vec<TextureAlphaKind>,
    semantic_materials: Vec<SemanticMaterial>,
    mask_dims: Vec<Option<(i32, i32)>>,
    prewarm_keys: Vec<(usize, Option<u16>)>,
    prewarm_cursor: usize,
}

const STATIC_SLAB_MAX_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Clone, Copy)]
struct BakedStaticEntry {
    slab_idx: usize,
    first_index: u32,
    index_count: u32,
    baked_vertex_group: NodeId,
    baked_palette_decoupled_unlit: bool,
    baked_stage0_coord: Option<u8>,
    baked_stage1_coord: Option<u8>,
}

struct ClusterStaticSlab {
    buffers: Vec<StaticBufferId>,
    entries: BTreeMap<(NodeId, Option<u32>), BakedStaticEntry>,
}

/// Deterministic GPU asset bank managing per-cluster retail `.res` textures, masks,
/// backdrops, palettes (with shared `COMMON.RES` inheritance), `TextureSlotMeta`, and
/// per-cluster GPU-resident static `.b3d` geometry slabs.
pub struct SceneAssetBank {
    base_palette: Palette256,
    material_overrides: MaterialOverrides,
    clusters: BTreeMap<ClusterId, ClusterResPack>,
    textures: BTreeMap<(ClusterId, usize, Option<u16>), TextureId>,
    /// Deviation DEV-046: allows loose `{stem}.png` albedo overrides from `Vfs` (`false` in `Classic`).
    allow_loose_albedo: bool,
    /// Keys in `textures` currently populated from loose `{stem}.png` albedo overrides.
    loose_albedo_overrides: BTreeSet<(ClusterId, usize, Option<u16>)>,
    /// Keys in `textures` owned by dynamic runtime surfaces (`glass.txr`, `glass_env.txr`).
    dynamic_texture_keys: BTreeSet<(ClusterId, usize, Option<u16>)>,
    pbr_sidecars: BTreeMap<(ClusterId, usize), PbrTextureMaps>,
    pbr_sidecar_count: usize,
    /// Per-directory lowercased `.png` filename index populated once via `Vfs::list_dir`
    /// so missing sidecars never trigger repeated `HostFs` directory scans.
    pbr_dir_pngs: BTreeMap<String, BTreeSet<String>>,
    masks: BTreeMap<(ClusterId, usize), MaskTexture>,
    backdrops: BTreeMap<(ClusterId, usize), BackdropTexture>,
    static_slabs: BTreeMap<(ClusterId, bool), ClusterStaticSlab>,
    all_prewarmed: bool,
}

impl Default for SceneAssetBank {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneAssetBank {
    /// Creates an empty asset bank initialized with `Palette256::default_retail()`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            base_palette: Palette256::default_retail(),
            material_overrides: MaterialOverrides::new(),
            clusters: BTreeMap::new(),
            textures: BTreeMap::new(),
            allow_loose_albedo: true,
            loose_albedo_overrides: BTreeSet::new(),
            dynamic_texture_keys: BTreeSet::new(),
            pbr_sidecars: BTreeMap::new(),
            pbr_sidecar_count: 0,
            pbr_dir_pngs: BTreeMap::new(),
            masks: BTreeMap::new(),
            backdrops: BTreeMap::new(),
            static_slabs: BTreeMap::new(),
            all_prewarmed: true,
        }
    }

    /// Loads `materials.ini` overrides from `vfs` (`--mod-dir` aware) and reclassifies all
    /// currently registered cluster materials deterministically.
    pub fn load_material_overrides_from_vfs(&mut self, vfs: &dyn Vfs, path: &str) {
        let overrides = MaterialOverrides::load_from_vfs(vfs, path);
        self.set_material_overrides(overrides);
    }

    /// Returns whether loose `{stem}.png` albedo overrides from `Vfs` are currently enabled.
    #[inline]
    #[must_use]
    pub const fn allow_loose_albedo(&self) -> bool {
        self.allow_loose_albedo
    }

    /// Returns the number of cached cluster texture slots currently backed by loose `.png` albedos.
    #[inline]
    #[must_use]
    pub fn loose_albedo_override_count(&self) -> usize {
        self.loose_albedo_overrides.len()
    }

    /// Toggles loose `{stem}.png` albedo overrides (Deviation DEV-046: disabled in `Classic`,
    /// enabled in modern presets).
    ///
    /// Early-returns on no-op transitions so per-frame syncing never churns GPU caches. On
    /// `Classic -> Modern`, evicts any previously cached retail texture whose stem now resolves
    /// to a loose `.png` in `vfs`; on `Modern -> Classic`, evicts all overridden slots cleanly.
    pub fn set_allow_loose_albedo(
        &mut self,
        engine: &mut RenderEngine,
        allow: bool,
        vfs: Option<&dyn Vfs>,
    ) {
        if self.allow_loose_albedo == allow {
            return;
        }
        self.allow_loose_albedo = allow;
        if !allow {
            let _ = self.clear_pbr_sidecars(engine);
        }
        self.evict_loose_albedo_textures(engine, vfs);
    }

    fn clear_pbr_sidecars(&mut self, engine: &mut RenderEngine) -> usize {
        let sidecars = std::mem::take(&mut self.pbr_sidecars);
        let mut evicted_sets = 0usize;
        for (_, maps) in sidecars {
            if !maps.is_empty() {
                evicted_sets += 1;
            }
            if maps.normal.is_valid() {
                engine.destroy_texture(maps.normal);
            }
            if maps.roughness_metallic.is_valid() {
                engine.destroy_texture(maps.roughness_metallic);
            }
            if maps.emissive.is_valid() {
                engine.destroy_texture(maps.emissive);
            }
        }
        self.pbr_sidecar_count = 0;
        self.pbr_dir_pngs.clear();
        evicted_sets
    }

    fn evict_loose_albedo_textures(
        &mut self,
        engine: &mut RenderEngine,
        vfs: Option<&dyn Vfs>,
    ) -> usize {
        let mut evicted = 0usize;
        let mut touched_clusters: BTreeSet<ClusterId> = BTreeSet::new();

        // 1. Always evict currently overridden loose-albedo GPU textures.
        let prev_overrides = std::mem::take(&mut self.loose_albedo_overrides);
        for key in prev_overrides {
            if let Some(id) = self.textures.remove(&key) {
                engine.destroy_texture(id);
                evicted += 1;
                touched_clusters.insert(key.0);
            }
        }

        // 2. When loose albedos are active and VFS is available, also evict any cached retail
        //    texture slot whose stem now resolves to a loose `.png` (covering `Classic -> Modern`
        //    and newly-added mod PNGs on hot reload) while preserving dynamic `glass*.txr` and
        //    linear `bumpcoord` (`V8U8`) slots.
        if self.allow_loose_albedo
            && let Some(fs) = vfs
        {
            self.pbr_dir_pngs.clear();
            type TexSlotKey = (ClusterId, usize, Option<u16>);
            let candidates: Vec<(TexSlotKey, String, String)> = self
                .textures
                .keys()
                .copied()
                .filter(|k| !self.dynamic_texture_keys.contains(k))
                .filter_map(|key| {
                    let pack = self.clusters.get(&key.0)?;
                    let entry = pack.res.texture_files.get(key.1)?;
                    if entry.bumpcoord || is_dynamic_windscreen_texture(&entry.name) {
                        return None;
                    }
                    let stem = sidecar_texture_stem(&entry.name);
                    if stem.is_empty() {
                        return None;
                    }
                    Some((key, pack.base_dir.clone(), stem))
                })
                .collect();
            for (key, base_dir, stem) in candidates {
                if self.has_loose_albedo_png(fs, &base_dir, &stem)
                    && let Some(id) = self.textures.remove(&key)
                {
                    engine.destroy_texture(id);
                    evicted += 1;
                    touched_clusters.insert(key.0);
                }
            }
        }

        if !touched_clusters.is_empty() {
            for cid in touched_clusters {
                if let Some(pack) = self.clusters.get_mut(&cid) {
                    pack.prewarm_cursor = 0;
                }
            }
            self.all_prewarmed = false;
        }
        evicted
    }

    /// Hot-reloads `materials.ini` across all `vfs` layers, reclassifies mounted clusters,
    /// destroys uploaded PBR sidecar and loose-albedo GPU textures, and clears directory caches so
    /// edited `{stem}.png` albedos and `*_normal`/`*_roughness`/`*_metallic`/`*_emissive.png` maps
    /// reload on the next frame (Deviations DEV-045, DEV-046).
    /// Returns `(override_rule_count, evicted_pbr_sets)`.
    pub fn reload_materials_and_pbr(
        &mut self,
        engine: &mut RenderEngine,
        vfs: &dyn Vfs,
        path: &str,
    ) -> (usize, usize) {
        let overrides = MaterialOverrides::load_from_vfs(vfs, path);
        let rule_count = overrides.len();
        self.set_material_overrides(overrides);
        let evicted_sets = self.clear_pbr_sidecars(engine);
        let _ = self.evict_loose_albedo_textures(engine, Some(vfs));
        (rule_count, evicted_sets)
    }

    /// Replaces the active `materials.ini` override table and reclassifies registered clusters.
    pub fn set_material_overrides(&mut self, overrides: MaterialOverrides) {
        self.material_overrides = overrides;
        for pack in self.clusters.values_mut() {
            pack.semantic_materials =
                classify_pack_materials(&pack.res, &pack.tex_alpha_kind, &self.material_overrides);
        }
    }

    /// Returns the active [`MaterialOverrides`] table.
    #[inline]
    #[must_use]
    pub fn material_overrides(&self) -> &MaterialOverrides {
        &self.material_overrides
    }

    /// Returns the shared base palette (populated from `COMMON.RES` when registered).
    #[inline]
    #[must_use]
    pub const fn base_palette(&self) -> Palette256 {
        self.base_palette
    }

    /// Replaces the shared base palette inherited by clusters with `PALETTEFILES 0`.
    #[inline]
    pub fn set_base_palette(&mut self, palette: Palette256) {
        self.base_palette = palette;
    }

    /// Updates a single entry (e.g. index `8` sky/fog color) on the shared base palette
    /// and all registered cluster-owned palettes so weather lighting stays synchronized.
    #[must_use]
    pub fn shared_palette_entry(&self, index: u8) -> [u8; 3] {
        self.base_palette.rgb[index as usize]
    }

    pub fn set_shared_palette_entry(&mut self, index: u8, rgb: [u8; 3]) {
        self.base_palette.rgb[index as usize] = rgb;
        for pack in self.clusters.values_mut() {
            if let Some(pal) = pack.own_palette.as_mut() {
                pal.rgb[index as usize] = rgb;
            }
        }
    }

    /// Returns the effective palette for `cluster` (its own `PALETTEFILES[0]` if present,
    /// otherwise the shared `COMMON.RES` base palette).
    #[must_use]
    pub fn palette_for_cluster(&self, cluster: ClusterId) -> Palette256 {
        self.clusters
            .get(&cluster)
            .and_then(|p| p.own_palette)
            .unwrap_or(self.base_palette)
    }

    /// Registers a cluster `.res` pack directly from `Vfs` (binary or text mode).
    pub fn register_cluster_from_vfs(
        &mut self,
        cluster: ClusterId,
        vfs: &dyn Vfs,
        res_path: &str,
        is_base_cluster: bool,
    ) -> Result<(), RenderError> {
        let bytes = vfs
            .read(res_path)
            .map_err(|e| RenderError::ResourceUnavailable(format!("read {res_path}: {e}")))?;
        let res = parse_scene_res(&bytes)
            .map_err(|e| RenderError::InvalidInput(format!("parse {res_path}: {e}")))?;
        let base_dir = parent_dir(res_path);
        self.register_cluster_res(cluster, res, bytes, base_dir, Some(vfs), is_base_cluster);
        Ok(())
    }

    /// Registers an already-parsed [`SceneResFile`] and its raw byte buffer for `cluster`.
    ///
    /// Computes per-slot [`TextureSlotMeta`] (scanning `MATERIALS` for `notile` `0x200`
    /// `force_clamp` and probing `.txr` headers for `format` / `mip_count`) without
    /// eagerly uploading GPU textures until requested.
    pub fn register_cluster_res(
        &mut self,
        cluster: ClusterId,
        res: SceneResFile,
        pack_bytes: Vec<u8>,
        base_dir: impl Into<String>,
        vfs: Option<&dyn Vfs>,
        is_base_cluster: bool,
    ) {
        let base_dir = base_dir.into();
        let mut own_palette = None;
        if !res.palette_files.is_empty() {
            if let Ok(Some(plm)) = res.decode_palette_payload(&pack_bytes, 0) {
                own_palette = Some(plm.palette);
            } else if let Some(fs) = vfs {
                let p = join_asset_path(&base_dir, &res.palette_files[0].name);
                if let Ok(bytes) = fs.read(&p)
                    && let Ok(plm) = openkor_formats::plm::parse_plm(&bytes)
                {
                    own_palette = Some(plm.palette);
                }
            }
        }
        if let Some(pal) = own_palette
            && is_base_cluster
        {
            self.base_palette = pal;
        }

        // Retail `framework.cpp:7380-7381`: `force_clamp` comes from `MaterialSpec` `notile` (`0x200`).
        let tex_count = res.texture_files.len();
        let mut clamp_flags = vec![false; tex_count];
        for m in &res.materials {
            if (m.spec.flags & 0x200) != 0
                && m.spec.tex_idx >= 0
                && (m.spec.tex_idx as usize) < tex_count
            {
                clamp_flags[m.spec.tex_idx as usize] = true;
            }
        }

        let mut tex_meta = Vec::with_capacity(tex_count);
        let mut tex_alpha_kind = Vec::with_capacity(tex_count);
        for (i, entry) in res.texture_files.iter().enumerate() {
            let mut meta = TextureSlotMeta {
                force_clamp: clamp_flags[i],
                ..TextureSlotMeta::default()
            };
            let mut alpha_kind = TextureAlphaKind::SoftTranslucent;
            if let Some(ref range) = entry.payload
                && let Some(slice) = pack_bytes.get(range.clone())
                && let Ok((fmt, mips)) = probe_txr_meta(slice, entry.bumpcoord)
            {
                meta.format = fmt;
                meta.mip_count = mips;
                if fmt.has_alpha_channel() {
                    alpha_kind = probe_texture_alpha_kind(slice, fmt);
                }
            } else if entry.bumpcoord {
                meta.format = TxrPixelFormat::V8U8;
            } else if entry.payload.is_none()
                && let Some(fs) = vfs
            {
                let p = join_asset_path(&base_dir, &entry.name);
                if let Ok(bytes) = fs.read(&p)
                    && let Ok((fmt, mips)) = probe_txr_meta(&bytes, entry.bumpcoord)
                {
                    meta.format = fmt;
                    meta.mip_count = mips;
                    if fmt.has_alpha_channel() {
                        alpha_kind = probe_texture_alpha_kind(&bytes, fmt);
                    }
                }
            }
            tex_meta.push(meta);
            tex_alpha_kind.push(alpha_kind);
        }

        let mut mask_dims = Vec::with_capacity(res.mask_files.len());
        for entry in &res.mask_files {
            let dims = if let Some(ref range) = entry.payload {
                pack_bytes.get(range.clone()).and_then(probe_msk_dims)
            } else if let Some(fs) = vfs {
                let p = join_asset_path(&base_dir, &entry.name);
                fs.read(&p).ok().as_deref().and_then(probe_msk_dims)
            } else {
                None
            };
            mask_dims.push(dims);
        }

        let semantic_materials =
            classify_pack_materials(&res, &tex_alpha_kind, &self.material_overrides);

        let effective_pal = own_palette.unwrap_or(self.base_palette);
        let mut prewarm_set: BTreeSet<(usize, Option<u16>)> = BTreeSet::new();
        for m in &res.materials {
            if (m.spec.flags & 1) != 0 && m.spec.tex_idx >= 0 {
                let tidx = m.spec.tex_idx as usize;
                if tidx < tex_count {
                    let ckey = ((m.spec.flags & 2) != 0)
                        .then(|| effective_pal.rgb565_at((m.spec.color & 255) as u8));
                    prewarm_set.insert((tidx, ckey));
                }
            }
        }
        let prewarm_keys: Vec<(usize, Option<u16>)> = prewarm_set.into_iter().collect();

        let has_prewarm_work = !prewarm_keys.is_empty();
        self.clusters.insert(
            cluster,
            ClusterResPack {
                res,
                pack_bytes,
                base_dir,
                own_palette,
                tex_meta,
                tex_alpha_kind,
                semantic_materials,
                mask_dims,
                prewarm_keys,
                prewarm_cursor: 0,
            },
        );
        if has_prewarm_work {
            self.all_prewarmed = false;
        }
    }

    /// Returns the resolved [`SemanticMaterial`] for `(cluster, mat_idx)`.
    #[must_use]
    pub fn semantic_material(&self, cluster: ClusterId, mat_idx: usize) -> SemanticMaterial {
        self.clusters
            .get(&cluster)
            .and_then(|p| p.semantic_materials.get(mat_idx).copied())
            .unwrap_or_default()
    }

    /// Resolves a [`SemanticMaterial`] by material name within `cluster` (falling back to
    /// classifying `name` against active `materials.ini` overrides when absent from `.res`).
    #[must_use]
    pub fn semantic_material_by_name(&self, cluster: ClusterId, name: &str) -> SemanticMaterial {
        if let Some(pack) = self.clusters.get(&cluster)
            && let Some(idx) = pack
                .res
                .materials
                .iter()
                .position(|m| m.name.eq_ignore_ascii_case(name))
            && let Some(&sem) = pack.semantic_materials.get(idx)
        {
            return sem;
        }
        classify_retail_material(
            name,
            None,
            &openkor_formats::scene_res::MaterialSpec::default(),
            None,
            &self.material_overrides,
        )
    }

    /// Returns [`TextureSlotMeta`] for `(cluster, tex_idx)` (`compile_scene_draws` callback).
    #[must_use]
    pub fn tex_meta(&self, cluster: ClusterId, tex_idx: usize) -> TextureSlotMeta {
        self.clusters
            .get(&cluster)
            .and_then(|p| p.tex_meta.get(tex_idx).copied())
            .unwrap_or_default()
    }

    /// Returns the probed [`TextureAlphaKind`] for `TEXTUREFILES[tex_idx]`
    /// (non-alpha and unregistered slots default to `SoftTranslucent`).
    #[must_use]
    pub(crate) fn tex_alpha_kind(&self, cluster: ClusterId, tex_idx: usize) -> TextureAlphaKind {
        self.clusters
            .get(&cluster)
            .and_then(|p| p.tex_alpha_kind.get(tex_idx).copied())
            .unwrap_or(TextureAlphaKind::SoftTranslucent)
    }

    /// Returns cached `.msk` dimensions `(width, height)` for `compile_scene_draws` (`bitmap_dims`).
    #[must_use]
    pub fn mask_dims(&self, cluster: ClusterId, mask_idx: usize) -> Option<(i32, i32)> {
        self.clusters
            .get(&cluster)
            .and_then(|p| p.mask_dims.get(mask_idx).copied().flatten())
    }

    /// Decodes a compact `(width, height, transparent_mask)` (`true` = `alpha < 128`) for a
    /// resolved cluster [`openkor_formats::scene_res::MaterialSpec`] (checking loose `{stem}.png`
    /// overrides when `allow_loose_albedo` is enabled, otherwise `TEXTUREFILES[spec.tex_idx]`
    /// with the material's `color_key`). Returns `None` for fully opaque materials without
    /// color-key or alpha channels so callers skip work.
    #[must_use]
    pub fn decode_material_cutout_mask(
        &self,
        cluster: ClusterId,
        spec: &openkor_formats::scene_res::MaterialSpec,
        vfs: Option<&dyn Vfs>,
    ) -> Option<(u32, u32, Vec<bool>)> {
        let pack = self.clusters.get(&cluster)?;
        if (spec.flags & 1) == 0 || spec.tex_idx < 0 {
            return None;
        }
        let tex_idx = spec.tex_idx as usize;
        let entry = pack.res.texture_files.get(tex_idx)?;
        if entry.bumpcoord || is_dynamic_windscreen_texture(&entry.name) {
            return None;
        }
        if self.allow_loose_albedo
            && let Some(fs) = vfs
        {
            let stem = sidecar_texture_stem(&entry.name);
            if !stem.is_empty() {
                for path in Self::loose_png_candidates(&pack.base_dir, format!("{stem}.png"))
                    .into_iter()
                    .flatten()
                {
                    if let Ok(bytes) = fs.read(&path)
                        && let Ok(img) = decode_png_rgba8(&bytes)
                    {
                        let has_transparent =
                            img.rgba.as_chunks::<4>().0.iter().any(|px| px[3] < 128);
                        return has_transparent.then(|| {
                            let mask: Vec<bool> = img
                                .rgba
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|px| px[3] < 128)
                                .collect();
                            (img.width, img.height, mask)
                        });
                    }
                }
            }
        }
        let ckey = ((spec.flags & 2) != 0).then(|| {
            self.palette_for_cluster(cluster)
                .rgb565_at((spec.color & 255) as u8)
        });
        let txr = match pack.res.decode_texture_payload(&pack.pack_bytes, tex_idx) {
            Ok(Some(img)) => img,
            Ok(None) => {
                let fs = vfs?;
                let path = join_asset_path(&pack.base_dir, &entry.name);
                let bytes = fs.read(&path).ok()?;
                parse_txr(&bytes, entry.bumpcoord).ok()?
            }
            Err(_) => return None,
        };
        if ckey.is_none() && !txr.format.has_alpha_channel() {
            return None;
        }
        let effective_ckey = if txr.format.has_alpha_channel() {
            None
        } else {
            ckey
        };
        let mip0 = txr.mips.first()?;
        let rgba = txr.to_rgba8_mip(0, effective_ckey, false).ok()?;
        let (w, h) = (mip0.width, mip0.height);
        let has_transparent = rgba.as_chunks::<4>().0.iter().any(|px| px[3] < 128);
        has_transparent.then(|| {
            let mask: Vec<bool> = rgba
                .as_chunks::<4>()
                .0
                .iter()
                .map(|px| px[3] < 128)
                .collect();
            (w, h, mask)
        })
    }

    /// Lazily decodes and uploads `TEXTUREFILES[tex_idx]` for `(cluster, tex_idx, color_key)`.
    pub fn get_or_upload_texture(
        &mut self,
        engine: &mut RenderEngine,
        cluster: ClusterId,
        tex_idx: usize,
        color_key: Option<u16>,
        vfs: Option<&dyn Vfs>,
    ) -> Result<TextureId, RenderError> {
        let key = (cluster, tex_idx, color_key);
        if let Some(&id) = self.textures.get(&key) {
            return Ok(id);
        }
        // Deviation DEV-046: check optional loose `{stem}.png` albedo override in `Vfs` before
        // decoding embedded retail `.txr`/`.res` bytes (bypassed in `Classic`, skipping linear
        // `V8U8` bumpcoord maps and dynamic runtime windscreen surfaces).
        if self.allow_loose_albedo
            && let Some(fs) = vfs
            && !self.dynamic_texture_keys.contains(&key)
        {
            let probe = self.clusters.get(&cluster).and_then(|pack| {
                let entry = pack.res.texture_files.get(tex_idx)?;
                if entry.bumpcoord || is_dynamic_windscreen_texture(&entry.name) {
                    return None;
                }
                let stem = sidecar_texture_stem(&entry.name);
                (!stem.is_empty()).then(|| (pack.base_dir.clone(), stem))
            });
            if let Some((base_dir, stem)) = probe
                && let Some(mut img) = self.load_loose_albedo_png(fs, &base_dir, &stem)
            {
                let has_alpha = img.rgba.as_chunks::<4>().0.iter().any(|px| px[3] < 255);
                if has_alpha {
                    dilate_transparent_edges_rgba8(&mut img.rgba, img.width, img.height);
                }
                let has_color_key = color_key.is_some();
                let gen_mips = !has_color_key && !has_alpha;
                let id = engine.upload_rgba8_mips_with_space(
                    TextureId::INVALID,
                    &[Rgba8MipLevel {
                        width: img.width,
                        height: img.height,
                        data: &img.rgba,
                    }],
                    has_color_key,
                    gen_mips,
                    TextureColorSpace::Srgb,
                )?;
                self.textures.insert(key, id);
                self.loose_albedo_overrides.insert(key);
                return Ok(id);
            }
        }
        let pack = self.clusters.get(&cluster).ok_or_else(|| {
            RenderError::ResourceUnavailable(format!("cluster {cluster:?} not registered"))
        })?;
        let txr = match pack.res.decode_texture_payload(&pack.pack_bytes, tex_idx) {
            Ok(Some(img)) => img,
            Ok(None) => {
                let entry = pack.res.texture_files.get(tex_idx).ok_or_else(|| {
                    RenderError::ResourceUnavailable(format!(
                        "texture slot {tex_idx} out of range for {cluster:?}"
                    ))
                })?;
                let fs = vfs.ok_or_else(|| {
                    RenderError::ResourceUnavailable(format!(
                        "external texture {} requires Vfs",
                        entry.name
                    ))
                })?;
                let path = join_asset_path(&pack.base_dir, &entry.name);
                let bytes = fs
                    .read(&path)
                    .map_err(|e| RenderError::ResourceUnavailable(format!("read {path}: {e}")))?;
                parse_txr(&bytes, entry.bumpcoord)
                    .map_err(|e| RenderError::InvalidInput(format!("parse {path}: {e}")))?
            }
            Err(e) => {
                return Err(RenderError::InvalidInput(format!(
                    "decode texture slot {tex_idx}: {e}"
                )));
            }
        };
        let id = upload_txr_with_space(
            engine,
            TextureId::INVALID,
            &txr,
            color_key,
            true,
            TextureColorSpace::Srgb,
        )?;
        self.textures.insert(key, id);
        Ok(id)
    }

    /// Returns `true` if at least one active cluster texture slot has discovered or overridden
    /// mod sidecar PBR maps (`*_normal.png`, `*_roughness.png`, `*_metallic.png`, `*_emissive.png`).
    #[inline]
    #[must_use]
    pub const fn has_pbr_sidecars(&self) -> bool {
        self.pbr_sidecar_count > 0
    }

    /// Lazily discovers, decodes, packs, and uploads optional mod sidecar PBR PNG maps
    /// (`*_normal.png`, `*_roughness.png`, `*_metallic.png`, `*_emissive.png`) for
    /// `(cluster, tex_idx)` via `Vfs` (Deviation DEV-042).
    ///
    /// Negative-caches absent sidecars strictly when `vfs.is_some()` and `cluster` is registered so
    /// repeated draws never re-probe `Vfs` while `vfs = None` lookups never poison discovery.
    pub fn get_or_upload_pbr_sidecars(
        &mut self,
        engine: &mut RenderEngine,
        cluster: ClusterId,
        tex_idx: usize,
        vfs: Option<&dyn Vfs>,
    ) -> PbrTextureMaps {
        let key = (cluster, tex_idx);
        if let Some(&cached) = self.pbr_sidecars.get(&key) {
            return cached;
        }
        let Some(fs) = vfs else {
            return PbrTextureMaps::default();
        };
        let Some((base_dir, entry_name)) = self.clusters.get(&cluster).and_then(|pack| {
            pack.res
                .texture_files
                .get(tex_idx)
                .map(|entry| (pack.base_dir.clone(), entry.name.clone()))
        }) else {
            return PbrTextureMaps::default();
        };

        let stem = sidecar_texture_stem(&entry_name);
        if stem.is_empty() {
            self.pbr_sidecars.insert(key, PbrTextureMaps::default());
            return PbrTextureMaps::default();
        }

        let normal_img = self.load_sidecar_png(fs, &base_dir, &stem, "_normal");
        let rough_img = self.load_sidecar_png(fs, &base_dir, &stem, "_roughness");
        let metal_img = self.load_sidecar_png(fs, &base_dir, &stem, "_metallic");
        let emissive_img = self.load_sidecar_png(fs, &base_dir, &stem, "_emissive");

        let mut maps = PbrTextureMaps::default();
        let max_dim = engine.adapter_info().max_texture_dimension_2d;

        if let Some(img) = normal_img {
            match engine.upload_rgba8_mips_with_space(
                TextureId::INVALID,
                &[Rgba8MipLevel {
                    width: img.width,
                    height: img.height,
                    data: &img.rgba,
                }],
                false,
                true,
                TextureColorSpace::Linear,
            ) {
                Ok(id) => {
                    maps.normal = id;
                    maps.mask |= PBR_MAP_NORMAL;
                }
                Err(err) => {
                    log::warn!("openkor-render: failed uploading '{stem}_normal.png': {err}");
                }
            }
        }

        if rough_img.is_some() || metal_img.is_some() {
            let (rm_w, rm_h, rm_rgba) =
                pack_roughness_metallic(rough_img.as_ref(), metal_img.as_ref(), max_dim);
            match engine.upload_rgba8_mips_with_space(
                TextureId::INVALID,
                &[Rgba8MipLevel {
                    width: rm_w,
                    height: rm_h,
                    data: &rm_rgba,
                }],
                false,
                true,
                TextureColorSpace::Linear,
            ) {
                Ok(id) => {
                    maps.roughness_metallic = id;
                    if rough_img.is_some() {
                        maps.mask |= PBR_MAP_ROUGHNESS;
                    }
                    if metal_img.is_some() {
                        maps.mask |= PBR_MAP_METALLIC;
                    }
                }
                Err(err) => {
                    log::warn!(
                        "openkor-render: failed uploading packed roughness/metallic for '{stem}': {err}"
                    );
                }
            }
        }

        if let Some(img) = emissive_img {
            match engine.upload_rgba8_mips_with_space(
                TextureId::INVALID,
                &[Rgba8MipLevel {
                    width: img.width,
                    height: img.height,
                    data: &img.rgba,
                }],
                false,
                true,
                TextureColorSpace::Srgb,
            ) {
                Ok(id) => {
                    maps.emissive = id;
                    maps.mask |= PBR_MAP_EMISSIVE;
                }
                Err(err) => {
                    log::warn!("openkor-render: failed uploading '{stem}_emissive.png': {err}");
                }
            }
        }

        if !maps.is_empty() {
            self.pbr_sidecar_count += 1;
        }
        self.pbr_sidecars.insert(key, maps);
        maps
    }

    fn dir_has_png(&mut self, vfs: &dyn Vfs, path: &str) -> bool {
        let (dir_raw, file_raw) = match path.rfind('/') {
            Some(idx) => (&path[..idx], &path[idx + 1..]),
            None => ("", path),
        };
        let dir_key = dir_raw.to_ascii_lowercase();
        let file_key = file_raw.to_ascii_lowercase();
        let entries = self.pbr_dir_pngs.entry(dir_key).or_insert_with(|| {
            let mut pngs = BTreeSet::new();
            let list_path = if dir_raw.is_empty() { "." } else { dir_raw };
            if let Ok(list) = vfs.list_dir(list_path) {
                for e in list {
                    if !e.is_dir {
                        let lower = e.name.to_ascii_lowercase();
                        if lower.ends_with(".png") {
                            pngs.insert(lower);
                        }
                    }
                }
            }
            pngs
        });
        entries.contains(&file_key)
    }

    fn loose_png_candidates(base_dir: &str, rel: String) -> [Option<String>; 2] {
        if !base_dir.is_empty() {
            [Some(join_asset_path(base_dir, &rel)), Some(rel)]
        } else {
            [Some(rel), None]
        }
    }

    fn has_loose_albedo_png(&mut self, vfs: &dyn Vfs, base_dir: &str, stem: &str) -> bool {
        Self::loose_png_candidates(base_dir, format!("{stem}.png"))
            .into_iter()
            .flatten()
            .any(|path| self.dir_has_png(vfs, &path))
    }

    fn load_loose_albedo_png(
        &mut self,
        vfs: &dyn Vfs,
        base_dir: &str,
        stem: &str,
    ) -> Option<PngImage> {
        for path in Self::loose_png_candidates(base_dir, format!("{stem}.png"))
            .into_iter()
            .flatten()
        {
            if !self.dir_has_png(vfs, &path) {
                continue;
            }
            match vfs.read(&path) {
                Ok(bytes) => match decode_png_rgba8(&bytes) {
                    Ok(img) => return Some(img),
                    Err(err) => {
                        log::warn!(
                            "openkor-render: ignoring corrupt loose albedo PNG '{path}': {err}"
                        );
                        return None;
                    }
                },
                Err(VfsError::NotFound(_)) => continue,
                Err(err) => {
                    log::warn!(
                        "openkor-render: skipping unreadable loose albedo PNG '{path}': {err}"
                    );
                    return None;
                }
            }
        }
        None
    }

    fn load_sidecar_png(
        &mut self,
        vfs: &dyn Vfs,
        base_dir: &str,
        stem: &str,
        suffix: &str,
    ) -> Option<PngImage> {
        for path in Self::loose_png_candidates(base_dir, format!("{stem}{suffix}.png"))
            .into_iter()
            .flatten()
        {
            if !self.dir_has_png(vfs, &path) {
                continue;
            }
            match vfs.read(&path) {
                Ok(bytes) => match decode_png_rgba8(&bytes) {
                    Ok(img) => return Some(img),
                    Err(err) => {
                        log::warn!(
                            "openkor-render: ignoring corrupt sidecar PBR PNG '{path}': {err}"
                        );
                        return None;
                    }
                },
                Err(VfsError::NotFound(_)) => continue,
                Err(err) => {
                    log::warn!(
                        "openkor-render: skipping unreadable sidecar PBR PNG '{path}': {err}"
                    );
                    return None;
                }
            }
        }
        None
    }

    /// Incrementally decodes and uploads uncached textures across mounted clusters within a strict
    /// per-frame count and time budget so room transitions and weather/time switches avoid texture
    /// upload hitches.
    pub fn prewarm_textures_budgeted(
        &mut self,
        engine: &mut RenderEngine,
        vfs: Option<&dyn Vfs>,
        max_textures: usize,
        max_budget: Duration,
    ) -> usize {
        if max_textures == 0 || self.all_prewarmed {
            return 0;
        }
        if self
            .clusters
            .values()
            .all(|p| p.prewarm_cursor >= p.prewarm_keys.len())
        {
            self.all_prewarmed = true;
            return 0;
        }
        let start = Instant::now();
        let mut uploaded = 0usize;
        let cluster_ids: Vec<ClusterId> = self.clusters.keys().copied().collect();
        'outer: for cid in cluster_ids {
            loop {
                let next_item = {
                    let Some(pack) = self.clusters.get_mut(&cid) else {
                        break;
                    };
                    let mut chosen = None;
                    while pack.prewarm_cursor < pack.prewarm_keys.len() {
                        let (tex_idx, ckey) = pack.prewarm_keys[pack.prewarm_cursor];
                        pack.prewarm_cursor += 1;
                        if !self.textures.contains_key(&(cid, tex_idx, ckey)) {
                            chosen = Some((tex_idx, ckey));
                            break;
                        }
                    }
                    chosen
                };
                let Some((tex_idx, ckey)) = next_item else {
                    break;
                };
                if self
                    .get_or_upload_texture(engine, cid, tex_idx, ckey, vfs)
                    .is_ok()
                {
                    uploaded += 1;
                }
                if uploaded >= max_textures || start.elapsed() >= max_budget {
                    break 'outer;
                }
            }
        }
        if self
            .clusters
            .values()
            .all(|p| p.prewarm_cursor >= p.prewarm_keys.len())
        {
            self.all_prewarmed = true;
        }
        uploaded
    }

    /// Lazily decodes and uploads `MASKFILES[mask_idx]` using the cluster/shared palette.
    pub fn get_or_upload_mask(
        &mut self,
        engine: &mut RenderEngine,
        cluster: ClusterId,
        mask_idx: usize,
        vfs: Option<&dyn Vfs>,
    ) -> Result<MaskTexture, RenderError> {
        let key = (cluster, mask_idx);
        if let Some(&entry) = self.masks.get(&key) {
            return Ok(entry);
        }
        let pal = self.palette_for_cluster(cluster);
        let pack = self.clusters.get(&cluster).ok_or_else(|| {
            RenderError::ResourceUnavailable(format!("cluster {cluster:?} not registered"))
        })?;
        let msk = match pack.res.decode_mask_payload(&pack.pack_bytes, mask_idx) {
            Ok(Some(img)) => img,
            Ok(None) => {
                let entry = pack.res.mask_files.get(mask_idx).ok_or_else(|| {
                    RenderError::ResourceUnavailable(format!(
                        "mask slot {mask_idx} out of range for {cluster:?}"
                    ))
                })?;
                let fs = vfs.ok_or_else(|| {
                    RenderError::ResourceUnavailable(format!(
                        "external mask {} requires Vfs",
                        entry.name
                    ))
                })?;
                let path = join_asset_path(&pack.base_dir, &entry.name);
                let bytes = fs
                    .read(&path)
                    .map_err(|e| RenderError::ResourceUnavailable(format!("read {path}: {e}")))?;
                parse_msk(&bytes)
                    .map_err(|e| RenderError::InvalidInput(format!("parse {path}: {e}")))?
            }
            Err(e) => {
                return Err(RenderError::InvalidInput(format!(
                    "decode mask slot {mask_idx}: {e}"
                )));
            }
        };
        let id = upload_msk_with_space(
            engine,
            TextureId::INVALID,
            &msk,
            Some(&pal),
            true,
            TextureColorSpace::Srgb,
        )?;
        let out = MaskTexture {
            texture: id,
            width: msk.width,
            height: msk.height,
        };
        self.masks.insert(key, out);
        Ok(out)
    }

    /// Returns the number of `BACKFILES` horizon backdrop slots declared in `cluster`'s `.res`.
    #[must_use]
    pub fn backdrop_count(&self, cluster: ClusterId) -> usize {
        self.clusters
            .get(&cluster)
            .map_or(0, |pack| pack.res.back_files.len())
    }

    /// Lazily decodes and uploads `BACKFILES[back_idx]` (`TxrImage`), caching `(0, 0)` and
    /// `(0, height - 1)` corner texel RGBs for [`openkor_scene::BackdropBandColor`].
    pub fn get_or_upload_backdrop(
        &mut self,
        engine: &mut RenderEngine,
        cluster: ClusterId,
        back_idx: usize,
        vfs: Option<&dyn Vfs>,
    ) -> Result<BackdropTexture, RenderError> {
        let key = (cluster, back_idx);
        if let Some(&entry) = self.backdrops.get(&key) {
            return Ok(entry);
        }
        let pack = self.clusters.get(&cluster).ok_or_else(|| {
            RenderError::ResourceUnavailable(format!("cluster {cluster:?} not registered"))
        })?;
        let txr = match pack.res.decode_back_payload(&pack.pack_bytes, back_idx) {
            Ok(Some(img)) => img,
            Ok(None) => {
                let entry = pack.res.back_files.get(back_idx).ok_or_else(|| {
                    RenderError::ResourceUnavailable(format!(
                        "back slot {back_idx} out of range for {cluster:?}"
                    ))
                })?;
                let fs = vfs.ok_or_else(|| {
                    RenderError::ResourceUnavailable(format!(
                        "external backdrop {} requires Vfs",
                        entry.name
                    ))
                })?;
                let path = join_asset_path(&pack.base_dir, &entry.name);
                let bytes = fs
                    .read(&path)
                    .map_err(|e| RenderError::ResourceUnavailable(format!("read {path}: {e}")))?;
                parse_txr(&bytes, false)
                    .map_err(|e| RenderError::InvalidInput(format!("parse {path}: {e}")))?
            }
            Err(e) => {
                return Err(RenderError::InvalidInput(format!(
                    "decode back slot {back_idx}: {e}"
                )));
            }
        };
        let base_mip = txr
            .mips
            .first()
            .ok_or_else(|| RenderError::InvalidInput("backdrop TxrImage has no mips".into()))?;
        let w = base_mip.width;
        let h = base_mip.height;
        let rgba0 = txr
            .to_rgba8_mip(0, None, false)
            .map_err(|e| RenderError::InvalidInput(format!("backdrop RGBA8 decode: {e}")))?;
        let top_left_rgb = if rgba0.len() >= 4 {
            [rgba0[0], rgba0[1], rgba0[2]]
        } else {
            [0, 0, 0]
        };
        let bot_off = (h.saturating_sub(1) as usize) * (w as usize) * 4;
        let bottom_left_rgb = if bot_off + 3 <= rgba0.len() {
            [rgba0[bot_off], rgba0[bot_off + 1], rgba0[bot_off + 2]]
        } else {
            top_left_rgb
        };
        let id = engine.upload_rgba8_mips_with_space(
            TextureId::INVALID,
            &[Rgba8MipLevel {
                width: w,
                height: h,
                data: &rgba0,
            }],
            false,
            false,
            TextureColorSpace::Srgb,
        )?;
        let out = BackdropTexture {
            texture: id,
            width: w,
            height: h,
            top_left_rgb,
            bottom_left_rgb,
        };
        self.backdrops.insert(key, out);
        Ok(out)
    }

    /// Finds a texture slot index in `cluster`'s `.res` `TEXTUREFILES` matching `needle`
    /// case-insensitively by filename (e.g. `"glass.txr"` or `"glass_env.txr"`).
    #[must_use]
    pub fn find_texture_index(&self, cluster: ClusterId, needle: &str) -> Option<usize> {
        let pack = self.clusters.get(&cluster)?;
        let target = needle.to_ascii_lowercase();
        pack.res.texture_files.iter().position(|entry| {
            let norm = entry.name.replace('\\', "/").to_ascii_lowercase();
            norm == target || norm.rsplit('/').next() == Some(target.as_str())
        })
    }

    /// Returns an already-uploaded GPU [`TextureId`] for `(cluster, tex_idx, color_key)` if present.
    #[must_use]
    pub fn cached_texture_id(
        &self,
        cluster: ClusterId,
        tex_idx: usize,
        color_key: Option<u16>,
    ) -> Option<TextureId> {
        self.textures
            .get(&(cluster, tex_idx, color_key))
            .copied()
            .filter(|id| id.is_valid())
    }

    /// Uploads or updates an RGBA8 dynamic texture in place for `(cluster, tex_idx)` so
    /// procedural surfaces (`txr\glass.txr`, `txr\glass_env.txr`) never leak GPU textures.
    pub fn update_dynamic_rgba8_texture(
        &mut self,
        engine: &mut RenderEngine,
        cluster: ClusterId,
        tex_idx: usize,
        width: u32,
        height: u32,
        rgba: &[u8],
    ) -> Result<TextureId, RenderError> {
        let key = (cluster, tex_idx, None);
        let existing = self
            .textures
            .get(&key)
            .copied()
            .unwrap_or(TextureId::INVALID);
        let id = engine.upload_rgba8_mips_with_space(
            existing,
            &[Rgba8MipLevel {
                width,
                height,
                data: rgba,
            }],
            false,
            false,
            TextureColorSpace::Srgb,
        )?;
        self.textures.insert(key, id);
        self.dynamic_texture_keys.insert(key);
        self.loose_albedo_overrides.remove(&key);
        Ok(id)
    }

    /// Ensures `(cluster, tex_idx)` exists as a single-mip `width × height` `RGBA8` texture
    /// suitable as a GPU copy destination (e.g. `txr\glass_env.txr`), returning its [`TextureId`].
    pub fn ensure_dynamic_rgba8_target(
        &mut self,
        engine: &mut RenderEngine,
        cluster: ClusterId,
        tex_idx: usize,
        width: u32,
        height: u32,
    ) -> Result<TextureId, RenderError> {
        let key = (cluster, tex_idx, None);
        if let Some(&id) = self.textures.get(&key)
            && engine.is_single_mip_texture(id, width, height)
        {
            return Ok(id);
        }
        let blank = vec![0u8; (width as usize) * (height as usize) * 4];
        self.update_dynamic_rgba8_texture(engine, cluster, tex_idx, width, height, &blank)
    }

    /// Inserts an explicit pre-uploaded texture override (useful for synthetic tests and procedural assets).
    pub fn insert_texture_override(
        &mut self,
        cluster: ClusterId,
        tex_idx: usize,
        color_key: Option<u16>,
        id: TextureId,
    ) {
        self.textures.insert((cluster, tex_idx, color_key), id);
    }

    /// Inserts an explicit pre-uploaded mask override.
    pub fn insert_mask_override(&mut self, cluster: ClusterId, mask_idx: usize, mask: MaskTexture) {
        self.masks.insert((cluster, mask_idx), mask);
    }

    /// Inserts an explicit pre-uploaded backdrop override.
    pub fn insert_backdrop_override(
        &mut self,
        cluster: ClusterId,
        back_idx: usize,
        backdrop: BackdropTexture,
    ) {
        self.backdrops.insert((cluster, back_idx), backdrop);
    }

    /// Number of currently cached GPU textures across all clusters (including active PBR sidecars).
    #[must_use]
    pub fn cached_texture_count(&self) -> usize {
        let pbr_gpu_count: usize = self
            .pbr_sidecars
            .values()
            .map(|m| {
                usize::from(m.normal.is_valid())
                    + usize::from(m.roughness_metallic.is_valid())
                    + usize::from(m.emissive.is_valid())
            })
            .sum();
        self.textures.len() + pbr_gpu_count + self.masks.len() + self.backdrops.len()
    }

    /// Number of currently cached GPU static slab buffers across all clusters.
    #[must_use]
    pub fn cached_static_slab_buffer_count(&self) -> usize {
        self.static_slabs.values().map(|s| s.buffers.len()).sum()
    }

    /// Looks up a pre-baked static GPU slab slice for `key`, lazily baking `(key.cluster,
    /// key.intensity_enabled)` once on first encounter.
    ///
    /// Returns `Some((buffer, first_index, index_count))` only when `vertex_group`,
    /// `unlit_color_rgba`, and both stage UV coord options match the baked entry; otherwise
    /// returns `None` so `SceneSubmitter` falls back transparently to dynamic compilation.
    pub(crate) fn lookup_or_bake_static_mesh(
        &mut self,
        engine: &mut RenderEngine,
        graph: &SceneGraph,
        key: StaticMeshKey,
    ) -> Option<(StaticBufferId, u32, u32)> {
        let slab_key = (key.cluster, key.intensity_enabled);
        if !self.static_slabs.contains_key(&slab_key) {
            let slab =
                self.bake_cluster_static_slab(engine, graph, key.cluster, key.intensity_enabled);
            self.static_slabs.insert(slab_key, slab);
        }
        let slab = self.static_slabs.get(&slab_key)?;
        let entry = slab.entries.get(&(key.node, key.sub_face))?;
        if entry.baked_vertex_group != key.vertex_group
            || entry.baked_palette_decoupled_unlit != key.palette_decoupled_unlit
            || entry.baked_stage0_coord != key.stage0_coord_idx
            || entry.baked_stage1_coord != key.stage1_coord_idx
        {
            return None;
        }
        let buf = *slab.buffers.get(entry.slab_idx)?;
        Some((buf, entry.first_index, entry.index_count))
    }

    fn bake_cluster_static_slab(
        &self,
        engine: &mut RenderEngine,
        graph: &SceneGraph,
        cluster: ClusterId,
        intensity_enabled: bool,
    ) -> ClusterStaticSlab {
        let palette = self.palette_for_cluster(cluster);
        let keys = collect_cluster_static_mesh_keys(
            graph,
            cluster,
            intensity_enabled,
            MaterialCaps::default(),
            &palette,
            |tidx| self.tex_meta(cluster, tidx),
        );
        let max_bytes = STATIC_SLAB_MAX_BYTES.min(engine.adapter_info().max_buffer_size);
        let vert_stride_bytes = VERTEX_3D_STRIDE;
        let idx_stride_bytes = core::mem::size_of::<u32>() as u64;

        let mut buffers = Vec::new();
        let mut entries = BTreeMap::new();
        let mut cur_verts: Vec<Vertex3D> = Vec::new();
        let mut cur_indices: Vec<u32> = Vec::new();
        let mut raw_verts: Vec<SceneVertex3D> = Vec::new();
        let mut raw_indices: Vec<u32> = Vec::new();
        let mut compact_verts: Vec<Vertex3D> = Vec::new();
        let mut compact_indices: Vec<u32> = Vec::new();
        let mut remap: Vec<u32> = Vec::new();

        let flush_slab = |engine: &mut RenderEngine,
                          buffers: &mut Vec<StaticBufferId>,
                          cur_verts: &mut Vec<Vertex3D>,
                          cur_indices: &mut Vec<u32>|
         -> Option<usize> {
            if cur_verts.is_empty() || cur_indices.is_empty() {
                cur_verts.clear();
                cur_indices.clear();
                return None;
            }
            match engine.upload_static_buffer(cur_verts, cur_indices) {
                Ok(id) => {
                    let idx = buffers.len();
                    buffers.push(id);
                    cur_verts.clear();
                    cur_indices.clear();
                    Some(idx)
                }
                Err(_) => {
                    cur_verts.clear();
                    cur_indices.clear();
                    None
                }
            }
        };

        let mut pending_entries: Vec<((NodeId, Option<u32>), BakedStaticEntry)> = Vec::new();

        for k in keys {
            if !compile_static_mesh_into(graph, k, &palette, &mut raw_verts, &mut raw_indices) {
                continue;
            }
            compact_verts.clear();
            compact_indices.clear();
            if k.sub_face.is_none() {
                // Compact referenced vertices for `B3dMeshFaces::Triangles` so shared
                // `VertexGroup` vertices are not duplicated across sibling material nodes.
                remap.clear();
                remap.resize(raw_verts.len(), u32::MAX);
                compact_indices.reserve(raw_indices.len());
                for &old_idx in &raw_indices {
                    let old = old_idx as usize;
                    let mapped = remap[old];
                    if mapped == u32::MAX {
                        let next = compact_verts.len() as u32;
                        remap[old] = next;
                        let v = &raw_verts[old];
                        compact_verts.push(Vertex3D::from_d3d_argb(
                            v.pos, v.normal, v.color, v.uv0, v.uv1,
                        ));
                        compact_indices.push(next);
                    } else {
                        compact_indices.push(mapped);
                    }
                }
            } else {
                compact_verts.reserve(raw_verts.len());
                for v in &raw_verts {
                    compact_verts.push(Vertex3D::from_d3d_argb(
                        v.pos, v.normal, v.color, v.uv0, v.uv1,
                    ));
                }
                compact_indices.extend_from_slice(&raw_indices);
            }

            let add_vb = (compact_verts.len() as u64).saturating_mul(vert_stride_bytes);
            let add_ib = (compact_indices.len() as u64).saturating_mul(idx_stride_bytes);
            if add_vb > max_bytes || add_ib > max_bytes {
                continue;
            }
            let cur_vb = (cur_verts.len() as u64).saturating_mul(vert_stride_bytes);
            let cur_ib = (cur_indices.len() as u64).saturating_mul(idx_stride_bytes);
            let would_overflow_u32 = cur_verts
                .len()
                .checked_add(compact_verts.len())
                .is_none_or(|n| u32::try_from(n).is_err())
                || cur_indices
                    .len()
                    .checked_add(compact_indices.len())
                    .is_none_or(|n| u32::try_from(n).is_err());
            if !cur_verts.is_empty()
                && (cur_vb.saturating_add(add_vb) > max_bytes
                    || cur_ib.saturating_add(add_ib) > max_bytes
                    || would_overflow_u32)
            {
                if let Some(slab_idx) =
                    flush_slab(engine, &mut buffers, &mut cur_verts, &mut cur_indices)
                {
                    for (ek, mut ev) in pending_entries.drain(..) {
                        ev.slab_idx = slab_idx;
                        entries.insert(ek, ev);
                    }
                } else {
                    pending_entries.clear();
                }
            }

            let base_vertex = cur_verts.len() as u32;
            let first_index = cur_indices.len() as u32;
            let index_count = compact_indices.len() as u32;
            cur_verts.extend_from_slice(&compact_verts);
            cur_indices.reserve(compact_indices.len());
            for &ci in &compact_indices {
                cur_indices.push(base_vertex + ci);
            }
            pending_entries.push((
                (k.node, k.sub_face),
                BakedStaticEntry {
                    slab_idx: 0,
                    first_index,
                    index_count,
                    baked_vertex_group: k.vertex_group,
                    baked_palette_decoupled_unlit: k.palette_decoupled_unlit,
                    baked_stage0_coord: k.stage0_coord_idx,
                    baked_stage1_coord: k.stage1_coord_idx,
                },
            ));
        }

        if let Some(slab_idx) = flush_slab(engine, &mut buffers, &mut cur_verts, &mut cur_indices) {
            for (ek, mut ev) in pending_entries.drain(..) {
                ev.slab_idx = slab_idx;
                entries.insert(ek, ev);
            }
        }

        ClusterStaticSlab { buffers, entries }
    }

    /// Releases every GPU texture and static geometry slab owned by `cluster` and removes its `.res` pack.
    pub fn unload_cluster(&mut self, engine: &mut RenderEngine, cluster: ClusterId) {
        let tex_keys: Vec<_> = self
            .textures
            .keys()
            .copied()
            .filter(|(c, _, _)| *c == cluster)
            .collect();
        for k in tex_keys {
            self.loose_albedo_overrides.remove(&k);
            self.dynamic_texture_keys.remove(&k);
            if let Some(id) = self.textures.remove(&k) {
                engine.destroy_texture(id);
            }
        }
        let pbr_keys: Vec<_> = self
            .pbr_sidecars
            .keys()
            .copied()
            .filter(|(c, _)| *c == cluster)
            .collect();
        for k in pbr_keys {
            if let Some(maps) = self.pbr_sidecars.remove(&k) {
                if !maps.is_empty() {
                    self.pbr_sidecar_count = self.pbr_sidecar_count.saturating_sub(1);
                }
                destroy_pbr_maps(engine, maps);
            }
        }
        let mask_keys: Vec<_> = self
            .masks
            .keys()
            .copied()
            .filter(|(c, _)| *c == cluster)
            .collect();
        for k in mask_keys {
            if let Some(m) = self.masks.remove(&k) {
                engine.destroy_texture(m.texture);
            }
        }
        let back_keys: Vec<_> = self
            .backdrops
            .keys()
            .copied()
            .filter(|(c, _)| *c == cluster)
            .collect();
        for k in back_keys {
            if let Some(b) = self.backdrops.remove(&k) {
                engine.destroy_texture(b.texture);
            }
        }
        for intensity in [false, true] {
            if let Some(slab) = self.static_slabs.remove(&(cluster, intensity)) {
                for buf in slab.buffers {
                    engine.destroy_static_buffer(buf);
                }
            }
        }
        self.clusters.remove(&cluster);
    }

    /// Releases every GPU texture and static geometry slab owned by all clusters in the bank.
    pub fn unload_all(&mut self, engine: &mut RenderEngine) {
        for id in std::mem::take(&mut self.textures).into_values() {
            engine.destroy_texture(id);
        }
        self.loose_albedo_overrides.clear();
        self.dynamic_texture_keys.clear();
        for maps in std::mem::take(&mut self.pbr_sidecars).into_values() {
            destroy_pbr_maps(engine, maps);
        }
        self.pbr_sidecar_count = 0;
        self.pbr_dir_pngs.clear();
        for m in std::mem::take(&mut self.masks).into_values() {
            engine.destroy_texture(m.texture);
        }
        for b in std::mem::take(&mut self.backdrops).into_values() {
            engine.destroy_texture(b.texture);
        }
        for slab in std::mem::take(&mut self.static_slabs).into_values() {
            for buf in slab.buffers {
                engine.destroy_static_buffer(buf);
            }
        }
        self.clusters.clear();
        self.all_prewarmed = true;
    }
}

fn classify_pack_materials(
    res: &SceneResFile,
    tex_alpha_kind: &[TextureAlphaKind],
    overrides: &MaterialOverrides,
) -> Vec<SemanticMaterial> {
    res.materials
        .iter()
        .map(|entry| {
            let tex_idx = usize::try_from(entry.spec.tex_idx).ok();
            let tex_name = tex_idx
                .and_then(|i| res.texture_files.get(i))
                .map(|t| t.name.as_str());
            let alpha_kind = tex_idx.and_then(|i| tex_alpha_kind.get(i).copied());
            classify_retail_material(&entry.name, tex_name, &entry.spec, alpha_kind, overrides)
        })
        .collect()
}

fn classify_alpha_bytes(alphas: impl Iterator<Item = u8>) -> TextureAlphaKind {
    let mut has_low_alpha = false;
    let mut non_zero = 0usize;
    let mut hi_alpha = 0usize;
    for a in alphas {
        if a < 128 {
            has_low_alpha = true;
        }
        if a > 0 {
            non_zero += 1;
            if a >= 224 {
                hi_alpha += 1;
            }
        }
    }
    if !has_low_alpha {
        TextureAlphaKind::SolidHighAlpha
    } else if non_zero > 0 && hi_alpha * 100 >= non_zero * 85 {
        TextureAlphaKind::OpaqueCutout
    } else {
        TextureAlphaKind::SoftTranslucent
    }
}

fn probe_texture_alpha_kind(bytes: &[u8], fmt: TxrPixelFormat) -> TextureAlphaKind {
    if !fmt.has_alpha_channel() || bytes.len() < 18 {
        return TextureAlphaKind::SoftTranslucent;
    }
    let id_len = usize::from(bytes[0]);
    let cmap_type = bytes[1];
    let img_type = bytes[2];
    let w = usize::from(u16::from_le_bytes([bytes[12], bytes[13]]));
    let h = usize::from(u16::from_le_bytes([bytes[14], bytes[15]]));
    let bpp = bytes[16];
    if w == 0 || h == 0 {
        return TextureAlphaKind::SoftTranslucent;
    }
    // Zero-allocation fast path for uncompressed truecolor 16-bit ARGB4444 and 32-bit ARGB8888.
    if cmap_type == 0 && img_type == 2 {
        let pix_off = 18 + id_len;
        match (fmt, bpp) {
            (TxrPixelFormat::Argb4444, 16) => {
                let byte_len = w.saturating_mul(h).saturating_mul(2);
                if let Some(pix) = bytes.get(pix_off..pix_off.saturating_add(byte_len)) {
                    return classify_alpha_bytes(pix.as_chunks::<2>().0.iter().map(|c| {
                        let a4 = (u16::from_le_bytes([c[0], c[1]]) >> 12) as u8;
                        a4 | (a4 << 4)
                    }));
                }
                return TextureAlphaKind::SoftTranslucent;
            }
            (TxrPixelFormat::Argb8888, 32) => {
                let byte_len = w.saturating_mul(h).saturating_mul(4);
                if let Some(pix) = bytes.get(pix_off..pix_off.saturating_add(byte_len)) {
                    return classify_alpha_bytes(pix.as_chunks::<4>().0.iter().map(|c| c[3]));
                }
                return TextureAlphaKind::SoftTranslucent;
            }
            _ => {}
        }
    }
    // Fallback for RLE-compressed (`img_type == 10`) or non-standard TGA layouts.
    let Ok(img) = parse_txr(bytes, false) else {
        return TextureAlphaKind::SoftTranslucent;
    };
    let Some(mip0) = img.mips.first() else {
        return TextureAlphaKind::SoftTranslucent;
    };
    match img.format {
        TxrPixelFormat::Argb4444 => {
            classify_alpha_bytes(mip0.data.as_chunks::<2>().0.iter().map(|c| {
                let a4 = (u16::from_le_bytes([c[0], c[1]]) >> 12) as u8;
                a4 | (a4 << 4)
            }))
        }
        TxrPixelFormat::Argb8888 => {
            classify_alpha_bytes(mip0.data.as_chunks::<4>().0.iter().map(|c| c[3]))
        }
        _ => TextureAlphaKind::SoftTranslucent,
    }
}

fn probe_msk_dims(bytes: &[u8]) -> Option<(i32, i32)> {
    if bytes.len() < 8 {
        return None;
    }
    let tag = &bytes[..4];
    if !matches!(tag, b"MASK" | b"MSKR" | b"MSK8" | b"MS16") {
        return None;
    }
    let w = u16::from_le_bytes([bytes[4], bytes[5]]);
    let h = u16::from_le_bytes([bytes[6], bytes[7]]);
    (w > 0 && h > 0).then_some((i32::from(w), i32::from(h)))
}

fn parent_dir(path: &str) -> String {
    match path.rfind(['/', '\\']) {
        Some(idx) => path[..idx].to_string(),
        None => String::new(),
    }
}

fn join_asset_path(base_dir: &str, name: &str) -> String {
    let trimmed = name.trim_start_matches(['/', '\\']);
    if base_dir.is_empty() {
        trimmed.to_string()
    } else {
        format!("{}/{trimmed}", base_dir.trim_end_matches(['/', '\\']))
    }
}

fn destroy_pbr_maps(engine: &mut RenderEngine, maps: PbrTextureMaps) {
    if maps.normal.is_valid() {
        engine.destroy_texture(maps.normal);
    }
    if maps.roughness_metallic.is_valid() {
        engine.destroy_texture(maps.roughness_metallic);
    }
    if maps.emissive.is_valid() {
        engine.destroy_texture(maps.emissive);
    }
}

/// Returns `true` for runtime-updated windscreen refraction/raindrop targets (`glass.txr`,
/// `glass_env.txr`) that must never be overridden or evicted by loose static `.png` albedos.
fn is_dynamic_windscreen_texture(entry_name: &str) -> bool {
    let norm = entry_name.replace('\\', "/").to_ascii_lowercase();
    let base = norm.rsplit('/').next().unwrap_or(norm.as_str());
    matches!(base, "glass.txr" | "glass_env.txr")
}

/// Normalizes a `.res` texture entry name (`txr\road01.txr`) to a forward-slash stem
/// (`txr/road01`), stripping a file extension only when `.` occurs after the last `/`.
fn sidecar_texture_stem(entry_name: &str) -> String {
    let mut norm = entry_name.replace('\\', "/");
    while let Some(stripped) = norm.strip_prefix("./").or_else(|| norm.strip_prefix('/')) {
        norm = stripped.to_owned();
    }
    let last_slash = norm.rfind('/');
    if let Some(dot_idx) = norm.rfind('.')
        && last_slash.is_none_or(|slash| dot_idx > slash)
    {
        norm.truncate(dot_idx);
    }
    norm
}

fn sample_channel_bilinear(img: &PngImage, x_norm: f32, y_norm: f32) -> u8 {
    let w = img.width as usize;
    let h = img.height as usize;
    if w == 0 || h == 0 {
        return 255;
    }
    let fx = (x_norm * (w as f32) - 0.5).clamp(0.0, (w - 1) as f32);
    let fy = (y_norm * (h as f32) - 0.5).clamp(0.0, (h - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - (x0 as f32);
    let ty = fy - (y0 as f32);
    let p00 = f32::from(img.rgba[(y0 * w + x0) * 4]);
    let p10 = f32::from(img.rgba[(y0 * w + x1) * 4]);
    let p01 = f32::from(img.rgba[(y1 * w + x0) * 4]);
    let p11 = f32::from(img.rgba[(y1 * w + x1) * 4]);
    let top = p00 + (p10 - p00) * tx;
    let bot = p01 + (p11 - p01) * tx;
    (top + (bot - top) * ty).round().clamp(0.0, 255.0) as u8
}

/// Packs optional `*_roughness.png` (`R`) and `*_metallic.png` (`G`) into one tightly packed
/// linear `RGBA8` texture (`B = 255`, `A = 255`), bilinearly resampling mismatched dimensions.
fn pack_roughness_metallic(
    rough: Option<&PngImage>,
    metal: Option<&PngImage>,
    max_dim: u32,
) -> (u32, u32, Vec<u8>) {
    let cap = max_dim.max(1);
    let target_w = rough
        .map_or(1, |r| r.width)
        .max(metal.map_or(1, |m| m.width))
        .min(cap);
    let target_h = rough
        .map_or(1, |r| r.height)
        .max(metal.map_or(1, |m| m.height))
        .min(cap);
    let w = target_w as usize;
    let h = target_h as usize;
    let mut out = vec![255u8; w * h * 4];
    let exact_r = rough.is_some_and(|r| r.width == target_w && r.height == target_h);
    let exact_m = metal.is_some_and(|m| m.width == target_w && m.height == target_h);

    for y in 0..h {
        let yn = (y as f32 + 0.5) / (h as f32);
        for x in 0..w {
            let xn = (x as f32 + 0.5) / (w as f32);
            let idx = (y * w + x) * 4;
            let r_val = match rough {
                Some(r) if exact_r => r.rgba[idx],
                Some(r) => sample_channel_bilinear(r, xn, yn),
                None => 255,
            };
            let m_val = match metal {
                Some(m) if exact_m => m.rgba[idx],
                Some(m) => sample_channel_bilinear(m, xn, yn),
                None => 255,
            };
            out[idx] = r_val;
            out[idx + 1] = m_val;
        }
    }
    (target_w, target_h, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use openkor_formats::scene_res::{MaterialEntry, SceneResMode, parse_material_spec};
    use openkor_formats::txr::TxrMipLevel;

    #[test]
    fn scene_asset_bank_inherits_base_palette_and_tracks_notile_force_clamp() {
        let mut bank = SceneAssetBank::new();
        let mut common_pal = Palette256::default_retail();
        common_pal.rgb[255] = [50, 59, 18];
        bank.set_base_palette(common_pal);

        let res = SceneResFile {
            mode: SceneResMode::Text,
            colors: Vec::new(),
            effects: Vec::new(),
            sound_files: Vec::new(),
            sounds: Vec::new(),
            mask_files: Vec::new(),
            texture_files: vec![
                openkor_formats::scene_res::TextureFileEntry {
                    name: "a.txr".into(),
                    noload: false,
                    memfix: false,
                    bumpcoord: false,
                    extra_param: 0,
                    payload: None,
                },
                openkor_formats::scene_res::TextureFileEntry {
                    name: "b.txr".into(),
                    noload: false,
                    memfix: false,
                    bumpcoord: true,
                    extra_param: 0,
                    payload: None,
                },
            ],
            materials: vec![MaterialEntry {
                name: "m0".into(),
                raw_spec: "tex 1 notile".into(),
                spec: parse_material_spec("tex 1 notile", false),
            }],
            palette_files: Vec::new(),
            back_files: Vec::new(),
        };

        let clu = ClusterId(2);
        bank.register_cluster_res(clu, res, Vec::new(), "ENV", None, false);
        assert_eq!(bank.palette_for_cluster(clu).rgb[255], [50, 59, 18]);
        assert!(bank.tex_meta(clu, 0).force_clamp);
        assert!(!bank.tex_meta(clu, 1).force_clamp);
        assert_eq!(bank.tex_meta(clu, 1).format, TxrPixelFormat::V8U8);

        bank.set_shared_palette_entry(8, [12, 34, 56]);
        assert_eq!(bank.palette_for_cluster(clu).rgb[8], [12, 34, 56]);
    }

    #[test]
    fn upload_txr_rejects_empty_mips_cleanly() {
        let _guard = crate::LIB_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut engine = RenderEngine::new_offscreen(crate::RenderConfig {
            width: 32,
            height: 32,
            force_fallback_adapter: false,
            vsync: false,
            msaa_samples: 1,
            render_scale: 1.0,
            ..crate::RenderConfig::default()
        })
        .expect("offscreen engine");
        let empty = TxrImage {
            width: 0,
            height: 0,
            format: TxrPixelFormat::Rgb565,
            palette: None,
            mips: Vec::new(),
        };
        assert!(upload_txr(&mut engine, TextureId::INVALID, &empty, None, false).is_err());

        // Valid 2x2 RGB565 with colorkey must set `has_color_key = true` and `mip_count = 1`.
        let key: u16 = 0x07E0;
        let mut data = Vec::new();
        for p in [key, 0xF800u16, 0xF800u16, 0xF800u16] {
            data.extend_from_slice(&p.to_le_bytes());
        }
        let img = TxrImage {
            width: 2,
            height: 2,
            format: TxrPixelFormat::Rgb565,
            palette: None,
            mips: vec![TxrMipLevel {
                width: 2,
                height: 2,
                data,
            }],
        };
        let id = upload_txr(&mut engine, TextureId::INVALID, &img, Some(key), true).unwrap();
        let info = engine.texture_info(id).expect("tex info");
        assert_eq!(info, (2, 2, 1, true));
        engine.destroy_texture(id);

        // Index8 .fon (`MENU.FON`/`LARGE.FON`): reject empty/truncated mips, upload valid white coverage
        let make_index8_fon = |mips: Vec<TxrMipLevel>| FonFont {
            default_width: 1,
            height: 1,
            pre_offsets: [0; 256],
            widths: [1; 256],
            row_stride: 1,
            glyphs: vec![0; 256],
            atlas: TxrImage {
                width: 2,
                height: 2,
                format: TxrPixelFormat::Index8,
                palette: None,
                mips,
            },
        };
        assert!(
            upload_fon_atlas(
                &mut engine,
                TextureId::INVALID,
                &make_index8_fon(Vec::new()),
                Some(0),
            )
            .is_err()
        );
        assert!(
            upload_fon_atlas(
                &mut engine,
                TextureId::INVALID,
                &make_index8_fon(vec![TxrMipLevel {
                    width: 2,
                    height: 2,
                    data: vec![0, 2],
                }]),
                Some(0),
            )
            .is_err()
        );
        let valid_fon = make_index8_fon(vec![TxrMipLevel {
            width: 2,
            height: 2,
            data: vec![0, 2, 3, 0],
        }]);
        let fon_id = upload_fon_atlas(&mut engine, TextureId::INVALID, &valid_fon, Some(0))
            .expect("valid Index8 fon upload");
        assert_eq!(engine.texture_info(fon_id), Some((2, 2, 1, true)));
        engine.destroy_texture(fon_id);
    }

    #[test]
    fn probe_argb4444_distinguishes_solid_glass_cutout_and_soft_shadow() {
        let make_tga = |pixels: &[u16]| -> Vec<u8> {
            let mut buf = vec![0u8; 18];
            buf[2] = 2; // uncompressed true-color
            buf[12] = pixels.len() as u8;
            buf[14] = 1;
            buf[16] = 16; // bpp = 16
            for &p in pixels {
                buf.extend_from_slice(&p.to_le_bytes());
            }
            buf
        };
        // Solid glass (`mat_store_h2`: alpha 12..15 / 15) -> SolidHighAlpha
        let glass = make_tga(&[0xCFFF, 0xDFFF, 0xFFFF, 0xC888]);
        assert_eq!(
            probe_texture_alpha_kind(&glass, TxrPixelFormat::Argb4444),
            TextureAlphaKind::SolidHighAlpha
        );

        // Forest/horizon cutout (`For22_01/02`, `fon*`: alpha 0 sky + >=85% opaque interior) -> OpaqueCutout
        let forest = make_tga(&[
            0x0000, 0x0000, 0x5123, 0xF123, 0xF123, 0xF123, 0xF123, 0xF123, 0xF123, 0xE123,
        ]);
        assert_eq!(
            probe_texture_alpha_kind(&forest, TxrPixelFormat::Argb4444),
            TextureAlphaKind::OpaqueCutout
        );

        // Soft shadow / wall decal (`mat_store_sh`, `stos_lrepair`, `h_11`) -> SoftTranslucent
        let shadow = make_tga(&[0x0000, 0x8000, 0xA000, 0xE000]);
        assert_eq!(
            probe_texture_alpha_kind(&shadow, TxrPixelFormat::Argb4444),
            TextureAlphaKind::SoftTranslucent
        );

        // Color-mapped TGA (`cmap_type != 0`) must fall back safely instead of reading palette bytes.
        let mut cmapped = forest;
        cmapped[1] = 1;
        assert_eq!(
            probe_texture_alpha_kind(&cmapped, TxrPixelFormat::Argb4444),
            TextureAlphaKind::SoftTranslucent
        );

        // 32-bit Argb8888 (uncompressed + RLE): SolidHighAlpha, OpaqueCutout, SoftTranslucent.
        let make_tga32 = |alphas: &[u8]| -> Vec<u8> {
            let mut buf = vec![0u8; 18];
            buf[2] = 2; // uncompressed true-color
            buf[12] = alphas.len() as u8;
            buf[14] = 1;
            buf[16] = 32;
            buf[17] = 0x28; // top-down, 8 alpha bits
            for &a in alphas {
                buf.extend_from_slice(&[0x10, 0x20, 0x30, a]);
            }
            buf
        };
        assert_eq!(
            probe_texture_alpha_kind(&make_tga32(&[200, 224, 255, 128]), TxrPixelFormat::Argb8888),
            TextureAlphaKind::SolidHighAlpha
        );
        assert_eq!(
            probe_texture_alpha_kind(
                &make_tga32(&[0, 0, 80, 255, 255, 255, 255, 255, 255, 240]),
                TxrPixelFormat::Argb8888,
            ),
            TextureAlphaKind::OpaqueCutout
        );
        assert_eq!(
            probe_texture_alpha_kind(&make_tga32(&[0, 120, 160, 255]), TxrPixelFormat::Argb8888),
            TextureAlphaKind::SoftTranslucent
        );

        // RLE-compressed 32-bit Argb8888 cutout exercises the parse_txr fallback path.
        let mut rle_cutout = vec![0u8; 18];
        rle_cutout[2] = 10; // RLE true-color
        rle_cutout[12] = 10;
        rle_cutout[14] = 1;
        rle_cutout[16] = 32;
        rle_cutout[17] = 0x28;
        rle_cutout.push(0x80 | 1); // 2 transparent pixels
        rle_cutout.extend_from_slice(&[0, 0, 0, 0]);
        rle_cutout.push(0x80 | 7); // 8 opaque pixels
        rle_cutout.extend_from_slice(&[10, 20, 30, 255]);
        assert_eq!(
            probe_texture_alpha_kind(&rle_cutout, TxrPixelFormat::Argb8888),
            TextureAlphaKind::OpaqueCutout
        );
    }

    #[test]
    fn sidecar_stem_and_roughness_metallic_packing_handle_dotted_dirs_and_mismatched_dims() {
        assert_eq!(sidecar_texture_stem(r"txr\road01.txr"), "txr/road01");
        assert_eq!(sidecar_texture_stem("./v1.0/road01"), "v1.0/road01");
        assert_eq!(sidecar_texture_stem("/v1.0/road01.TGA"), "v1.0/road01");
        assert_eq!(sidecar_texture_stem(""), "");

        // 2x2 roughness (0, 100 / 200, 255) + 1x1 metallic (64) -> packed 2x2 RGBA8.
        let rough = PngImage {
            width: 2,
            height: 2,
            rgba: vec![
                0, 0, 0, 255, 100, 100, 100, 255, 200, 200, 200, 255, 255, 255, 255, 255,
            ],
        };
        let metal = PngImage {
            width: 1,
            height: 1,
            rgba: vec![64, 64, 64, 255],
        };
        let (w, h, packed) = pack_roughness_metallic(Some(&rough), Some(&metal), 1024);
        assert_eq!((w, h), (2, 2));
        assert_eq!(
            packed,
            vec![
                0, 64, 255, 255, 100, 64, 255, 255, 200, 64, 255, 255, 255, 64, 255, 255
            ]
        );
    }

    #[test]
    fn loose_albedo_png_override_classic_switch_hot_reload_colorkey_and_fallbacks() {
        let _gpu_guard = crate::LIB_GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        use openkor_formats::png::encode_rgb_png;
        use openkor_formats::scene_res::{SceneResFile, SceneResMode, TextureFileEntry};
        use openkor_vfs::MemoryVfs;

        let make_tga24 = |r: u8, g: u8, b: u8| -> Vec<u8> {
            let mut buf = vec![0u8; 18];
            buf[2] = 2; // uncompressed truecolor
            buf[12] = 2;
            buf[14] = 2;
            buf[16] = 24;
            buf[17] = 0x20;
            for _ in 0..4 {
                buf.extend_from_slice(&[b, g, r]);
            }
            buf
        };
        let make_bump_v8u8 = || -> Vec<u8> {
            let mut buf = vec![0u8; 18];
            buf[2] = 2;
            buf[12] = 2;
            buf[14] = 2;
            buf[16] = 16;
            buf[17] = 0x20;
            buf.extend_from_slice(&[0u8; 8]);
            buf
        };

        let tga_red = make_tga24(220, 20, 20);
        let tga_blue = make_tga24(20, 20, 220);
        let tga_bump = make_bump_v8u8();
        let mut pack_bytes = Vec::new();
        let r0 = {
            let s = pack_bytes.len();
            pack_bytes.extend_from_slice(&tga_red);
            s..pack_bytes.len()
        };
        let r1 = {
            let s = pack_bytes.len();
            pack_bytes.extend_from_slice(&tga_blue);
            s..pack_bytes.len()
        };
        let r2 = {
            let s = pack_bytes.len();
            pack_bytes.extend_from_slice(&tga_bump);
            s..pack_bytes.len()
        };
        let r3 = {
            let s = pack_bytes.len();
            pack_bytes.extend_from_slice(&tga_red);
            s..pack_bytes.len()
        };
        let r4 = {
            let s = pack_bytes.len();
            pack_bytes.extend_from_slice(&tga_blue);
            s..pack_bytes.len()
        };

        let res = SceneResFile {
            mode: SceneResMode::Binary,
            palette_files: Vec::new(),
            sound_files: Vec::new(),
            back_files: Vec::new(),
            mask_files: Vec::new(),
            texture_files: vec![
                TextureFileEntry {
                    name: r"txr\cab_main.txr".into(),
                    memfix: false,
                    noload: false,
                    bumpcoord: false,
                    extra_param: 0,
                    payload: Some(r0),
                },
                TextureFileEntry {
                    name: r"txr\corrupt_slot.txr".into(),
                    memfix: false,
                    noload: false,
                    bumpcoord: false,
                    extra_param: 0,
                    payload: Some(r1),
                },
                TextureFileEntry {
                    name: r"txr\water_bump.txr".into(),
                    memfix: false,
                    noload: false,
                    bumpcoord: true,
                    extra_param: 0,
                    payload: Some(r2),
                },
                TextureFileEntry {
                    name: r"txr\late_added.txr".into(),
                    memfix: false,
                    noload: false,
                    bumpcoord: false,
                    extra_param: 0,
                    payload: Some(r3),
                },
                TextureFileEntry {
                    name: r"txr\glass.txr".into(),
                    memfix: false,
                    noload: false,
                    bumpcoord: false,
                    extra_param: 0,
                    payload: Some(r4),
                },
            ],
            colors: Vec::new(),
            effects: Vec::new(),
            sounds: Vec::new(),
            materials: Vec::new(),
        };

        let vfs = MemoryVfs::new();
        vfs.create_dir_all("COMMON/txr").unwrap();
        let png_green = encode_rgb_png(2, 2, &[20, 220, 40, 255].repeat(4)).unwrap();
        let png_yellow = encode_rgb_png(2, 2, &[230, 220, 30, 255].repeat(4)).unwrap();
        vfs.write("COMMON/txr/cab_main.png", &png_green).unwrap();
        vfs.write("COMMON/txr/corrupt_slot.png", b"not-a-valid-png")
            .unwrap();
        vfs.write("COMMON/txr/water_bump.png", &png_green).unwrap();
        vfs.write("COMMON/txr/glass.png", &png_green).unwrap();

        let mut engine = RenderEngine::new_offscreen(crate::RenderConfig {
            width: 32,
            height: 32,
            ..Default::default()
        })
        .expect("offscreen engine");
        let cid = ClusterId(0);
        let mut bank = SceneAssetBank::new();
        bank.register_cluster_res(cid, res, pack_bytes, "COMMON", Some(&vfs), false);

        // 1. Start in Classic (`allow_loose_albedo = false`): retail texture caches first.
        bank.set_allow_loose_albedo(&mut engine, false, Some(&vfs));
        assert!(!bank.allow_loose_albedo());
        let id_classic = bank
            .get_or_upload_texture(&mut engine, cid, 0, None, Some(&vfs))
            .expect("classic retail upload");
        let id_classic_ckey = bank
            .get_or_upload_texture(&mut engine, cid, 0, Some(0x07E0), Some(&vfs))
            .expect("classic colorkey upload");
        assert_eq!(bank.loose_albedo_override_count(), 0);

        // 2. Switch Classic -> Modern: cached retail slots shadowed by loose PNG must evict & reload!
        assert!(bank.has_loose_albedo_png(&vfs, "COMMON", "txr/cab_main"));
        bank.set_allow_loose_albedo(&mut engine, true, Some(&vfs));
        assert!(bank.allow_loose_albedo());
        assert_eq!(bank.cached_texture_count(), 0);
        // No-op repeat call must not disturb cache.
        bank.set_allow_loose_albedo(&mut engine, true, Some(&vfs));
        let id_mod = bank
            .get_or_upload_texture(&mut engine, cid, 0, None, Some(&vfs))
            .expect("modern loose albedo upload");
        let id_mod_ckey = bank
            .get_or_upload_texture(&mut engine, cid, 0, Some(0x07E0), Some(&vfs))
            .expect("modern loose colorkey upload");
        assert_ne!(id_mod, id_classic);
        assert_ne!(id_mod_ckey, id_classic_ckey);
        assert!(engine.texture_has_color_key(id_mod_ckey));
        assert!(!engine.texture_has_color_key(id_mod));
        assert_eq!(bank.loose_albedo_override_count(), 2);

        // 3. Corrupt PNG warns and falls back to retail .txr cleanly (not recorded as loose override).
        let id_corrupt_fb = bank
            .get_or_upload_texture(&mut engine, cid, 1, None, Some(&vfs))
            .expect("corrupt PNG must fall back to retail");
        assert!(id_corrupt_fb.is_valid());
        assert_eq!(bank.loose_albedo_override_count(), 2);

        // 4. `bumpcoord` (V8U8) and dynamic `glass.txr` must bypass loose PNG overrides.
        let id_bump = bank
            .get_or_upload_texture(&mut engine, cid, 2, None, Some(&vfs))
            .expect("bumpcoord retail");
        assert!(id_bump.is_valid());
        let id_glass = bank
            .get_or_upload_texture(&mut engine, cid, 4, None, Some(&vfs))
            .expect("glass retail");
        assert!(id_glass.is_valid());
        assert_eq!(bank.loose_albedo_override_count(), 2);

        // 5. Cache retail slot 3 (`late_added.txr`), then add `late_added.png` and hot reload.
        let id_late_retail = bank
            .get_or_upload_texture(&mut engine, cid, 3, None, Some(&vfs))
            .expect("late retail upload");
        vfs.write("COMMON/txr/late_added.png", &png_yellow).unwrap();
        let _ = bank.reload_materials_and_pbr(&mut engine, &vfs, "materials.ini");
        assert_eq!(bank.loose_albedo_override_count(), 0);
        let id_late_mod = bank
            .get_or_upload_texture(&mut engine, cid, 3, None, Some(&vfs))
            .expect("late loose albedo after hot reload");
        assert_ne!(id_late_mod, id_late_retail);
        assert_eq!(bank.loose_albedo_override_count(), 1);

        // 6. Unload cluster frees every GPU texture with zero leaks.
        bank.unload_cluster(&mut engine, cid);
        assert_eq!(bank.loose_albedo_override_count(), 0);
        assert_eq!(bank.cached_texture_count(), 0);
    }
}
