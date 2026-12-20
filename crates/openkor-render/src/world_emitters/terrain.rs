use crate::engine::RenderEngine;
use crate::formats_upload::SceneAssetBank;
use crate::types::{
    CullMode, RenderError, ShadowDrawDesc, StaticBufferId, TexAddress, TextureId, Vertex3D,
};
use openkor_math::Vec3;
use openkor_scene::{
    BoundingSphere, ClusterId, PortalViewState, SceneGraph, build_d3d_camera_matrices,
    compile_fog_ambient,
};
use openkor_terrain::{
    DECAL_LIST_COUNT, DecalVertex, GridBounds, NoiseTables, PlacePlantsConfig, SolidTree,
    TILE_CELLS, TerrainCell, compute_tile_normals, decode_tile_heights, dirty_vertex_uvs,
    place_plants_nearest, sample_height, tile_location,
};
use openkor_vfs::Vfs;

use super::{
    DetRng, WorldEmitterCamera, build_named_material_draw_state, find_material_idx,
    rank_lights_for_sphere,
};

/// Retail sand-vs-rock terrain split height (`474.9 - 15.0 - 0.5 = 459.4`, `terrain.cpp:659`).
pub const TERRAIN_SPLIT_HEIGHT: f32 = 459.4_f32;
/// Retail terrain plateau bounds matching `GridBuildParams::compute([3550.0, -4480.0], 3000.0, 3000.0)`.
pub const TERRAIN_GRID_BOUNDS: GridBounds = GridBounds {
    origin_x: 2050.0,
    max_x: 5050.0,
    origin_y: -5980.0,
    max_y: -2980.0,
    scale_x: 3000.0 / 768.0,
    scale_y: 3000.0 / 768.0,
};
const TERRAIN_FOLIAGE_MATERIALS: [&str; DECAL_LIST_COUNT] =
    ["kust", "tree23", "tree45", "aa2", "aa3"];

// ============================================================================
// TerrainRenderer
// ============================================================================

/// Pure-Rust terrain heightfield & foliage billboard renderer (`ENV/terrain0..2.raw`).
pub struct TerrainRenderer {
    tiles: [Box<[TerrainCell; TILE_CELLS]>; 3],
    bounds: GridBounds,
    noise: NoiseTables,
    gpu_slab: Option<StaticBufferId>,
    low_index_range: (u32, u32),
    high_index_range: (u32, u32),
    scratch_decal_lists: [Vec<DecalVertex>; DECAL_LIST_COUNT],
    scratch_shadow_decal_lists: [Vec<DecalVertex>; DECAL_LIST_COUNT],
    scratch_shadow_foliage_gpu: [Vec<Vertex3D>; DECAL_LIST_COUNT],
    scratch_shadow_foliage_tex: [Option<TextureId>; DECAL_LIST_COUNT],
    scratch_decal_gpu: Vec<Vertex3D>,
    main_foliage_ready: bool,
    /// Up to `MAX_SOLID_TREES` (`10`) near-camera solid procedural tree trunk bounds
    /// (`[x0, y0, z0, x1, y1, z1]`) populated by the most recent main-camera foliage update,
    /// consumed by `NativeSceneAdapter::sync_terrain_solid_trees` (`src/terrain/terrain.cpp:932-941`).
    pub last_solid_trees: Vec<[f32; 6]>,
    /// Foliage density factor (`0.0..=1.0`) mapped into `openkor_terrain::detail_levels` (retail `dtl`).
    pub foliage_detail: f32,
}

pub(super) fn alloc_terrain_tile() -> Box<[TerrainCell; TILE_CELLS]> {
    vec![TerrainCell::default(); TILE_CELLS]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!("exact TILE_CELLS length"))
}

fn alloc_raw_u16_tile() -> Box<[u16; TILE_CELLS]> {
    vec![0u16; TILE_CELLS]
        .into_boxed_slice()
        .try_into()
        .unwrap_or_else(|_| unreachable!("exact TILE_CELLS length"))
}

impl TerrainRenderer {
    /// Loads `ENV/terrain0.raw`, `ENV/terrain1.raw`, and `ENV/terrain2.raw` (`257x257` LE `u16`)
    /// through `Vfs` and synthesizes deterministic tile normals and foliage noise tables.
    pub fn load_from_vfs(vfs: &dyn Vfs, dir: &str) -> Result<Self, RenderError> {
        let mut tiles = [
            alloc_terrain_tile(),
            alloc_terrain_tile(),
            alloc_terrain_tile(),
        ];
        let mut raw_u16 = alloc_raw_u16_tile();
        for (i, tile) in tiles.iter_mut().enumerate() {
            let path = if dir.is_empty() {
                format!("terrain{i}.raw")
            } else {
                format!("{}/terrain{i}.raw", dir.trim_end_matches(['/', '\\']))
            };
            let bytes = vfs
                .read(&path)
                .map_err(|e| RenderError::ResourceUnavailable(format!("read {path}: {e}")))?;
            let needed = TILE_CELLS * 2;
            if bytes.len() < needed {
                return Err(RenderError::InvalidInput(format!(
                    "{path} truncated: {} < {needed}",
                    bytes.len()
                )));
            }
            for (dst, &chunk) in raw_u16.iter_mut().zip(bytes[..needed].as_chunks::<2>().0) {
                *dst = u16::from_le_bytes(chunk);
            }
            decode_tile_heights(&raw_u16, tile);
        }
        Ok(Self::from_decoded_tiles(tiles, TERRAIN_GRID_BOUNDS))
    }

    /// Constructs a [`TerrainRenderer`] from pre-decoded height tiles (used by unit & golden tests).
    #[must_use]
    pub fn from_decoded_tiles(
        mut tiles: [Box<[TerrainCell; TILE_CELLS]>; 3],
        bounds: GridBounds,
    ) -> Self {
        let mut rng = DetRng::new(0x1234_5678);
        {
            let [t0, t1, t2] = &mut tiles;
            let mut refs: [&mut [TerrainCell; TILE_CELLS]; 3] = [t0, t1, t2];
            compute_tile_normals(&mut refs, || rng.next_i32());
        }
        let mut noise = NoiseTables::new();
        noise.reseed(|| rng.next_i32());
        Self {
            tiles,
            bounds,
            noise,
            gpu_slab: None,
            low_index_range: (0, 0),
            high_index_range: (0, 0),
            scratch_decal_lists: core::array::from_fn(|_| Vec::new()),
            scratch_shadow_decal_lists: core::array::from_fn(|_| Vec::new()),
            scratch_shadow_foliage_gpu: core::array::from_fn(|_| Vec::new()),
            scratch_shadow_foliage_tex: [None; DECAL_LIST_COUNT],
            scratch_decal_gpu: Vec::new(),
            main_foliage_ready: false,
            last_solid_trees: Vec::with_capacity(16),
            foliage_detail: 0.75,
        }
    }

    /// Builds compacted `(verts_low, idx_low, verts_high, idx_high)` for the full `192 × 192`
    /// step-4 checkerboard plateau matching `openkor_terrain::sample_height`.
    pub(super) fn build_compacted_plateau_meshes(
        &self,
    ) -> (Vec<Vertex3D>, Vec<u32>, Vec<Vertex3D>, Vec<u32>) {
        const STEP: u32 = 4;
        const QUADS: usize = 768 / STEP as usize;
        const STRIDE: usize = QUADS + 1;
        let vert_count = STRIDE * STRIDE;

        let mut verts_low = Vec::with_capacity(vert_count);
        let mut verts_high = Vec::with_capacity(vert_count);
        let mut idx_low = Vec::with_capacity(QUADS * QUADS * 3);
        let mut idx_high = Vec::with_capacity(QUADS * QUADS * 3);
        let mut heights = Vec::with_capacity(vert_count);

        let sample_cell = |tiles: &[Box<[TerrainCell; TILE_CELLS]>; 3], gx: u32, gy: u32| {
            let loc = tile_location(gx, gy);
            tiles[loc.tile_index][loc.cell_offset]
        };

        for iy in 0..=QUADS {
            let gy = (iy as u32) * STEP;
            let wy = self.bounds.origin_y + (gy as f32) * self.bounds.scale_y;
            for ix in 0..=QUADS {
                let gx = (ix as u32) * STEP;
                let wx = self.bounds.origin_x + (gx as f32) * self.bounds.scale_x;
                let cell = sample_cell(&self.tiles, gx, gy);
                let [u0, v0, u1, v1] = dirty_vertex_uvs(gx, gy, 0.0, 0.0);
                heights.push(cell.height);
                verts_low.push(Vertex3D::new(
                    [wx, wy, cell.height],
                    cell.normal,
                    [255, 255, 255, 255],
                    [u1, v1],
                    [u1, v1],
                ));
                verts_high.push(Vertex3D::new(
                    [wx, wy, cell.height],
                    cell.normal,
                    [255, 255, 255, 255],
                    [u0, v0],
                    [u1, v1],
                ));
            }
        }

        for iy in 0..QUADS {
            let gy = (iy as u32) * STEP;
            for ix in 0..QUADS {
                let gx = (ix as u32) * STEP;
                let v00 = (iy * STRIDE + ix) as u32;
                let v10 = (iy * STRIDE + ix + 1) as u32;
                let v01 = ((iy + 1) * STRIDE + ix) as u32;
                let v11 = ((iy + 1) * STRIDE + ix + 1) as u32;
                let tris = if ((gx ^ gy) & STEP) != 0 {
                    [[v00, v10, v01], [v10, v11, v01]]
                } else {
                    [[v00, v10, v11], [v00, v11, v01]]
                };
                for tri in tris {
                    let all_low = heights[tri[0] as usize] < TERRAIN_SPLIT_HEIGHT
                        && heights[tri[1] as usize] < TERRAIN_SPLIT_HEIGHT
                        && heights[tri[2] as usize] < TERRAIN_SPLIT_HEIGHT;
                    if all_low {
                        idx_low.extend_from_slice(&tri);
                    } else {
                        idx_high.extend_from_slice(&tri);
                    }
                }
            }
        }

        let compact = |verts: &mut Vec<Vertex3D>, indices: &mut [u32]| {
            let mut remap = vec![u32::MAX; verts.len()];
            let mut dense = Vec::with_capacity(verts.len() / 2);
            for idx in indices.iter_mut() {
                let old = *idx as usize;
                let mapped = remap[old];
                if mapped == u32::MAX {
                    let next = dense.len() as u32;
                    remap[old] = next;
                    dense.push(verts[old]);
                    *idx = next;
                } else {
                    *idx = mapped;
                }
            }
            *verts = dense;
        };
        compact(&mut verts_low, &mut idx_low);
        compact(&mut verts_high, &mut idx_high);
        (verts_low, idx_low, verts_high, idx_high)
    }

    /// Releases any GPU-resident terrain slab buffer so subsequent renders cleanly re-upload
    /// the plateau mesh.
    pub fn clear_gpu_assets(&mut self, engine: &mut RenderEngine) {
        if let Some(slab) = self.gpu_slab.take() {
            engine.destroy_static_buffer(slab);
        }
        self.low_index_range = (0, 0);
        self.high_index_range = (0, 0);
        self.main_foliage_ready = false;
    }

    /// Uploads the static `192 × 192` plateau heightfield slab to the GPU once (idempotent).
    pub fn ensure_gpu_slab(&mut self, engine: &mut RenderEngine) -> Result<(), RenderError> {
        if self.gpu_slab.is_some() {
            return Ok(());
        }
        // Retail `TGridMesh` (`src/terrain/terrain.cpp:1160-1225`, `openkor-terrain/src/heightfield.rs`)
        // caps subdivision at `deepest_level = 12` (`step = 4` cells = `15.625 m`) with checkerboard
        // diagonals `((gx ^ gy) & 4) != 0`. The full `192 × 192` plateau (`193 × 193 = 37,249` verts)
        // fits in `u16` indices, is built once (zero vertex popping/redrawing as the camera moves),
        // spans the full `3000 × 3000 m` Almazny plateau out to `far_z`, and matches physics
        // `sample_height` and `place_plants` foliage heights identically.
        let (verts_low, idx_low, verts_high, idx_high) = self.build_compacted_plateau_meshes();
        let low_v_len = verts_low.len();
        let low_i_len = idx_low.len() as u32;
        let high_i_len = idx_high.len() as u32;
        let mut combined_verts = Vec::with_capacity(low_v_len + verts_high.len());
        combined_verts.extend_from_slice(&verts_low);
        combined_verts.extend_from_slice(&verts_high);
        let mut combined_idx = Vec::with_capacity(idx_low.len() + idx_high.len());
        combined_idx.extend_from_slice(&idx_low);
        let high_base = low_v_len as u32;
        for &hi in &idx_high {
            combined_idx.push(high_base + hi);
        }
        if !combined_verts.is_empty() && !combined_idx.is_empty() {
            let slab = engine.upload_static_buffer(&combined_verts, &combined_idx)?;
            self.gpu_slab = Some(slab);
            self.low_index_range = (0, low_i_len);
            self.high_index_range = (low_i_len, high_i_len);
        }
        Ok(())
    }

    fn build_place_plants_config(
        &self,
        cam_pos: Vec3,
        cam_yaw1: f32,
        cam_yaw2: f32,
    ) -> PlacePlantsConfig {
        let dl = openkor_terrain::detail_levels(self.foliage_detail.clamp(0.0, 1.0), 1.0);
        PlacePlantsConfig {
            cam_x: cam_pos.x,
            cam_y: cam_pos.y,
            cam_yaw1,
            cam_yaw2,
            // `openkor_terrain::view::in_view` expects the plateau CENTER (`[origin - size/2 .. origin + size/2 - 60]`).
            view_origin: [
                (self.bounds.origin_x + self.bounds.max_x) * 0.5,
                (self.bounds.origin_y + self.bounds.max_y) * 0.5,
            ],
            view_size: [
                self.bounds.max_x - self.bounds.origin_x,
                self.bounds.max_y - self.bounds.origin_y,
            ],
            grass_nx: dl.grass_nx,
            grass_ny: dl.grass_ny,
            grass_step_x: if dl.grass_nx > 0 {
                dl.grass_step_x
            } else {
                16.0
            },
            grass_step_y: if dl.grass_ny > 0 {
                dl.grass_step_y
            } else {
                16.0
            },
            tree_nx: dl.tree_nx,
            tree_ny: dl.tree_ny,
            tree_step_x: if dl.tree_nx > 0 { dl.tree_step_x } else { 45.0 },
            tree_step_y: if dl.tree_ny > 0 { dl.tree_step_y } else { 45.0 },
            tree_min_height: 467.0,
            tree_high_height: 497.0,
        }
    }

    /// Updates `scratch_decal_lists` strictly once per frame from the main camera pose, updating
    /// `last_solid_trees` only when `update_solid_trees == true` (honoring warmup guards).
    pub fn update_main_camera_foliage(
        &mut self,
        cam_pos: Vec3,
        cam_yaw: f32,
        fog_ambient: [f64; 3],
        update_solid_trees: bool,
    ) {
        for list in &mut self.scratch_decal_lists {
            list.clear();
        }
        let refs: [&[TerrainCell; TILE_CELLS]; 3] =
            [&self.tiles[0], &self.tiles[1], &self.tiles[2]];
        let cfg = self.build_place_plants_config(cam_pos, cam_yaw, cam_yaw);
        let day_shade = ((fog_ambient[0] + fog_ambient[1] + fog_ambient[2]) / 3.0).clamp(0.22, 1.0);
        let mut solid_trees = [SolidTree::default(); 16];
        let solid_out: &mut [SolidTree] = if update_solid_trees {
            &mut solid_trees
        } else {
            &mut []
        };
        let solid_count = place_plants_nearest(
            &self.noise,
            &refs,
            &self.bounds,
            &cfg,
            || day_shade,
            |list_idx, v| {
                if let Some(list) = self.scratch_decal_lists.get_mut(list_idx) {
                    list.push(v);
                }
            },
            solid_out,
        );
        if update_solid_trees {
            self.last_solid_trees.clear();
            for st in solid_trees.iter().take(solid_count) {
                self.last_solid_trees.push(st.bounds);
            }
        }
        self.main_foliage_ready = true;
    }

    /// Prepares light-aligned `ENV/aa` foliage shadow geometry and cutout textures once per frame
    /// (before the CSM cascade loop) so `place_plants_nearest`, material resolution, and vertex
    /// conversion are not repeated per cascade. Never mutates `last_solid_trees`.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_shadow_foliage(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        terrain_cluster: ClusterId,
        main_cam_pos: Vec3,
        main_cam_yaw: f32,
        light_yaw: f32,
        vfs: Option<&dyn Vfs>,
    ) {
        for list in &mut self.scratch_shadow_decal_lists {
            list.clear();
        }
        for gpu_list in &mut self.scratch_shadow_foliage_gpu {
            gpu_list.clear();
        }
        self.scratch_shadow_foliage_tex = [None; DECAL_LIST_COUNT];

        let refs: [&[TerrainCell; TILE_CELLS]; 3] =
            [&self.tiles[0], &self.tiles[1], &self.tiles[2]];
        let cfg = self.build_place_plants_config(main_cam_pos, main_cam_yaw, light_yaw);
        // Strictly pass `&mut []` so shadow rendering NEVER mutates `last_solid_trees`.
        let _ = place_plants_nearest(
            &self.noise,
            &refs,
            &self.bounds,
            &cfg,
            || 1.0,
            |list_idx, v| {
                if let Some(list) = self.scratch_shadow_decal_lists.get_mut(list_idx) {
                    list.push(v);
                }
            },
            &mut [],
        );

        for (list_idx, mat_name) in TERRAIN_FOLIAGE_MATERIALS.iter().enumerate() {
            let list = &self.scratch_shadow_decal_lists[list_idx];
            if list.len() < 3 {
                continue;
            }
            self.scratch_shadow_foliage_tex[list_idx] =
                find_material_idx(graph, terrain_cluster, mat_name).and_then(|midx| {
                    let materials = graph.cluster(terrain_cluster)?.materials.as_slice();
                    let pal = assets.palette_for_cluster(terrain_cluster);
                    let cm = openkor_scene::compile_material_state(
                        materials,
                        midx,
                        false,
                        0,
                        255,
                        false,
                        false,
                        None,
                        &pal,
                        openkor_scene::MaterialCaps::default(),
                        |tidx| assets.tex_meta(terrain_cluster, tidx),
                    )?;
                    match cm.stages[0].source {
                        openkor_scene::StageTextureSource::ClusterTexture {
                            tex_idx,
                            color_key,
                        } => assets
                            .get_or_upload_texture(engine, terrain_cluster, tex_idx, color_key, vfs)
                            .ok()
                            .filter(|id| id.is_valid()),
                        _ => None,
                    }
                });
            let dst = &mut self.scratch_shadow_foliage_gpu[list_idx];
            dst.reserve(list.len());
            for dv in list {
                dst.push(Vertex3D::from_d3d_argb(
                    dv.pos,
                    [0.0, 0.0, 1.0],
                    dv.color,
                    [dv.u, dv.v],
                    [dv.u, dv.v],
                ));
            }
        }
    }

    /// Submits the contiguous static plateau heightfield (`ter000`+`ter100` merged into a single
    /// depth draw call) and the prebuilt light-aligned foliage shadow lists prepared by
    /// [`Self::prepare_shadow_foliage`] into the active CSM shadow cascade.
    pub fn render_shadow_casters_prepared(
        &mut self,
        engine: &mut RenderEngine,
        draw_foliage: bool,
    ) -> Result<usize, RenderError> {
        self.ensure_gpu_slab(engine)?;
        let mut tris_drawn = 0usize;

        if let Some(slab) = self.gpu_slab {
            // `low_index_range` (`0..low_len`) and `high_index_range` (`low_len..low_len+high_len`)
            // are strictly contiguous in `self.gpu_slab` and share the identical depth-only state.
            let total_indices = self.low_index_range.1 + self.high_index_range.1;
            if total_indices > 0 {
                let terrain_desc = ShadowDrawDesc {
                    cull_mode: CullMode::Cw,
                    ..ShadowDrawDesc::default()
                };
                engine.draw_shadow_3d_static(&terrain_desc, slab, 0, total_indices)?;
                tris_drawn += (total_indices as usize) / 3;
            }
        }

        if draw_foliage {
            for list_idx in 0..DECAL_LIST_COUNT {
                let verts = &self.scratch_shadow_foliage_gpu[list_idx];
                if verts.len() < 3 {
                    continue;
                }
                let desc = ShadowDrawDesc {
                    cull_mode: CullMode::None,
                    cutout_texture: self.scratch_shadow_foliage_tex[list_idx],
                    address_u: TexAddress::Clamp,
                    address_v: TexAddress::Clamp,
                    ..ShadowDrawDesc::default()
                };
                engine.draw_shadow_3d(&desc, verts, None);
                tris_drawn += verts.len() / 3;
            }
        }

        Ok(tris_drawn)
    }

    /// Convenience one-shot shadow submission: prepares light-aligned `ENV/aa` foliage and submits
    /// terrain + foliage shadow casters into the active CSM cascade without mutating
    /// `last_solid_trees` or main-camera `scratch_decal_lists`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_shadow_casters(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        terrain_cluster: ClusterId,
        main_cam_pos: Vec3,
        main_cam_yaw: f32,
        light_yaw: f32,
        draw_foliage: bool,
        vfs: Option<&dyn Vfs>,
    ) -> Result<usize, RenderError> {
        if draw_foliage {
            self.prepare_shadow_foliage(
                engine,
                assets,
                graph,
                terrain_cluster,
                main_cam_pos,
                main_cam_yaw,
                light_yaw,
                vfs,
            );
        }
        self.render_shadow_casters_prepared(engine, draw_foliage)
    }

    /// Renders ONLY the opaque plateau heightfield (`ter000` + `ter100`) without procedural
    /// `Argb4444` blended foliage, suitable for Pass 3 Prepass and Pass 5 Opaque.
    #[allow(clippy::too_many_arguments)]
    pub fn render_terrain_opaque_only(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        terrain_cluster: ClusterId,
        ctx: &WorldEmitterCamera<'_>,
        vfs: Option<&dyn Vfs>,
    ) -> Result<usize, RenderError> {
        self.ensure_gpu_slab(engine)?;
        let root_view = PortalViewState::from_camera(ctx.camera);
        let dev_vp = root_view.to_device_viewport(&root_view, ctx.params.win_rect);
        let (view_4x4, _) = build_d3d_camera_matrices(
            &ctx.camera.view_mat,
            &ctx.camera.proj_mat,
            ctx.camera.near_z,
            None,
        );
        let pal = assets.palette_for_cluster(terrain_cluster);
        let fog_amb = compile_fog_ambient(&ctx.fog_scope, &pal);
        let cull = if root_view.mirror_parity {
            CullMode::Ccw
        } else {
            CullMode::Cw
        };

        let sphere = BoundingSphere::new(ctx.camera_world_pos, 1500.0);
        let lights = rank_lights_for_sphere(
            ctx.global_lights,
            sphere,
            ctx.camera_world_pos,
            ctx.camera.far_z,
        );
        let mut tris_drawn = 0usize;

        if let Some(slab) = self.gpu_slab {
            if self.low_index_range.1 > 0 {
                let st = build_named_material_draw_state(
                    engine,
                    assets,
                    graph,
                    terrain_cluster,
                    "ter000",
                    true,
                    [0.72, 0.68, 0.54, 1.0],
                    cull,
                    &dev_vp,
                    view_4x4,
                    &fog_amb,
                    &lights,
                    &ctx.params,
                    vfs,
                );
                engine.draw_3d_static(&st, slab, self.low_index_range.0, self.low_index_range.1)?;
                tris_drawn += (self.low_index_range.1 as usize) / 3;
            }
            if self.high_index_range.1 > 0 {
                let st = build_named_material_draw_state(
                    engine,
                    assets,
                    graph,
                    terrain_cluster,
                    "ter100",
                    true,
                    [0.42, 0.48, 0.36, 1.0],
                    cull,
                    &dev_vp,
                    view_4x4,
                    &fog_amb,
                    &lights,
                    &ctx.params,
                    vfs,
                );
                engine.draw_3d_static(
                    &st,
                    slab,
                    self.high_index_range.0,
                    self.high_index_range.1,
                )?;
                tris_drawn += (self.high_index_range.1 as usize) / 3;
            }
        }

        Ok(tris_drawn)
    }

    /// Renders ONLY procedural `Argb4444` blended foliage (`kust`/`tree23`/`tree45`/`aa2`/`aa3`)
    /// without mutating `last_solid_trees`, suitable for the end of `1×` Pass 5 or start of
    /// `msaa > 1` Pass 7 (`PostSsr1x`) so blended foliage never causes sky halos.
    #[allow(clippy::too_many_arguments)]
    pub fn render_foliage_only(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        terrain_cluster: ClusterId,
        ctx: &WorldEmitterCamera<'_>,
        use_cached_main_foliage: bool,
        vfs: Option<&dyn Vfs>,
    ) -> Result<usize, RenderError> {
        let root_view = PortalViewState::from_camera(ctx.camera);
        let dev_vp = root_view.to_device_viewport(&root_view, ctx.params.win_rect);
        let (view_4x4, _) = build_d3d_camera_matrices(
            &ctx.camera.view_mat,
            &ctx.camera.proj_mat,
            ctx.camera.near_z,
            None,
        );
        let pal = assets.palette_for_cluster(terrain_cluster);
        let fog_amb = compile_fog_ambient(&ctx.fog_scope, &pal);

        let use_main_cache = use_cached_main_foliage && self.main_foliage_ready;
        if !use_main_cache {
            for list in &mut self.scratch_shadow_decal_lists {
                list.clear();
            }
            let refs: [&[TerrainCell; TILE_CELLS]; 3] =
                [&self.tiles[0], &self.tiles[1], &self.tiles[2]];
            let cfg = self.build_place_plants_config(
                ctx.camera_world_pos,
                ctx.camera_yaw,
                ctx.camera_yaw,
            );
            let day_shade =
                ((ctx.fog_scope.ambient[0] + ctx.fog_scope.ambient[1] + ctx.fog_scope.ambient[2])
                    / 3.0)
                    .clamp(0.22, 1.0);
            let _ = place_plants_nearest(
                &self.noise,
                &refs,
                &self.bounds,
                &cfg,
                || day_shade,
                |list_idx, v| {
                    if let Some(list) = self.scratch_shadow_decal_lists.get_mut(list_idx) {
                        list.push(v);
                    }
                },
                &mut [],
            );
        }

        let mut tris_drawn = 0usize;
        for (list_idx, mat_name) in TERRAIN_FOLIAGE_MATERIALS.iter().enumerate() {
            let list = if use_main_cache {
                &self.scratch_decal_lists[list_idx]
            } else {
                &self.scratch_shadow_decal_lists[list_idx]
            };
            if list.len() < 3 {
                continue;
            }
            self.scratch_decal_gpu.clear();
            self.scratch_decal_gpu.reserve(list.len());
            for dv in list {
                self.scratch_decal_gpu.push(Vertex3D::from_d3d_argb(
                    dv.pos,
                    [0.0, 0.0, 1.0],
                    dv.color,
                    [dv.u, dv.v],
                    [dv.u, dv.v],
                ));
            }
            let st = build_named_material_draw_state(
                engine,
                assets,
                graph,
                terrain_cluster,
                mat_name,
                false,
                [0.24, 0.45, 0.20, 1.0],
                CullMode::None,
                &dev_vp,
                view_4x4,
                &fog_amb,
                &[],
                &ctx.params,
                vfs,
            );
            engine.draw_3d(&st, &self.scratch_decal_gpu, None)?;
            tris_drawn += self.scratch_decal_gpu.len() / 3;
        }
        Ok(tris_drawn)
    }

    /// Renders terrain and foliage without mutating `last_solid_trees`.
    ///
    /// When `use_cached_main_foliage` is `true` and [`Self::update_main_camera_foliage`] has run
    /// for this frame, reuses the cached main-camera `scratch_decal_lists` directly; otherwise
    /// (e.g. rear-view mirror views) populates `scratch_shadow_decal_lists` with `out_solid_trees: &mut []`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_terrain_and_foliage(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        terrain_cluster: ClusterId,
        ctx: &WorldEmitterCamera<'_>,
        draw_foliage: bool,
        use_cached_main_foliage: bool,
        vfs: Option<&dyn Vfs>,
    ) -> Result<usize, RenderError> {
        let mut tris_drawn =
            self.render_terrain_opaque_only(engine, assets, graph, terrain_cluster, ctx, vfs)?;
        if draw_foliage {
            tris_drawn += self.render_foliage_only(
                engine,
                assets,
                graph,
                terrain_cluster,
                ctx,
                use_cached_main_foliage,
                vfs,
            )?;
        }
        Ok(tris_drawn)
    }

    /// Returns `true` when the plateau heightfield slab is uploaded on the GPU.
    #[must_use]
    pub const fn has_gpu_slab(&self) -> bool {
        self.gpu_slab.is_some()
    }

    /// Samples terrain height at world `(x, y)` via `openkor_terrain::sample_height`.
    #[must_use]
    pub fn height_at(&self, x: f32, y: f32) -> f32 {
        let refs: [&[TerrainCell; TILE_CELLS]; 3] =
            [&self.tiles[0], &self.tiles[1], &self.tiles[2]];
        sample_height(&refs, &self.bounds, x, y) as f32
    }

    /// Renders the camera-centered terrain patch (`ter000` `< 459.4` with `uv1`, `ter100` `>= 459.4`
    /// with `uv0`) and procedural foliage decals (`kust`, `tree23`, `tree45`, `aa2`, `aa3`).
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        terrain_cluster: ClusterId,
        ctx: &WorldEmitterCamera<'_>,
        draw_foliage: bool,
        vfs: Option<&dyn Vfs>,
    ) -> Result<usize, RenderError> {
        let root_view = PortalViewState::from_camera(ctx.camera);
        if draw_foliage && !root_view.mirror_parity {
            self.update_main_camera_foliage(
                ctx.camera_world_pos,
                ctx.camera_yaw,
                ctx.fog_scope.ambient,
                true,
            );
            self.render_terrain_and_foliage(
                engine,
                assets,
                graph,
                terrain_cluster,
                ctx,
                true,
                true,
                vfs,
            )
        } else {
            self.render_terrain_and_foliage(
                engine,
                assets,
                graph,
                terrain_cluster,
                ctx,
                draw_foliage,
                false,
                vfs,
            )
        }
    }
}
