#![forbid(unsafe_code)]
//! Pure-Rust headless terrain tile addressing, lookup tables, DirectX error
//! formatting, ROAM geometry/priority/frame math, heightfield sampling, view
//! planning, ground collision, gradient noise, and procedural foliage for `OpenKOR`.

pub mod collision;
pub mod config;
pub mod foliage;
pub mod heightfield;
pub mod noise;
pub mod priority;
pub mod tables;
pub mod tile;
pub mod view;

pub use collision::{SweepHit, ground_sweep_sphere, segment_hits};
pub use config::{GridBuildParams, TerrainGridConfig, view_move_cos_limit_45};
pub use foliage::{
    DECAL_LIST_COUNT, DecalVertex, MAX_SOLID_TREES, PlacePlantsConfig, PlantQuads, SolidTree,
    build_plant_vertices, place_plants, place_plants_nearest,
};
pub use heightfield::{
    GridBounds, TerrainCell, compute_tile_normals, decode_tile_height, decode_tile_heights,
    sample_height, sample_normal,
};
pub use noise::{Lattice2Sample, LatticeSample, NOISE_BASE_LEN, NOISE_TABLE_LEN, NoiseTables};
pub use priority::{
    CameraView, RefNode, RefineAction, cell_height_error, cell_node_priority, circle_outside,
    dirty_vertex_uvs, edge_node_priority, edge_pair_priority, grid_coord_midpoint, is_fine_depth,
    normalize_direction_raw, point_in_wedge, refine50_step, split_node_priority,
    tgrid_cell_node_priority, triangle_bounding_circle, triangle_bounding_circle_rounded_a,
    work_edge_refresh_priority,
};
pub use tables::{
    DEG_PER_RAD_RETAIL, DEG_TO_RAD_FACTOR, DX_ERROR_NAMES, PI_RETAIL, TWO_PI_RETAIL,
    WATER_BLEND_HEIGHT, dx_error_copy_len, dx_error_name, fill_cos_table, fill_linear_table,
    fill_sin_table,
};
pub use tile::{TILE_CELLS, TILE_DIM, TileLocation, cell_offset, select_tile, tile_location};
pub use view::{
    DetailLevels, FollowCameraResult, ViewMovePlan, detail_levels, follow_camera,
    grid_node_midpoint, in_view, make_vertex_node, plan_view_move, plan_view_place,
    triangle_below_water, view_edges,
};
