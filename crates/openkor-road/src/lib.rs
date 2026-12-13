#![forbid(unsafe_code)]

//! Pure-Rust headless road graph, geometry, CRC32, smoothing filters,
//! Knuth subtractive RNG, and Dijkstra route search for Hard Truck 2.

pub mod crc32;
pub mod curve;
pub mod filters;
pub mod geometry;
pub mod graph;
pub mod network;
pub mod poly;
pub mod rng;
pub mod route;

pub(crate) use openkor_math::{
    eq_or_unordered, ge_or_unordered, gt_or_unordered, le_or_unordered, lt_or_unordered,
};

pub use crc32::{CRC32_POLY, CRC32_TABLE, crc32_finalize, crc32_reader, crc32_table, crc32_update};
pub use curve::{
    CURVE_SAMPLE_STEP, RoadCurve, bounded_step, path_step_index, points_bounding_sphere,
    points_distance, points_length, points_reverse, polyline_advance, polyline_lerp,
    polyline_nearest, polyline_segment, road_nearest_on, road_nearest_sphere_culled,
};
pub use filters::{Filter1, Filter2};
pub use geometry::{DBox, DMatrix, DVec3};
pub use graph::{
    EdgeEndpoints, EdgeLengthEntry, PositionId, Rec40, RoadDiag, common_node, edge_end, edge_start,
    end_of, is_valid_node, is_valid_road, pick_random_edge, road_between, stable_sort_f64_desc,
    stable_sort_rec40, start_of,
};
pub use network::{
    AdvanceLines, AdvanceSendEvent, NEAREST_NODE_INIT_BEST, RoadEdgeGeom, RoadNetwork,
    RoadNodeGeom, RoadObjectGeom, RoadObjectShape, RoadParameters, RoadParametersKind, RoomGeom,
    SpatialDiag, orientation_from, orientation_to_f32,
};
pub use poly::{
    BLine, MAX_POLY_COEFFS, PI_RETAIL, Poly, VecPoly, bline_from_points, spline_pieces,
};
pub use rng::{DEFAULT_SEED, SubtractiveRng};
pub use route::{
    DEFAULT_NODE_SNAP_EPSILON, FindRouteResult, Hop, NO_ROUTE_COST, PositionRouteHost,
    ROUTE_UNKNOWN, ROUTE_UNREACHABLE, RoadError, RoadGraph, RoadGraphHost, find_position_route,
    find_route, format_edge_line, format_hops, mark_unknown, min_turn_cos, node_cost,
    node_cost_best, orient_hops, position_cost, position_cost_best, route_cost, route_waypoints,
    store_route,
};
