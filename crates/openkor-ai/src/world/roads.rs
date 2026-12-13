//! Retail `.way` road-network loader, B-spline/polyline assembly, iterative
//! post-order DFS edge construction (`Ai_BuildEdgesFrom`), and first-wins name
//! maps (`Ai_LoadRoads`, `Anchors_AttachNodes`, `AI_Renumber`, `Ai_BuildNameMaps`,
//! `Road_NameEdges`).

use std::collections::BTreeMap;
use std::io::Cursor;

use openkor_math::{DVec3, safe_sqrt};
use openkor_road::crc32::crc32_reader;
use openkor_road::{
    RoadCurve, RoadEdgeGeom, RoadNetwork, RoadNodeGeom, RoadObjectGeom, RoadObjectShape, RoomGeom,
    bline_from_points, spline_pieces,
};
use openkor_script::{WayError, ascii_cmp_nocase, parse_way_bytes};
use openkor_vfs::{Vfs, VfsError, normalize_separators, wildcard_match_nocase};

use crate::host::{AiDiagnostic, AiHost};
use crate::lt_or_unordered;
use crate::world::types::{ModuleRecord, NodeMeta};

/// Anchor welding and `Road_NodeAt` distance threshold (`0.1` meters).
pub const ANCHOR_WELD_EPSILON: f64 = 0.1;

/// Minimum polyline segment length before vertex deduplication (`1e-10`).
const MIN_POLYLINE_STEP: f64 = 1e-10;

/// Maximum polyline segment length before emitting retail line-1771 diagnostic (`10000.0`).
const MAX_POLYLINE_STEP: f64 = 10000.0;

/// Typed error returned while reading or parsing `.way` road assets.
#[derive(Debug)]
pub enum RoadLoadError {
    Vfs(VfsError),
    Way { file: String, err: WayError },
}

impl core::fmt::Display for RoadLoadError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Vfs(err) => write!(f, "VFS error loading roads: {err}"),
            Self::Way { file, err } => write!(f, "error parsing .way file '{file}': {err}"),
        }
    }
}

impl std::error::Error for RoadLoadError {}

impl From<VfsError> for RoadLoadError {
    fn from(value: VfsError) -> Self {
        Self::Vfs(value)
    }
}

/// Output of loading one or more `.way` files into an owned [`RoadNetwork`] + metadata.
#[derive(Debug, Default)]
pub struct LoadedRoads {
    pub road_net: RoadNetwork,
    pub node_meta: Vec<NodeMeta>,
    pub edge_names: Vec<String>,
    pub modules: Vec<ModuleRecord>,
    pub room_name_map: BTreeMap<String, usize>,
    pub node_name_map: BTreeMap<String, usize>,
    pub module_name_map: BTreeMap<String, usize>,
    pub way_crc: u32,
    pub way_count: u32,
}

#[derive(Debug, Clone, Copy)]
struct AnchorLink {
    obj_idx: usize,
    anchor_a: usize,
    anchor_b: usize,
}

#[derive(Debug)]
struct Anchor {
    pos: DVec3,
    room_id: usize,
    module_id: usize,
    links: Vec<AnchorLink>,
    road_node: Option<usize>,
    visited: bool,
}

struct PendingEdge {
    from_node: usize,
    to_node: usize,
    obj_indices: Vec<usize>,
}

struct DfsFrame {
    anchor_idx: usize,
    next_link_idx: usize,
    pending_edge: Option<PendingEdge>,
}

#[inline]
fn dist_yzx(a: DVec3, b: DVec3) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let dz = b.z - a.z;
    safe_sqrt((dy * dy + dz * dz) + dx * dx)
}

/// Joins a normalized VFS directory prefix and child filename with `/`, preserving root paths
/// such as `"/"`, `"//"`, and `"C:/"`.
pub(crate) fn join_vfs_path(dir: &str, name: &str) -> String {
    let norm = normalize_separators(dir);
    if norm.is_empty() || norm == "." {
        name.to_owned()
    } else if norm.ends_with('/') {
        format!("{norm}{name}")
    } else {
        format!("{norm}/{name}")
    }
}

/// Loads all `*.way` files in `world_dir` from `vfs`, sorted by ASCII case-insensitive filename.
pub fn load_roads_from_vfs(
    vfs: &dyn Vfs,
    world_dir: &str,
    unique_counter: &mut i32,
    host: &mut dyn AiHost,
) -> Result<LoadedRoads, RoadLoadError> {
    let norm_dir = normalize_separators(world_dir);
    let mut names: Vec<String> = vfs
        .list_dir(&norm_dir)?
        .into_iter()
        .filter(|e| !e.is_dir && wildcard_match_nocase("*.way", &e.name))
        .map(|e| e.name)
        .collect();
    names.sort_by(|a, b| ascii_cmp_nocase(a, b));

    let mut entries = Vec::with_capacity(names.len());
    for name in names {
        let full = join_vfs_path(&norm_dir, &name);
        let bytes = vfs.read(&full)?;
        entries.push((full, bytes));
    }
    load_roads_from_entries(&entries, unique_counter, host)
}

/// Loads road network geometry from an explicit sequence of `(filename, bytes)` `.way` entries.
///
/// Entries are processed in the caller-provided order (callers from VFS sort ASCII case-insensitively).
pub fn load_roads_from_entries(
    entries: &[(String, Vec<u8>)],
    unique_counter: &mut i32,
    host: &mut dyn AiHost,
) -> Result<LoadedRoads, RoadLoadError> {
    let mut loaded = LoadedRoads {
        way_crc: 0xFFFF_FFFF,
        way_count: 0,
        ..LoadedRoads::default()
    };

    let mut pending_objects: Vec<Option<RoadObjectGeom>> = Vec::new();
    let mut anchors: Vec<Anchor> = Vec::new();

    for (file_name, bytes) in entries {
        host.on_loading_step();
        let mut cursor = Cursor::new(bytes.as_slice());
        // Chained retail CRC32: crc32_reader finalizes (`!crc`) at EOF of each file,
        // and the resulting `way_crc` feeds directly into the next file.
        let _ = crc32_reader(&mut loaded.way_crc, &mut loaded.way_count, &mut cursor);

        let parsed = parse_way_bytes(bytes).map_err(|err| RoadLoadError::Way {
            file: file_name.clone(),
            err,
        })?;
        let module_name = parsed
            .way
            .map_names
            .first()
            .map(String::as_str)
            .unwrap_or("");

        for way_room in parsed.way.rooms {
            let room_idx = get_or_create_room(&mut loaded.road_net.rooms, &way_room.name);
            let module_idx = get_or_create_module(&mut loaded.modules, module_name);
            loaded.road_net.rooms[room_idx].module_name = Some(module_name.to_owned());

            for seg in way_room.segments {
                if seg.points.len() <= 1 {
                    host.on_diagnostic(AiDiagnostic::new(
                        563,
                        1,
                        1729,
                        "Empty or single-point road segment found",
                        &way_room.name,
                        "",
                    ));
                }

                let shape = if (seg.flags & 1) != 0 {
                    let curves = if seg.points.len() >= 4 {
                        let pts4 = [seg.points[0], seg.points[1], seg.points[2], seg.points[3]];
                        let bline = bline_from_points(pts4);
                        let pieces = spline_pieces(&bline.knots, &bline.points, bline.degree);
                        pieces.into_iter().map(RoadCurve::construct).collect()
                    } else {
                        Vec::new()
                    };
                    RoadObjectShape::from_curves(curves)
                } else {
                    let mut pts = seg.points;
                    dedup_and_validate_polyline(&mut pts, &way_room.name, host);
                    let shape = RoadObjectShape::from_polyline(pts);
                    if shape.segment_count() < 1 {
                        host.on_diagnostic(AiDiagnostic::new(
                            563,
                            1,
                            1789,
                            "Empty or single-point road segment found (1)",
                            &way_room.name,
                            "",
                        ));
                    }
                    shape
                };

                let mut obj = RoadObjectGeom::new(room_idx as i32, module_idx as i32, shape);
                obj.surface_kind = seg.i8 as u32;
                let d0_bits = seg.d0.to_bits();
                obj.param_a = d0_bits as u32;
                obj.param_b = (d0_bits >> 32) as u32;
                obj.width_range = if seg.widths.len() >= 2 {
                    [
                        f64::from_bits(
                            ((seg.widths[0][1] as u64) << 32) | u64::from(seg.widths[0][0]),
                        ),
                        f64::from_bits(
                            ((seg.widths[1][1] as u64) << 32) | u64::from(seg.widths[1][0]),
                        ),
                    ]
                } else {
                    [0.0, 0.0]
                };

                let sf = seg.flags;
                if (sf & 4) != 0 {
                    obj.flags |= 4;
                }
                if (sf & 8) != 0 {
                    obj.flags = (obj.flags & !4) | 8;
                }
                if (sf & 16) != 0 {
                    obj.flags |= 16;
                }
                if (sf & 32) != 0 {
                    obj.flags |= 32;
                }
                if (sf & 64) != 0 {
                    obj.flags |= 192;
                }

                loaded.modules[module_idx].total_len += obj.shape.total_len();

                if (sf & 1) == 0 && obj.shape.segment_count() < 1 {
                    host.on_diagnostic(AiDiagnostic::new(
                        563,
                        1,
                        1824,
                        "Empty or single-point road segment found (2)",
                        &way_room.name,
                        "",
                    ));
                }

                let seg_count = obj.shape.segment_count();
                let p0 = obj.shape.point_at(0.0, 0);
                let p1 = obj.shape.point_at(1.0, seg_count - 1);
                let obj_idx = pending_objects.len();
                pending_objects.push(Some(obj));

                let anchor_a = get_or_create_anchor(&mut anchors, p0, room_idx, module_idx);
                let anchor_b = get_or_create_anchor(&mut anchors, p1, room_idx, module_idx);
                let link = AnchorLink {
                    obj_idx,
                    anchor_a,
                    anchor_b,
                };
                anchors[anchor_a].links.push(link);
                anchors[anchor_b].links.push(link);
            }

            for nd in way_room.nodes {
                let existing = loaded.node_meta.iter().position(|m| m.name == nd.name);
                let idx = if let Some(idx) = existing {
                    host.on_diagnostic(AiDiagnostic::new(
                        0,
                        200,
                        1848,
                        "Duplicate node found",
                        &nd.name,
                        "",
                    ));
                    idx
                } else {
                    let mut flags = 0u32;
                    if (nd.val & 1) != 0 {
                        flags |= 8;
                    }
                    if (nd.val & 2) != 0 {
                        flags |= 64;
                    }
                    let idx = loaded.road_net.nodes.len();
                    loaded.road_net.nodes.push(RoadNodeGeom {
                        pos: nd.pos,
                        flags,
                        room_id: room_idx as i32,
                        module_id: module_idx as i32,
                        room_name: Some(way_room.name.clone()),
                        module_name: Some(module_name.to_owned()),
                        edges_out: Vec::new(),
                        edges_in: Vec::new(),
                    });
                    loaded.node_meta.push(NodeMeta {
                        name: nd.name.clone(),
                        ..NodeMeta::default()
                    });
                    idx
                };

                let node = &mut loaded.road_net.nodes[idx];
                node.pos = nd.pos;
                node.room_id = room_idx as i32;
                node.module_id = module_idx as i32;
                node.room_name = Some(way_room.name.clone());
                node.module_name = Some(module_name.to_owned());
                if nd.has_mat {
                    node.flags |= 128;
                    loaded.node_meta[idx].mat = nd.mat;
                    loaded.node_meta[idx].has_mat = true;
                }
            }
        }
    }

    attach_nodes_and_build_edges(
        &mut anchors,
        &mut pending_objects,
        &mut loaded,
        unique_counter,
        host,
    );

    loaded.road_net.finish_network();
    finalize_road_indices(&mut loaded);
    Ok(loaded)
}

/// Recomputes `AI_Renumber`, `Ai_BuildNameMaps`, `Road_NameEdges`, `Road_ResetCosts`,
/// and `Ai_CollectRoomEdges` on a loaded road set.
pub fn finalize_road_indices(loaded: &mut LoadedRoads) {
    for (i, edge) in loaded.road_net.edges.iter_mut().enumerate() {
        edge.id = i as i32;
    }
    for (i, module) in loaded.modules.iter_mut().enumerate() {
        module.index = i as i32;
    }
    build_name_maps(loaded);
    loaded.edge_names = loaded
        .road_net
        .edges
        .iter()
        .map(|e| format!("$$$_road_{}", e.id))
        .collect();
    loaded.road_net.reset_edge_costs();
    loaded.road_net.collect_room_edges();
}

/// Builds first-wins `BTreeMap` indices for rooms, nodes, and modules (`Ai_BuildNameMaps`).
pub fn build_name_maps(loaded: &mut LoadedRoads) {
    loaded.room_name_map.clear();
    for (i, room) in loaded.road_net.rooms.iter().enumerate() {
        if let Some(name) = room.name.as_deref() {
            loaded.room_name_map.entry(name.to_owned()).or_insert(i);
        }
    }
    loaded.node_name_map.clear();
    for (i, meta) in loaded.node_meta.iter().enumerate() {
        loaded.node_name_map.entry(meta.name.clone()).or_insert(i);
    }
    loaded.module_name_map.clear();
    for (i, module) in loaded.modules.iter().enumerate() {
        loaded
            .module_name_map
            .entry(module.name.clone())
            .or_insert(i);
    }
}

fn get_or_create_room(rooms: &mut Vec<RoomGeom>, name: &str) -> usize {
    if let Some(idx) = rooms.iter().position(|r| r.name.as_deref() == Some(name)) {
        return idx;
    }
    let idx = rooms.len();
    rooms.push(RoomGeom {
        name: Some(name.to_owned()),
        module_name: None,
        objects: Vec::new(),
        edges: Vec::new(),
    });
    idx
}

fn get_or_create_module(modules: &mut Vec<ModuleRecord>, name: &str) -> usize {
    if let Some(idx) = modules.iter().position(|m| m.name == name) {
        return idx;
    }
    let idx = modules.len();
    modules.push(ModuleRecord {
        name: name.to_owned(),
        index: idx as i32,
        total_len: 0.0,
    });
    idx
}

fn dedup_and_validate_polyline(pts: &mut Vec<DVec3>, room_name: &str, host: &mut dyn AiHost) {
    'restart: loop {
        for idx in 0..pts.len().saturating_sub(1) {
            let a = pts[idx];
            let b = pts[idx + 1];
            let len = dist_yzx(a, b);
            if len < MIN_POLYLINE_STEP {
                pts.remove(idx + 1);
                continue 'restart;
            }
            if len > MAX_POLYLINE_STEP {
                let text = format!("{idx} [{} {} {}] [{} {} {}]", a.x, a.y, a.z, b.x, b.y, b.z);
                host.on_diagnostic(AiDiagnostic::new(
                    563,
                    100,
                    1771,
                    "Erroneous Bline segment data found ",
                    room_name,
                    text,
                ));
            }
        }
        break;
    }
}

fn get_or_create_anchor(
    anchors: &mut Vec<Anchor>,
    pos: DVec3,
    room_id: usize,
    module_id: usize,
) -> usize {
    for (idx, a) in anchors.iter().enumerate() {
        if lt_or_unordered(dist_yzx(a.pos, pos), ANCHOR_WELD_EPSILON) {
            return idx;
        }
    }
    let idx = anchors.len();
    anchors.push(Anchor {
        pos,
        room_id,
        module_id,
        links: Vec::new(),
        road_node: None,
        visited: false,
    });
    idx
}

fn attach_nodes_and_build_edges(
    anchors: &mut [Anchor],
    pending_objects: &mut [Option<RoadObjectGeom>],
    loaded: &mut LoadedRoads,
    unique_counter: &mut i32,
    host: &mut dyn AiHost,
) {
    for anchor in anchors.iter_mut() {
        let mut node = loaded.road_net.node_at(anchor.pos).map(|id| id as usize);
        if node.is_none() && anchor.links.len() != 2 {
            let name = format!("$$$_anode_{}", *unique_counter);
            *unique_counter += 1;
            let idx = loaded.road_net.nodes.len();
            let room_name = loaded
                .road_net
                .rooms
                .get(anchor.room_id)
                .and_then(|r| r.name.clone());
            let module_name = loaded.modules.get(anchor.module_id).map(|m| m.name.clone());
            loaded.road_net.nodes.push(RoadNodeGeom {
                pos: anchor.pos,
                flags: 0,
                room_id: anchor.room_id as i32,
                module_id: anchor.module_id as i32,
                room_name,
                module_name,
                edges_out: Vec::new(),
                edges_in: Vec::new(),
            });
            loaded.node_meta.push(NodeMeta {
                name,
                ..NodeMeta::default()
            });
            node = Some(idx);
        }
        anchor.road_node = node;
    }

    // Retail Anchors_AttachNodes restarts scan from head after every Ai_BuildEdgesFrom call.
    let mut visited_count = 0u32;
    let mut i = 0usize;
    while i < anchors.len() {
        if !anchors[i].visited && anchors[i].road_node.is_some() {
            build_edges_from_iterative(
                i,
                anchors,
                pending_objects,
                &mut loaded.road_net,
                &mut visited_count,
                host,
            );
            i = 0;
        } else {
            i += 1;
        }
    }
}

fn commit_pending_edge(
    pending: PendingEdge,
    pending_objects: &mut [Option<RoadObjectGeom>],
    road_net: &mut RoadNetwork,
) {
    let edge_id = road_net.edges.len() as i32;
    let mut objects = Vec::with_capacity(pending.obj_indices.len());
    for obj_idx in pending.obj_indices {
        if let Some(obj) = pending_objects[obj_idx].take() {
            objects.push(obj);
        }
    }
    road_net.edges.push(RoadEdgeGeom {
        id: edge_id,
        flags: 0,
        from_node: pending.from_node as i32,
        to_node: pending.to_node as i32,
        length: 0.0,
        cumulative_length: 0.0,
        bounds: openkor_road::DBox::EMPTY,
        cached_cost: core::cell::Cell::new([[None; 2]; 2]),
        objects,
    });
    road_net.nodes[pending.from_node].edges_out.push(edge_id);
    road_net.nodes[pending.to_node].edges_in.push(edge_id);
}

/// Iterative post-order DFS matching recursive `Ai_BuildEdgesFrom` ,
/// producing identical edge IDs and incident edge lists without stack recursion risk.
fn build_edges_from_iterative(
    start_anchor: usize,
    anchors: &mut [Anchor],
    pending_objects: &mut [Option<RoadObjectGeom>],
    road_net: &mut RoadNetwork,
    visited_count: &mut u32,
    host: &mut dyn AiHost,
) {
    if anchors[start_anchor].visited {
        return;
    }
    if (*visited_count & 63) == 0 {
        host.on_loading_step();
    }
    *visited_count = visited_count.wrapping_add(1);
    anchors[start_anchor].visited = true;
    let mut stack = vec![DfsFrame {
        anchor_idx: start_anchor,
        next_link_idx: 0,
        pending_edge: None,
    }];

    while let Some(frame) = stack.last_mut() {
        if let Some(pending) = frame.pending_edge.take() {
            commit_pending_edge(pending, pending_objects, road_net);
        }

        let anchor_idx = frame.anchor_idx;
        let Some(junction) = anchors[anchor_idx].road_node else {
            stack.pop();
            continue;
        };

        let mut spawned_child: Option<usize> = None;
        while frame.next_link_idx < anchors[anchor_idx].links.len() {
            let link = anchors[anchor_idx].links[frame.next_link_idx];
            frame.next_link_idx += 1;

            let already_visited = pending_objects[link.obj_idx]
                .as_ref()
                .is_none_or(|o| (o.flags & 1) != 0);
            if already_visited {
                continue;
            }

            let mut l = link;
            let mut cur = anchor_idx;
            let mut obj_indices = Vec::new();
            let far_node = loop {
                if let Some(ro) = pending_objects[l.obj_idx].as_mut() {
                    if (ro.flags & 1) != 0 {
                        host.on_diagnostic(AiDiagnostic::new(
                            0,
                            100,
                            1413,
                            "Internal error",
                            "",
                            "",
                        ));
                    }
                    ro.flags |= 1;
                    if l.anchor_a == cur {
                        cur = l.anchor_b;
                    } else if l.anchor_b == cur {
                        cur = l.anchor_a;
                        ro.reverse();
                    } else {
                        host.on_diagnostic(AiDiagnostic::new(
                            0,
                            100,
                            1426,
                            "Internal error",
                            "",
                            "",
                        ));
                    }
                } else {
                    host.on_diagnostic(AiDiagnostic::new(0, 100, 1413, "Internal error", "", ""));
                    break junction;
                }
                obj_indices.push(l.obj_idx);

                if let Some(far_j) = anchors[cur].road_node {
                    break far_j;
                }

                // Intermediate degree-2 anchor: advance along the other incident link.
                let links = &anchors[cur].links;
                if links.len() < 2 {
                    host.on_diagnostic(AiDiagnostic::new(0, 100, 1446, "Internal error", "", ""));
                    break junction;
                }
                if l.obj_idx == links[0].obj_idx {
                    l = links[1];
                } else {
                    if links[0].obj_idx == links[1].obj_idx {
                        host.on_diagnostic(AiDiagnostic::new(
                            0,
                            100,
                            1446,
                            "Internal error",
                            "",
                            "",
                        ));
                    }
                    l = links[0];
                }
            };

            let pending = PendingEdge {
                from_node: junction,
                to_node: far_node,
                obj_indices,
            };

            if !anchors[cur].visited {
                if (*visited_count & 63) == 0 {
                    host.on_loading_step();
                }
                *visited_count = visited_count.wrapping_add(1);
                frame.pending_edge = Some(pending);
                anchors[cur].visited = true;
                spawned_child = Some(cur);
                break;
            }
            commit_pending_edge(pending, pending_objects, road_net);
        }

        if let Some(child_anchor) = spawned_child {
            stack.push(DfsFrame {
                anchor_idx: child_anchor,
                next_link_idx: 0,
                pending_edge: None,
            });
        } else {
            stack.pop();
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use openkor_formats::wire::LeWriter;
    use openkor_script::way::ChunkWriter;
    use openkor_vfs::MemoryVfs;

    use super::*;
    use crate::host::NullAiHost;

    fn write_cstr_chunk(cw: &mut ChunkWriter, tag: [u8; 4], s: &str) {
        let at = cw.begin_block(tag);
        cw.write_bytes(s.as_bytes());
        cw.write_bytes(&[0]);
        cw.end_block(at);
    }

    fn write_attr(cw: &mut ChunkWriter, d0: f64, i8_val: i32, flags: u32) {
        let mut w = LeWriter::with_capacity(16);
        w.write_u32(flags);
        w.write_f64(d0);
        w.write_i32(i8_val);
        let at = cw.begin_block(*b"ATTR");
        cw.write_bytes(w.as_slice());
        cw.end_block(at);
    }

    fn write_vdat(cw: &mut ChunkWriter, pts: &[DVec3]) {
        let mut w = LeWriter::with_capacity(4 + pts.len() * 24);
        w.write_u32(pts.len() as u32);
        for p in pts {
            w.write_f64(p.x);
            w.write_f64(p.y);
            w.write_f64(p.z);
        }
        let at = cw.begin_block(*b"VDAT");
        cw.write_bytes(w.as_slice());
        cw.end_block(at);
    }

    fn write_wdth(cw: &mut ChunkWriter, widths: &[f64]) {
        let mut w = LeWriter::with_capacity(widths.len() * 8);
        for &val in widths {
            w.write_f64(val);
        }
        let at = cw.begin_block(*b"WDTH");
        cw.write_bytes(w.as_slice());
        cw.end_block(at);
    }

    fn write_rnod(cw: &mut ChunkWriter, name: &str, pos: DVec3, flag: i32) {
        let at = cw.begin_block(*b"RNOD");
        write_cstr_chunk(cw, *b"NNAM", name);
        let p_at = cw.begin_block(*b"POSN");
        let mut pw = LeWriter::with_capacity(24);
        pw.write_f64(pos.x);
        pw.write_f64(pos.y);
        pw.write_f64(pos.z);
        cw.write_bytes(pw.as_slice());
        cw.end_block(p_at);
        if flag != 0 {
            let f_at = cw.begin_block(*b"FLAG");
            cw.write_bytes(&flag.to_le_bytes());
            cw.end_block(f_at);
        }
        cw.end_block(at);
    }

    pub(crate) type WaySegSpec<'a> = (f64, i32, u32, &'a [DVec3], &'a [f64]);

    pub(crate) fn build_way_bytes(
        module_name: &str,
        room_name: &str,
        nodes: &[(&str, DVec3, i32)],
        segments: &[WaySegSpec<'_>],
    ) -> Vec<u8> {
        let mut cw = ChunkWriter::new();
        let root = cw.begin_block(*b"WTWR");
        write_cstr_chunk(&mut cw, *b"MNAM", module_name);
        let gdat = cw.begin_block(*b"GDAT");
        let grom = cw.begin_block(*b"GROM");
        write_cstr_chunk(&mut cw, *b"RNAM", room_name);
        for &(name, pos, flag) in nodes {
            write_rnod(&mut cw, name, pos, flag);
        }
        if !segments.is_empty() {
            let rseg = cw.begin_block(*b"RSEG");
            for &(d0, i8_val, flags, pts, widths) in segments {
                write_attr(&mut cw, d0, i8_val, flags);
                write_vdat(&mut cw, pts);
                if !widths.is_empty() {
                    write_wdth(&mut cw, widths);
                }
            }
            cw.end_block(rseg);
        }
        cw.end_block(grom);
        cw.end_block(gdat);
        cw.end_block(root);
        cw.into_bytes()
    }

    #[test]
    fn loads_branching_and_cyclic_way_with_post_order_dfs_and_chained_crc() {
        // Branching graph: A(0,0) -> mid(10,0) -> B(20,0) -> D(30,0), plus A(0,0) -> C(0,20)
        // B and C have degree 1/2/3 junctions; mid(10,0) has degree 2 and welds into one edge A->B.
        let way_b = build_way_bytes(
            "mod_b",
            "room_b",
            &[("node_a", DVec3::new(0.0, 0.0, 0.0), 0)],
            &[
                (
                    1.5,
                    2,
                    4 | 16,
                    &[DVec3::new(0.0, 0.0, 0.0), DVec3::new(10.0, 0.0, 0.0)],
                    &[8.0, 10.0],
                ),
                (
                    1.5,
                    2,
                    8,
                    &[DVec3::new(20.0, 0.0, 0.0), DVec3::new(10.0, 0.0, 0.0)],
                    &[10.0, 12.0],
                ),
                (
                    2.0,
                    1,
                    64,
                    &[DVec3::new(20.0, 0.0, 0.0), DVec3::new(30.0, 0.0, 0.0)],
                    &[6.0, 6.0],
                ),
            ],
        );
        let way_a = build_way_bytes(
            "mod_a",
            "room_a",
            &[
                ("node_b", DVec3::new(20.0, 0.0, 0.0), 0),
                ("node_c", DVec3::new(0.0, 20.0, 0.0), 0),
                ("node_d", DVec3::new(30.0, 0.0, 0.0), 0),
            ],
            &[(
                1.0,
                1,
                1, // B-spline flag
                &[
                    DVec3::new(0.0, 0.0, 0.0),
                    DVec3::new(0.0, 7.0, 0.0),
                    DVec3::new(0.0, 14.0, 0.0),
                    DVec3::new(0.0, 20.0, 0.0),
                ],
                &[7.0, 7.0],
            )],
        );

        let vfs = MemoryVfs::new();
        vfs.create_dir_all("ENV").expect("mkdir");
        // Mixed-case filenames verify ASCII nocase sort ("A_first.WAY" before "b_second.way").
        vfs.write("ENV/b_second.way", &way_b).expect("write b");
        vfs.write("ENV/A_first.WAY", &way_a).expect("write a");

        let mut unique = 0;
        let mut host = NullAiHost::new();
        let loaded = load_roads_from_vfs(&vfs, "ENV\\", &mut unique, &mut host).expect("load");
        assert!(host.diagnostics.is_empty());
        // 2 .way files + 1 initial edge-building step (visited_count == 0).
        assert_eq!(host.loading_steps, 3);

        // Chained CRC32 must match manual crc32_reader across sorted files.
        let mut expected_crc = 0xFFFF_FFFFu32;
        let mut expected_count = 0u32;
        let _ = crc32_reader(
            &mut expected_crc,
            &mut expected_count,
            &mut Cursor::new(&way_a),
        );
        let _ = crc32_reader(
            &mut expected_crc,
            &mut expected_count,
            &mut Cursor::new(&way_b),
        );
        assert_eq!(loaded.way_crc, expected_crc);
        assert_eq!(loaded.way_count, expected_count);

        // 3 edges total: B->D, A->B (2 welded objects with 2nd reversed!), A->C (B-spline).
        assert_eq!(loaded.road_net.edges.len(), 3);
        assert_eq!(
            loaded.edge_names,
            vec!["$$$_road_0", "$$$_road_1", "$$$_road_2"]
        );

        // Verify post-order DFS: starting at anchor (0,0) from A_first.WAY (link0 = A->C, link1 = A->B):
        // Child C has no outgoing unvisited -> edge 0 is A->C.
        // Next link A->B recurses to B -> B traverses B->D -> D has no unvisited -> edge 1 is B->D, then edge 2 is A->B!
        assert_eq!(
            loaded.road_net.edges[0].from_node,
            loaded.node_name_map["node_a"] as i32
        );
        assert_eq!(
            loaded.road_net.edges[0].to_node,
            loaded.node_name_map["node_c"] as i32
        );
        assert_eq!(
            loaded.road_net.edges[1].from_node,
            loaded.node_name_map["node_b"] as i32
        );
        assert_eq!(
            loaded.road_net.edges[1].to_node,
            loaded.node_name_map["node_d"] as i32
        );
        assert_eq!(
            loaded.road_net.edges[2].from_node,
            loaded.node_name_map["node_a"] as i32
        );
        assert_eq!(
            loaded.road_net.edges[2].to_node,
            loaded.node_name_map["node_b"] as i32
        );

        // Edge A->B has 2 objects; the 2nd object was walked backwards so flag 8 swapped to flag 4!
        let ab = &loaded.road_net.edges[2];
        assert_eq!(ab.objects.len(), 2);
        assert_eq!(ab.objects[0].flags, 1 | 4 | 16);
        assert_eq!(ab.objects[1].flags, 1 | 4);
        assert_eq!(ab.objects[0].width_range, [8.0, 10.0]);
        assert!((ab.length - 20.0).abs() < 1e-9);
        // Edge B->D had sf=64 -> flags 1 | 192.
        assert_eq!(loaded.road_net.edges[1].objects[0].flags, 1 | 192);
    }

    #[test]
    fn dedup_polyline_duplicate_node_and_generated_anode_match_retail() {
        let way = build_way_bytes(
            "mod_x",
            "room_x",
            &[
                ("dup", DVec3::new(0.0, 0.0, 0.0), 1),
                ("dup", DVec3::new(5.0, 0.0, 0.0), 2), // duplicate overwrites pos, keeps flags=8
            ],
            &[(
                1.0,
                0,
                0,
                &[
                    DVec3::new(100.0, 0.0, 0.0),
                    DVec3::new(100.0 + 1e-12, 0.0, 0.0), // deduped (< 1e-10)
                    DVec3::new(10200.0, 0.0, 0.0),       // > 10000 -> diag line 1771
                ],
                &[],
            )],
        );

        let mut unique = 10;
        let mut host = NullAiHost::new();
        let loaded = load_roads_from_entries(&[("x.way".to_owned(), way)], &mut unique, &mut host)
            .expect("load");

        assert!(
            host.diagnostics
                .iter()
                .any(|d| d.code == 100 && d.line == 1771)
        );
        assert!(
            host.diagnostics
                .iter()
                .any(|d| d.code == 200 && d.line == 1848 && d.arg_a == "dup")
        );
        // Duplicate node preserved initial flag 8 without adding flag 64, and overwrote position.
        let dup_idx = loaded.node_name_map["dup"];
        assert_eq!(
            loaded.road_net.nodes[dup_idx].pos,
            DVec3::new(5.0, 0.0, 0.0)
        );
        assert_eq!(loaded.road_net.nodes[dup_idx].flags, 8);
        // Two endpoints generated $$$_anode_10 and $$$_anode_11.
        assert!(loaded.node_name_map.contains_key("$$$_anode_10"));
        assert!(loaded.node_name_map.contains_key("$$$_anode_11"));
        assert_eq!(unique, 12);
    }
}
