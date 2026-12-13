//! Road graph IDs, position validation, edge lookups, random edge sampling, and stable sorts.

use std::cmp::Ordering;

use crate::lt_or_unordered;
use crate::rng::SubtractiveRng;

/// Position on the road graph (matches retail 32-byte `PositionId`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PositionId {
    pub road: i32,
    pub node: i32,
    pub t: f64,
    pub segment: i32,
    pub object: i32,
    pub flags: i32,
    pub m_28: i32,
}

impl Default for PositionId {
    #[inline]
    fn default() -> Self {
        Self::nowhere()
    }
}

impl PositionId {
    /// Sentinel position representing nowhere (`road = -1, node = -1, m_28 = -1`).
    #[inline]
    pub const fn nowhere() -> Self {
        Self {
            road: -1,
            node: -1,
            t: 0.0,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: -1,
        }
    }

    /// Position located directly at `node` (`road = -1, m_28 = -1`).
    #[inline]
    pub const fn at_node(node: i32) -> Self {
        Self {
            road: -1,
            node,
            t: 0.0,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: -1,
        }
    }

    /// Position initialized with `(road, node, t)` and zeroed segment/object/flags (`m_28 = -1`).
    #[inline]
    pub const fn init(road: i32, node: i32, t: f64) -> Self {
        Self {
            road,
            node,
            t,
            segment: 0,
            object: 0,
            flags: 0,
            m_28: -1,
        }
    }
}

/// Endpoint node indices of a road edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct EdgeEndpoints {
    pub from_node: i32,
    pub to_node: i32,
}

/// Edge length (`d24`) and cumulative road network length (`d40`) for random sampling.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct EdgeLengthEntry {
    pub length: f64,
    pub cumulative: f64,
}

/// 40-byte record stably sorted by `key` (offset `+32`), matching `Road40_StableSort`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Rec40 {
    pub data: [u32; 8],
    pub key: i32,
    pub tail: i32,
}

/// Validation diagnostic emitted by road graph lookups/constructors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RoadDiag {
    InvalidNodeId { line: i32, id: i32 },
    InvalidRoadId { line: i32, id: i32 },
    InvalidPosition { line: i32, pos: PositionId },
    MissingRoadBetween { node_a: i32, node_b: i32 },
}

/// Returns true iff `0 <= node < node_count`.
#[inline]
pub const fn is_valid_node(node: i32, node_count: u32) -> bool {
    node >= 0 && (node as u32) < node_count
}

/// Returns true iff `0 <= road < edge_count`.
#[inline]
pub const fn is_valid_road(road: i32, edge_count: u32) -> bool {
    road >= 0 && (road as u32) < edge_count
}

/// Returns the node index shared by two edges, or `-1` if none.
///
/// Preserves retail nested-loop priority (`a.from` checked before `a.to`),
/// so parallel or identical edges return `a.from_node`.
#[inline]
pub const fn common_node(a: EdgeEndpoints, b: EdgeEndpoints) -> i32 {
    let ea = [a.from_node, a.to_node];
    let eb = [b.from_node, b.to_node];
    let mut i = 0;
    while i < 2 {
        let mut j = 0;
        while j < 2 {
            if ea[i] == eb[j] {
                return ea[i];
            }
            j += 1;
        }
        i += 1;
    }
    -1
}

/// Constructs the start position of an edge and emits all applicable retail diagnostics.
pub fn edge_start(
    edge_id: i32,
    from_node: i32,
    node_count: u32,
    edge_count: u32,
    mut on_diag: impl FnMut(RoadDiag),
) -> PositionId {
    let p = PositionId::init(edge_id, from_node, 0.0);
    if !is_valid_node(p.node, node_count) {
        on_diag(RoadDiag::InvalidNodeId {
            line: 38,
            id: p.node,
        });
    }
    if !is_valid_road(p.road, edge_count) && !is_valid_node(p.node, node_count) {
        on_diag(RoadDiag::InvalidPosition { line: 39, pos: p });
    }
    p
}

/// Constructs the end position of an edge and emits all applicable retail diagnostics.
pub fn edge_end(
    edge_id: i32,
    to_node: i32,
    object_count: i32,
    last_object_segments: i32,
    node_count: u32,
    edge_count: u32,
    mut on_diag: impl FnMut(RoadDiag),
) -> PositionId {
    let mut p = PositionId::init(edge_id, to_node, 1.0);
    p.object = object_count - 1;
    p.segment = last_object_segments - 1;
    if (!is_valid_road(p.road, edge_count) && !is_valid_node(p.node, node_count))
        || p.segment < 0
        || p.object < 0
    {
        on_diag(RoadDiag::InvalidPosition { line: 47, pos: p });
    }
    p
}

/// Constructs the start position of road `road`, emitting all applicable retail diagnostics
/// and bailing safely (returning [`PositionId::nowhere`]) if `road` is out of bounds.
pub fn start_of(
    road: i32,
    node_count: u32,
    edge_count: u32,
    get_from_node: impl FnOnce(u32) -> i32,
    mut on_diag: impl FnMut(RoadDiag),
) -> PositionId {
    if !is_valid_road(road, edge_count) {
        on_diag(RoadDiag::InvalidRoadId { line: 54, id: road });
        return PositionId::nowhere();
    }
    let from_node = get_from_node(road as u32);
    let p = PositionId::init(road, from_node, 0.0);
    if !is_valid_node(p.node, node_count) {
        on_diag(RoadDiag::InvalidNodeId {
            line: 57,
            id: p.node,
        });
    }
    p
}

/// Constructs the end position of road `road`, emitting all applicable retail diagnostics
/// and bailing safely (returning [`PositionId::nowhere`]) if `road` is out of bounds.
pub fn end_of(
    road: i32,
    node_count: u32,
    edge_count: u32,
    get_end_info: impl FnOnce(u32) -> (i32, i32, i32),
    mut on_diag: impl FnMut(RoadDiag),
) -> PositionId {
    let _ = node_count;
    if !is_valid_road(road, edge_count) {
        on_diag(RoadDiag::InvalidRoadId { line: 64, id: road });
        return PositionId::nowhere();
    }
    let (to_node, object_count, last_object_segments) = get_end_info(road as u32);
    let mut p = PositionId::init(road, to_node, 1.0);
    p.object = object_count - 1;
    p.segment = last_object_segments - 1;
    if p.segment < 0 || p.object < 0 {
        on_diag(RoadDiag::InvalidPosition { line: 67, pos: p });
    }
    p
}

/// Finds the first edge index joining `node_a` and `node_b` in either direction, or `-1`.
///
/// Emits both invalid-node diagnostics (lines 103 and 104) before returning `-1` if either
/// node ID is out of range, or `MissingRoadBetween` if no connecting edge exists.
pub fn road_between(
    node_a: i32,
    node_b: i32,
    node_count: u32,
    edge_count: u32,
    mut get_edge: impl FnMut(u32) -> EdgeEndpoints,
    mut on_diag: impl FnMut(RoadDiag),
) -> i32 {
    let valid_a = is_valid_node(node_a, node_count);
    if !valid_a {
        on_diag(RoadDiag::InvalidNodeId {
            line: 103,
            id: node_a,
        });
    }
    let valid_b = is_valid_node(node_b, node_count);
    if !valid_b {
        on_diag(RoadDiag::InvalidNodeId {
            line: 104,
            id: node_b,
        });
    }
    if !valid_a || !valid_b {
        return -1;
    }
    for idx in 0..edge_count {
        let ep = get_edge(idx);
        if (ep.from_node == node_a && ep.to_node == node_b)
            || (ep.to_node == node_a && ep.from_node == node_b)
        {
            return idx as i32;
        }
    }
    on_diag(RoadDiag::MissingRoadBetween { node_a, node_b });
    -1
}

/// Selects a random edge index and along-edge offset using `rng` and cumulative edge lengths.
///
/// Returns `None` (caller returns [`PositionId::nowhere`]) if `edge_count == 0`, the final
/// cumulative length is non-finite or truncates to `<= 0` when multiplied by `100.0`, or no
/// edge satisfies `x < cumulative`.
pub fn pick_random_edge(
    rng: &mut SubtractiveRng,
    edge_count: u32,
    mut get_edge_len: impl FnMut(u32) -> EdgeLengthEntry,
) -> Option<(i32, f64)> {
    if edge_count == 0 {
        return None;
    }
    let last = get_edge_len(edge_count - 1);
    if !last.cumulative.is_finite() {
        return None;
    }
    let range = (last.cumulative * 100.0) as i32;
    if range <= 0 {
        return None;
    }
    let r = rng.next_mod(range as u32)?;
    let mut x = f64::from(r) * 0.01 - 1.0;
    if lt_or_unordered(x, 0.0) {
        x = 0.0;
    }
    for idx in 0..edge_count {
        let entry = get_edge_len(idx);
        if lt_or_unordered(x, entry.cumulative) {
            let along = (x - entry.cumulative) + entry.length;
            return Some((idx as i32, along));
        }
    }
    None
}

/// Stably sorts 40-byte records in ascending order of `key` (`Road40_StableSort`).
#[inline]
pub fn stable_sort_rec40(items: &mut [Rec40]) {
    items.sort_by_key(|r| r.key);
}

/// Stably sorts `f64` values in descending order (`Doubles_StableSortBuf`).
///
/// Uses a strict total preorder where `-0.0` and `+0.0` compare equal (preserving stability
/// across signed zeros) and `NaN` values remain well-ordered without panicking.
#[inline]
pub fn stable_sort_f64_desc(items: &mut [f64]) {
    items.sort_by(|a, b| {
        if *a == 0.0 && *b == 0.0 {
            Ordering::Equal
        } else {
            b.total_cmp(a)
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn common_node_handles_shared_disjoint_and_parallel_edges() {
        let a = EdgeEndpoints {
            from_node: 3,
            to_node: 7,
        };
        let b = EdgeEndpoints {
            from_node: 7,
            to_node: 9,
        };
        assert_eq!(common_node(a, b), 7);
        assert_eq!(
            common_node(
                a,
                EdgeEndpoints {
                    from_node: 1,
                    to_node: 2
                }
            ),
            -1
        );
        // Parallel reversed edge: a.from (3) wins over a.to (7).
        assert_eq!(
            common_node(
                a,
                EdgeEndpoints {
                    from_node: 7,
                    to_node: 3
                }
            ),
            3
        );
    }

    #[test]
    fn edge_position_validation_emits_all_retail_diagnostics() {
        let mut diags = Vec::new();
        let p = edge_start(99, -2, 5, 5, |d| diags.push(d));
        assert_eq!(p.m_28, -1);
        assert_eq!(
            diags,
            vec![
                RoadDiag::InvalidNodeId { line: 38, id: -2 },
                RoadDiag::InvalidPosition { line: 39, pos: p },
            ]
        );

        diags.clear();
        let p2 = edge_end(0, 1, 0, 0, 5, 5, |d| diags.push(d));
        assert_eq!(p2.object, -1);
        assert_eq!(p2.segment, -1);
        assert_eq!(diags, vec![RoadDiag::InvalidPosition { line: 47, pos: p2 }]);

        diags.clear();
        let p3 = start_of(-1, 5, 5, |_| panic!("must not read OOB"), |d| diags.push(d));
        assert_eq!(p3, PositionId::nowhere());
        assert_eq!(diags, vec![RoadDiag::InvalidRoadId { line: 54, id: -1 }]);

        diags.clear();
        let p4 = end_of(9, 5, 5, |_| panic!("must not read OOB"), |d| diags.push(d));
        assert_eq!(p4, PositionId::nowhere());
        assert_eq!(diags, vec![RoadDiag::InvalidRoadId { line: 64, id: 9 }]);
    }

    #[test]
    fn road_between_reports_multiple_invalid_nodes_and_missing_edge() {
        let edges = [
            EdgeEndpoints {
                from_node: 0,
                to_node: 1,
            },
            EdgeEndpoints {
                from_node: 1,
                to_node: 2,
            },
        ];
        let mut diags = Vec::new();
        assert_eq!(
            road_between(2, 1, 3, 2, |i| edges[i as usize], |d| diags.push(d)),
            1
        );
        assert!(diags.is_empty());

        assert_eq!(
            road_between(0, 2, 3, 2, |i| edges[i as usize], |d| diags.push(d)),
            -1
        );
        assert_eq!(
            diags,
            vec![RoadDiag::MissingRoadBetween {
                node_a: 0,
                node_b: 2
            }]
        );

        diags.clear();
        assert_eq!(
            road_between(-1, 9, 3, 2, |_| panic!("must not scan"), |d| diags.push(d)),
            -1
        );
        assert_eq!(
            diags,
            vec![
                RoadDiag::InvalidNodeId { line: 103, id: -1 },
                RoadDiag::InvalidNodeId { line: 104, id: 9 },
            ]
        );
    }

    #[test]
    fn pick_random_edge_guards_empty_zero_and_nan() {
        let mut rng = SubtractiveRng::init_default();
        assert_eq!(pick_random_edge(&mut rng, 0, |_| unreachable!()), None);
        assert_eq!(
            pick_random_edge(&mut rng, 1, |_| EdgeLengthEntry {
                length: 0.0,
                cumulative: 0.0
            }),
            None
        );
        assert_eq!(
            pick_random_edge(&mut rng, 1, |_| EdgeLengthEntry {
                length: 1.0,
                cumulative: f64::NAN
            }),
            None
        );

        let lens = [
            EdgeLengthEntry {
                length: 100.0,
                cumulative: 100.0,
            },
            EdgeLengthEntry {
                length: 250.0,
                cumulative: 350.0,
            },
        ];
        let (edge_idx, along) = pick_random_edge(&mut rng, 2, |i| lens[i as usize]).unwrap();
        assert!((0..2).contains(&edge_idx));
        assert!(along >= 0.0 && along < lens[edge_idx as usize].length);
    }

    #[test]
    fn stable_sorts_preserve_order_and_handle_signed_zero_and_nan() {
        let mut recs = [
            Rec40 {
                data: [1; 8],
                key: 5,
                tail: 10,
            },
            Rec40 {
                data: [2; 8],
                key: 2,
                tail: 20,
            },
            Rec40 {
                data: [3; 8],
                key: 5,
                tail: 30,
            },
            Rec40 {
                data: [4; 8],
                key: -1,
                tail: 40,
            },
        ];
        stable_sort_rec40(&mut recs);
        assert_eq!(
            recs.iter().map(|r| (r.key, r.tail)).collect::<Vec<_>>(),
            vec![(-1, 40), (2, 20), (5, 10), (5, 30)]
        );

        let mut vals = [1.0, -0.0, 0.0, f64::NAN, -5.0, 10.0];
        stable_sort_f64_desc(&mut vals);
        assert!(vals[0].is_nan());
        assert_eq!(vals[1], 10.0);
        assert_eq!(vals[2], 1.0);
        // -0.0 stayed ahead of +0.0 due to stability.
        assert!(vals[3].is_sign_negative() && vals[3] == 0.0);
        assert!(vals[4].is_sign_positive() && vals[4] == 0.0);
        assert_eq!(vals[5], -5.0);
    }
}
