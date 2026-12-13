//! Route tables, Dijkstra shortest-path search, position routing, hop orientation,
//! minimum turn cosine, and UTF-8 route formatting.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::fmt::Write as _;

use openkor_math::safe_sqrt;

use crate::geometry::DVec3;
use crate::graph::{EdgeEndpoints, PositionId};
use crate::{eq_or_unordered, ge_or_unordered, lt_or_unordered};

/// Sentinel cost when no route exists (`DBL_MAX`).
pub const NO_ROUTE_COST: f64 = f64::MAX;

/// Route table entry meaning "not yet searched".
pub const ROUTE_UNKNOWN: u8 = 255;

/// Route table entry meaning "known unreachable".
pub const ROUTE_UNREACHABLE: u8 = 127;

/// Retail distance threshold below which a position on an edge snaps to an endpoint node.
pub const DEFAULT_NODE_SNAP_EPSILON: f64 = 0.1;

/// One hop in a route sequence (`edge = -1` on the terminal node hop).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hop {
    pub node: i32,
    pub edge: i32,
    pub dir: i16,
    pub code: u8,
}

impl Hop {
    #[inline]
    pub const fn terminal(node: i32) -> Self {
        Self {
            node,
            edge: -1,
            dir: 0,
            code: ROUTE_UNKNOWN,
        }
    }

    #[inline]
    pub const fn new(node: i32, edge: i32, dir: i16, code: u8) -> Self {
        Self {
            node,
            edge,
            dir,
            code,
        }
    }
}

/// Retail route-search and hop-orientation errors with exact severity and line numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoadError {
    FindRouteFrom435,
    FindRouteTo436,
    NodeCostFrom437,
    NodeCostTo438,
    FindPositionFrom435,
    PositionCostFrom435,
    Waypoints7892,
    RouteCost7893,
    IncorrectHops10,
    IncorrectHops11,
    IncorrectHops12,
}

impl RoadError {
    #[inline]
    pub const fn level(self) -> i32 {
        match self {
            Self::FindRouteFrom435
            | Self::FindRouteTo436
            | Self::NodeCostFrom437
            | Self::NodeCostTo438
            | Self::Waypoints7892
            | Self::RouteCost7893 => 1,
            Self::IncorrectHops10 | Self::IncorrectHops11 | Self::IncorrectHops12 => 100,
            Self::FindPositionFrom435 | Self::PositionCostFrom435 => 512,
        }
    }

    #[inline]
    pub const fn line(self) -> i32 {
        match self {
            Self::IncorrectHops10 => 272,
            Self::IncorrectHops11 => 282,
            Self::IncorrectHops12 => 289,
            Self::Waypoints7892 => 374,
            Self::RouteCost7893 => 408,
            Self::FindRouteFrom435 => 457,
            Self::FindRouteTo436 => 461,
            Self::NodeCostFrom437 => 568,
            Self::NodeCostTo438 => 572,
            Self::FindPositionFrom435 => 597,
            Self::PositionCostFrom435 => 744,
        }
    }

    #[inline]
    pub const fn message(self) -> &'static str {
        match self {
            Self::FindRouteFrom435 | Self::FindPositionFrom435 | Self::PositionCostFrom435 => {
                "Internal error 435"
            }
            Self::FindRouteTo436 => "Internal error 436",
            Self::NodeCostFrom437 => "Internal error 437",
            Self::NodeCostTo438 => "Internal error 438",
            Self::Waypoints7892 => "Internal error 7892",
            Self::RouteCost7893 => "Internal error 7893",
            Self::IncorrectHops10 => "Incorrect hops sequence 10",
            Self::IncorrectHops11 => "Incorrect hops sequence 11",
            Self::IncorrectHops12 => "Incorrect hops sequence 12",
        }
    }
}

/// Result returned by [`find_route`], carrying optional Dijkstra scratch costs for host writeback.
#[derive(Debug, Clone, PartialEq)]
pub struct FindRouteResult {
    pub hops: Vec<Hop>,
    pub cost: f64,
    /// Populated ONLY on the uncached Dijkstra path (never on `from == to` or cached hits).
    pub computed_costs: Option<Vec<f64>>,
}

/// Host view of the road graph topology, route tables, and edge cost evaluator.
pub trait RoadGraphHost {
    fn node_count(&self) -> u32;
    fn node_edge_count(&self, node: i32, dir: usize) -> u32;
    fn node_edge_at(&self, node: i32, dir: usize, slot: u32) -> i32;
    fn edge_endpoints(&self, edge: i32) -> EdgeEndpoints;
    fn route_table_get(&self, node: i32, side: usize, target: i32) -> u8;
    fn route_table_set(&mut self, node: i32, side: usize, target: i32, code: u8);
    fn edge_cost(&mut self, side: usize, edge: i32, dir: usize) -> f64;
    fn report_error(&mut self, err: RoadError);
}

/// Extended host view supporting intra-edge position routing and distance queries.
pub trait PositionRouteHost: RoadGraphHost {
    fn edge_priced_length(&mut self, side: usize, edge: i32, a: PositionId, b: PositionId) -> f64;
    fn edge_distance_between(&mut self, edge: i32, a: PositionId, b: PositionId) -> f64;
}

/// Stores the first-step hop codes along `hops` into every passed node's route table.
pub fn store_route<H: RoadGraphHost + ?Sized>(host: &mut H, side: usize, hops: &[Hop]) {
    if hops.len() < 2 {
        return;
    }
    let n = host.node_count();
    for to_idx in 1..hops.len() {
        let target = hops[to_idx].node;
        if target < 0 || (target as u32) >= n {
            continue;
        }
        for hop in &hops[..to_idx] {
            if hop.node >= 0 && (hop.node as u32) < n {
                host.route_table_set(hop.node, side, target, hop.code);
            }
        }
    }
}

/// Marks the route from `node` to `to` on `side` as unreachable (`127`).
#[inline]
pub fn mark_unknown<H: RoadGraphHost + ?Sized>(host: &mut H, side: usize, node: i32, to: i32) {
    let n = host.node_count();
    if node >= 0 && (node as u32) < n && to >= 0 && (to as u32) < n {
        host.route_table_set(node, side, to, ROUTE_UNREACHABLE);
    }
}

/// Resolves cached route cost from `node` to `to` by following `route_table[side][to]`.
///
/// Emits [`RoadError::RouteCost7893`] and returns [`NO_ROUTE_COST`] if an uninitialized
/// (`255`) slot is encountered, and guards against cycles after `node_count` steps.
pub fn route_cost<H: RoadGraphHost + ?Sized>(
    host: &mut H,
    side: usize,
    mut node: i32,
    to: i32,
) -> f64 {
    let n = host.node_count();
    if node < 0 || (node as u32) >= n || to < 0 || (to as u32) >= n {
        return NO_ROUTE_COST;
    }
    let mut sum = 0.0;
    let mut code = host.route_table_get(node, side, to);
    let mut steps = 0u32;
    while code != ROUTE_UNREACHABLE {
        if code == ROUTE_UNKNOWN {
            host.report_error(RoadError::RouteCost7893);
            return NO_ROUTE_COST;
        }
        if steps >= n {
            return NO_ROUTE_COST;
        }
        steps += 1;
        let dir = usize::from(code >> 7);
        let slot = u32::from(code & 127);
        if slot >= host.node_edge_count(node, dir) {
            return NO_ROUTE_COST;
        }
        let edge = host.node_edge_at(node, dir, slot);
        sum += host.edge_cost(side, edge, dir);
        let ep = host.edge_endpoints(edge);
        let next = if (dir ^ 1) != 0 {
            ep.to_node
        } else {
            ep.from_node
        };
        if next == to {
            return sum;
        }
        if next < 0 || (next as u32) >= n {
            return NO_ROUTE_COST;
        }
        node = next;
        code = host.route_table_get(node, side, to);
    }
    NO_ROUTE_COST
}

/// Resolves cached waypoints and cost from `from` to `to` by following `route_table[side][to]`.
///
/// Emits [`RoadError::Waypoints7892`] and returns `(Vec::new(), NO_ROUTE_COST)` on `255`,
/// and guards against cycles after `node_count` steps.
pub fn route_waypoints<H: RoadGraphHost + ?Sized>(
    host: &mut H,
    side: usize,
    from: i32,
    to: i32,
) -> (Vec<Hop>, f64) {
    let n = host.node_count();
    if from < 0 || (from as u32) >= n || to < 0 || (to as u32) >= n {
        return (Vec::new(), NO_ROUTE_COST);
    }
    let mut hops = Vec::new();
    let mut cost = 0.0;
    let mut node = from;
    let mut code = host.route_table_get(from, side, to);
    let mut found = false;
    let mut steps = 0u32;
    while code != ROUTE_UNREACHABLE {
        if code == ROUTE_UNKNOWN {
            host.report_error(RoadError::Waypoints7892);
            return (Vec::new(), NO_ROUTE_COST);
        }
        if steps >= n {
            return (Vec::new(), NO_ROUTE_COST);
        }
        steps += 1;
        let dir = usize::from(code >> 7);
        let slot = u32::from(code & 127);
        if slot >= host.node_edge_count(node, dir) {
            return (Vec::new(), NO_ROUTE_COST);
        }
        let edge = host.node_edge_at(node, dir, slot);
        hops.push(Hop::new(node, edge, 0, code));
        cost += host.edge_cost(side, edge, dir);
        let ep = host.edge_endpoints(edge);
        let next = if (dir ^ 1) != 0 {
            ep.to_node
        } else {
            ep.from_node
        };
        if next == to {
            found = true;
            break;
        }
        if next < 0 || (next as u32) >= n {
            return (Vec::new(), NO_ROUTE_COST);
        }
        node = next;
        code = host.route_table_get(node, side, to);
    }
    if !found {
        return (Vec::new(), NO_ROUTE_COST);
    }
    hops.push(Hop::terminal(to));
    (hops, cost)
}

#[derive(Debug, Clone, Copy)]
struct HeapEntry {
    /// Normalized cost (`-0.0` canonicalized to `+0.0`, always `!is_nan()` and `< NO_ROUTE_COST`).
    cost: f64,
    node: i32,
}

impl HeapEntry {
    #[inline]
    fn new(cost: f64, node: i32) -> Self {
        // Canonicalize -0.0 to +0.0 so -0.0 and +0.0 tie-break identically to IEEE-754 `<`.
        let normalized = if cost == 0.0 { 0.0 } else { cost };
        Self {
            cost: normalized,
            node,
        }
    }
}

impl PartialEq for HeapEntry {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.cost.to_bits() == other.cost.to_bits() && self.node == other.node
    }
}

impl Eq for HeapEntry {}

impl Ord for HeapEntry {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.node.cmp(&self.node))
    }
}

impl PartialOrd for HeapEntry {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Copy)]
struct ParentStep {
    prev_node: i32,
    edge: i32,
    code: u8,
}

#[inline]
fn store_target_column<H: RoadGraphHost + ?Sized>(
    host: &mut H,
    side: usize,
    parent: &[Option<ParentStep>],
    target: i32,
) {
    let mut cur = target as usize;
    while let Some(step) = parent[cur] {
        host.route_table_set(step.prev_node, side, target, step.code);
        cur = step.prev_node as usize;
    }
}

/// Finds the shortest route from node `from` to node `to` on `side`.
///
/// Uses an `O((V + E) log V)` min-heap frontier with flat parent pointers and at-most-once
/// incremental ancestor-column writes while preserving bit-identical retail Dijkstra selection
/// order (ascending `node_id` tie-breaking), intermediate route caching without settled leaf
/// columns, unreachable `127` caching, and uncached-only `computed_costs` writeback.
pub fn find_route<H: RoadGraphHost + ?Sized>(
    host: &mut H,
    side: usize,
    from: i32,
    to: i32,
) -> FindRouteResult {
    if from == -1 {
        host.report_error(RoadError::FindRouteFrom435);
    }
    if to == -1 {
        host.report_error(RoadError::FindRouteTo436);
    }
    if from == to {
        return FindRouteResult {
            hops: vec![Hop::terminal(from)],
            cost: 0.0,
            computed_costs: None,
        };
    }
    let n = host.node_count();
    if from < 0 || (from as u32) >= n || to < 0 || (to as u32) >= n {
        return FindRouteResult {
            hops: Vec::new(),
            cost: NO_ROUTE_COST,
            computed_costs: None,
        };
    }
    if host.route_table_get(from, side, to) != ROUTE_UNKNOWN {
        let (hops, cost) = route_waypoints(host, side, from, to);
        return FindRouteResult {
            hops,
            cost,
            computed_costs: None,
        };
    }

    let count = n as usize;
    let mut costs: Vec<f64> = vec![NO_ROUTE_COST; count];
    let mut parent: Vec<Option<ParentStep>> = vec![None; count];
    let mut done: Vec<bool> = vec![false; count];
    let mut stored_target: Vec<bool> = vec![false; count];
    let mut heap: BinaryHeap<HeapEntry> = BinaryHeap::new();

    let start = from as usize;
    costs[start] = 0.0;
    stored_target[start] = true;
    heap.push(HeapEntry::new(0.0, from));

    while let Some(entry) = heap.pop() {
        let u = entry.node;
        let u_idx = u as usize;
        if done[u_idx] {
            continue;
        }
        // Flush `u`'s parent column once before returning or expanding, matching retail
        // intermediate `store_route` (which omits `u` itself until `u == to`).
        if let Some(p_step) = parent[u_idx] {
            let p = p_step.prev_node;
            let p_idx = p as usize;
            if !stored_target[p_idx] {
                stored_target[p_idx] = true;
                store_target_column(host, side, &parent, p);
            }
        }
        if u == to {
            let final_cost = costs[u_idx];
            store_target_column(host, side, &parent, to);
            let mut hops = Vec::new();
            let mut cur = u_idx;
            while let Some(step) = parent[cur] {
                hops.push(Hop::new(step.prev_node, step.edge, 0, step.code));
                cur = step.prev_node as usize;
            }
            hops.reverse();
            hops.push(Hop::terminal(to));
            return FindRouteResult {
                hops,
                cost: final_cost,
                computed_costs: Some(costs),
            };
        }
        done[u_idx] = true;

        for k in 0..2 {
            let edge_cnt = host.node_edge_count(u, k);
            for slot in 0..edge_cnt {
                let edge = host.node_edge_at(u, k, slot);
                let ep = host.edge_endpoints(edge);
                let nb = if (k ^ 1) != 0 {
                    ep.to_node
                } else {
                    ep.from_node
                };
                if nb < 0 || (nb as u32) >= n {
                    continue;
                }
                let nb_idx = nb as usize;
                if done[nb_idx] {
                    continue;
                }
                let c = host.edge_cost(side, edge, k) + costs[u_idx];
                if ge_or_unordered(c, costs[nb_idx]) {
                    continue;
                }
                costs[nb_idx] = c;
                let code = ((k as u8) << 7) | ((slot as u8) & 127);
                parent[nb_idx] = Some(ParentStep {
                    prev_node: u,
                    edge,
                    code,
                });
                heap.push(HeapEntry::new(c, nb));
            }
        }
    }

    mark_unknown(host, side, from, to);
    FindRouteResult {
        hops: Vec::new(),
        cost: NO_ROUTE_COST,
        computed_costs: Some(costs),
    }
}

/// Computes the shortest-path cost between two nodes, searching and caching if unknown.
pub fn node_cost<H: RoadGraphHost + ?Sized>(
    host: &mut H,
    side: usize,
    from: i32,
    to: i32,
) -> (f64, Option<Vec<f64>>) {
    if from == -1 {
        host.report_error(RoadError::NodeCostFrom437);
    }
    if to == -1 {
        host.report_error(RoadError::NodeCostTo438);
    }
    if from == to {
        return (0.0, None);
    }
    let n = host.node_count();
    if from < 0 || (from as u32) >= n || to < 0 || (to as u32) >= n {
        return (NO_ROUTE_COST, None);
    }
    if host.route_table_get(from, side, to) != ROUTE_UNKNOWN {
        return (route_cost(host, side, from, to), None);
    }
    let res = find_route(host, side, from, to);
    (res.cost, res.computed_costs)
}

/// Returns the node cost for `side`, replaced by `side = 1` when `other * 10.0 < cost`.
pub fn node_cost_best<H: RoadGraphHost + ?Sized>(
    host: &mut H,
    side: usize,
    from: i32,
    to: i32,
) -> (f64, Option<Vec<f64>>) {
    let (mut cost, costs0) = node_cost(host, side, from, to);
    let (other, costs1) = node_cost(host, 1, from, to);
    if lt_or_unordered(other * 10.0, cost) {
        cost = other;
    }
    (cost, costs1.or(costs0))
}

#[inline]
fn is_null_position(p: PositionId) -> bool {
    p.road == -1
        && p.node == -1
        && eq_or_unordered(p.t, 0.0)
        && p.segment == 0
        && p.object == 0
        && p.flags == 0
}

#[inline]
fn same_position(a: PositionId, b: PositionId) -> bool {
    a.road == b.road
        && a.node == b.node
        && eq_or_unordered(a.t, b.t)
        && a.segment == b.segment
        && a.object == b.object
}

/// Finds the shortest route and cost between two positions on the road graph.
pub fn find_position_route<H: PositionRouteHost + ?Sized>(
    host: &mut H,
    side: usize,
    from: PositionId,
    to: PositionId,
    snap_eps: f64,
) -> FindRouteResult {
    if is_null_position(from) {
        host.report_error(RoadError::FindPositionFrom435);
    }
    if from.node != -1 && to.node != -1 {
        return find_route(host, side, from.node, to.node);
    }
    if same_position(from, to) {
        return FindRouteResult {
            hops: Vec::new(),
            cost: 0.0,
            computed_costs: None,
        };
    }

    let mut starts = [0i32; 2];
    let mut start_cost = [0.0f64; 2];
    let mut n_starts = 0usize;
    let mut v1 = Vec::with_capacity(2);

    if from.node != -1 {
        starts[n_starts] = from.node;
        start_cost[n_starts] = 0.0;
        n_starts += 1;
    } else {
        if from.road < 0 {
            return FindRouteResult {
                hops: Vec::new(),
                cost: NO_ROUTE_COST,
                computed_costs: None,
            };
        }
        let ep = host.edge_endpoints(from.road);
        let (n0, n1) = (ep.from_node, ep.to_node);
        starts[n_starts] = n0;
        start_cost[n_starts] =
            host.edge_priced_length(side, from.road, from, PositionId::at_node(n0));
        if lt_or_unordered(start_cost[n_starts], snap_eps) {
            return find_position_route(host, side, PositionId::at_node(n0), to, snap_eps);
        }
        n_starts += 1;
        v1.push(Hop::new(n1, from.road, 0, ROUTE_UNKNOWN));

        starts[n_starts] = n1;
        start_cost[n_starts] =
            host.edge_priced_length(side, from.road, from, PositionId::at_node(n1));
        if lt_or_unordered(start_cost[n_starts], snap_eps) {
            return find_position_route(host, side, PositionId::at_node(n1), to, snap_eps);
        }
        n_starts += 1;
        v1.push(Hop::new(n0, from.road, 0, ROUTE_UNKNOWN));
    }

    let mut ends = [0i32; 2];
    let mut end_cost = [0.0f64; 2];
    let mut n_ends = 0usize;
    let mut v2 = Vec::with_capacity(2);

    if to.node != -1 {
        ends[n_ends] = to.node;
        end_cost[n_ends] = 0.0;
        n_ends += 1;
    } else {
        if to.road < 0 {
            return FindRouteResult {
                hops: Vec::new(),
                cost: NO_ROUTE_COST,
                computed_costs: None,
            };
        }
        let ep = host.edge_endpoints(to.road);
        let (n0, n1) = (ep.from_node, ep.to_node);
        ends[n_ends] = n0;
        end_cost[n_ends] = host.edge_priced_length(side, to.road, PositionId::at_node(n0), to);
        if lt_or_unordered(end_cost[n_ends], snap_eps) {
            return find_position_route(host, side, from, PositionId::at_node(n0), snap_eps);
        }
        n_ends += 1;
        v2.push(Hop::terminal(n1));

        ends[n_ends] = n1;
        end_cost[n_ends] = host.edge_priced_length(side, to.road, PositionId::at_node(n1), to);
        if lt_or_unordered(end_cost[n_ends], snap_eps) {
            return find_position_route(host, side, from, PositionId::at_node(n1), snap_eps);
        }
        n_ends += 1;
        v2.push(Hop::terminal(n0));
    }

    let mut best_cost = NO_ROUTE_COST;
    let mut best_hops = Vec::new();
    let mut last_costs: Option<Vec<f64>> = None;

    if from.road == to.road && from.road >= 0 {
        let ep = host.edge_endpoints(from.road);
        let (n0, n1) = (ep.from_node, ep.to_node);
        best_cost = host.edge_priced_length(side, from.road, from, to);
        let d1 = host.edge_distance_between(from.road, from, PositionId::at_node(n1));
        let d2 = host.edge_distance_between(from.road, to, PositionId::at_node(n1));
        if lt_or_unordered(d2, d1) {
            best_hops.push(Hop::new(n0, from.road, 0, ROUTE_UNKNOWN));
            best_hops.push(Hop::terminal(n1));
        } else {
            best_hops.push(Hop::new(n1, from.road, 0, ROUTE_UNKNOWN));
            best_hops.push(Hop::terminal(n0));
        }
    }

    for i in 0..n_starts {
        for j in 0..n_ends {
            let res = find_route(host, side, starts[i], ends[j]);
            if res.computed_costs.is_some() {
                last_costs = res.computed_costs;
            }
            let c = (res.cost + start_cost[i]) + end_cost[j];
            if lt_or_unordered(c, best_cost) {
                best_hops.clear();
                best_cost = c;
                if !v1.is_empty() {
                    best_hops.push(v1[i]);
                }
                if res.hops.is_empty() {
                    best_hops.push(Hop::terminal(starts[i]));
                } else {
                    best_hops.extend_from_slice(&res.hops);
                }
                if !v2.is_empty() {
                    if let Some(last) = best_hops.last_mut() {
                        last.edge = to.road;
                    }
                    best_hops.push(v2[j]);
                }
            }
        }
    }

    FindRouteResult {
        hops: best_hops,
        cost: best_cost,
        computed_costs: last_costs,
    }
}

/// Computes the shortest-path cost between two positions on the road graph.
pub fn position_cost<H: PositionRouteHost + ?Sized>(
    host: &mut H,
    side: usize,
    from: PositionId,
    to: PositionId,
    snap_eps: f64,
) -> (f64, Option<Vec<f64>>) {
    if is_null_position(from) {
        host.report_error(RoadError::PositionCostFrom435);
    }
    if from.node != -1 && to.node != -1 {
        return node_cost(host, side, from.node, to.node);
    }
    if same_position(from, to) {
        return (0.0, None);
    }

    let mut starts = [0i32; 2];
    let mut start_cost = [0.0f64; 2];
    let mut n_starts = 0usize;

    if from.node != -1 {
        starts[n_starts] = from.node;
        start_cost[n_starts] = 0.0;
        n_starts += 1;
    } else {
        if from.road < 0 {
            return (NO_ROUTE_COST, None);
        }
        let ep = host.edge_endpoints(from.road);
        let (n0, n1) = (ep.from_node, ep.to_node);
        starts[n_starts] = n0;
        start_cost[n_starts] =
            host.edge_priced_length(side, from.road, from, PositionId::at_node(n0));
        if lt_or_unordered(start_cost[n_starts], snap_eps) {
            return position_cost(host, side, PositionId::at_node(n0), to, snap_eps);
        }
        n_starts += 1;

        starts[n_starts] = n1;
        start_cost[n_starts] =
            host.edge_priced_length(side, from.road, from, PositionId::at_node(n1));
        if lt_or_unordered(start_cost[n_starts], snap_eps) {
            return position_cost(host, side, PositionId::at_node(n1), to, snap_eps);
        }
        n_starts += 1;
    }

    let mut ends = [0i32; 2];
    let mut end_cost = [0.0f64; 2];
    let mut n_ends = 0usize;

    if to.node != -1 {
        ends[n_ends] = to.node;
        end_cost[n_ends] = 0.0;
        n_ends += 1;
    } else {
        if to.road < 0 {
            return (NO_ROUTE_COST, None);
        }
        let ep = host.edge_endpoints(to.road);
        let (n0, n1) = (ep.from_node, ep.to_node);
        ends[n_ends] = n0;
        end_cost[n_ends] = host.edge_priced_length(side, to.road, PositionId::at_node(n0), to);
        if lt_or_unordered(end_cost[n_ends], snap_eps) {
            return position_cost(host, side, from, PositionId::at_node(n0), snap_eps);
        }
        n_ends += 1;

        ends[n_ends] = n1;
        end_cost[n_ends] = host.edge_priced_length(side, to.road, PositionId::at_node(n1), to);
        if lt_or_unordered(end_cost[n_ends], snap_eps) {
            return position_cost(host, side, from, PositionId::at_node(n1), snap_eps);
        }
        n_ends += 1;
    }

    let mut best_cost = NO_ROUTE_COST;
    let mut last_costs: Option<Vec<f64>> = None;

    if from.road == to.road && from.road >= 0 {
        best_cost = host.edge_priced_length(side, from.road, from, to);
    }

    for i in 0..n_starts {
        for j in 0..n_ends {
            let (c0, costs_opt) = node_cost(host, side, starts[i], ends[j]);
            if costs_opt.is_some() {
                last_costs = costs_opt;
            }
            let c = (c0 + start_cost[i]) + end_cost[j];
            if lt_or_unordered(c, best_cost) {
                best_cost = c;
            }
        }
    }

    (best_cost, last_costs)
}

/// Returns the position cost for `side`, replaced by `side = 1` when `other * 10.0 < cost`.
pub fn position_cost_best<H: PositionRouteHost + ?Sized>(
    host: &mut H,
    side: usize,
    from: PositionId,
    to: PositionId,
    snap_eps: f64,
) -> (f64, Option<Vec<f64>>) {
    let (mut cost, costs0) = position_cost(host, side, from, to, snap_eps);
    let (other, costs1) = position_cost(host, 1, from, to, snap_eps);
    if lt_or_unordered(other * 10.0, cost) {
        cost = other;
    }
    (cost, costs1.or(costs0))
}

/// Sets or clears bit 0 (`0x01`) of `hop.dir` on each hop based on how its edge connects
/// `hop.node` to `next.node`, preserving bits `1..15`.
///
/// Invokes `on_duplicate_edge(hops)` when `hops[i].edge == hops[i + 1].edge` and
/// `on_error(err, hops)` on sequence mismatches, passing the live `hops` slice so any
/// mid-loop diagnostic dump observes the already-updated `dir` bits of `hops[0..i]`.
pub fn orient_hops(
    hops: &mut [Hop],
    mut edge_endpoints: impl FnMut(i32) -> EdgeEndpoints,
    mut on_duplicate_edge: impl FnMut(&[Hop]),
    mut on_error: impl FnMut(RoadError, &[Hop]),
) {
    let len = hops.len();
    for i in 0..len {
        let edge = hops[i].edge;
        if edge < 0 {
            break;
        }
        if i + 1 >= len {
            break;
        }
        let node = hops[i].node;
        let next_node = hops[i + 1].node;
        if edge == hops[i + 1].edge {
            on_duplicate_edge(hops);
        }
        let ep = edge_endpoints(edge);
        if ep.from_node == node {
            if ep.to_node != next_node {
                on_error(RoadError::IncorrectHops10, hops);
            }
            hops[i].dir &= !1;
        } else if ep.from_node == next_node {
            if ep.to_node != node {
                on_error(RoadError::IncorrectHops11, hops);
            }
            hops[i].dir |= 1;
        } else {
            on_error(RoadError::IncorrectHops12, hops);
        }
    }
}

/// Computes the sharpest turn cosine along `hops` (`1.0` if fewer than 2 edged hops).
///
/// `edge_tangent(edge, at_end)` returns the edge tangent at start (`at_end == false`) or
/// end (`at_end == true`). Uses [`openkor_math::safe_sqrt`] and exact retail associativity.
pub fn min_turn_cos(hops: &[Hop], mut edge_tangent: impl FnMut(i32, bool) -> DVec3) -> f64 {
    let mut min_cos = 1.0_f64;
    if hops.len() < 2 {
        return min_cos;
    }
    for pair in hops.windows(2) {
        let a = pair[0];
        let b = pair[1];
        if a.edge < 0 || b.edge < 0 {
            break;
        }
        let (ax, ay, az) = if (a.dir & 1) != 0 {
            let t = edge_tangent(a.edge, false);
            (-t.x, -t.y, -t.z)
        } else {
            let t = edge_tangent(a.edge, true);
            (t.x, t.y, t.z)
        };
        let (bx, by, bz) = if (b.dir & 1) != 0 {
            let t = edge_tangent(b.edge, true);
            (-t.x, -t.y, -t.z)
        } else {
            let t = edge_tangent(b.edge, false);
            (t.x, t.y, t.z)
        };
        let inv = 1.0 / safe_sqrt((ay * ay + az * az) + ax * ax);
        let nax = inv * ax;
        let nay = ay * inv;
        let naz = az * inv;
        let invb = 1.0 / safe_sqrt((by * by + bz * bz) + bx * bx);
        let c = (bz * invb * naz + by * invb * nay) + bx * invb * nax;
        if min_cos > c {
            min_cos = c;
        }
    }
    min_cos
}

/// Pure-Rust UTF-8 edge formatting matching `Road_PrintEdge`.
pub fn format_edge_line(edge_info: Option<(u32, &str, &str, &str)>) -> String {
    match edge_info {
        None => "(NULL)\n".to_string(),
        Some((first_obj_id, from_name, edge_name, to_name)) => {
            format!(" 0x{first_obj_id:x} ( {from_name} <- {edge_name} -> {to_name} )\n")
        }
    }
}

/// Pure-Rust UTF-8 route dump matching `Road_PrintHops`.
///
/// Sign-extends `hop.dir` (`i16 -> i32 -> u32`) for `{:x}` to match C's `(int)h->dir` `%x`.
pub fn format_hops<'a>(
    hops: &[Hop],
    mut node_name: impl FnMut(i32) -> &'a str,
    mut edge_info: impl FnMut(i32) -> Option<(u32, &'a str, &'a str, &'a str)>,
) -> String {
    let mut out = String::new();
    for hop in hops {
        let dir_u32 = i32::from(hop.dir) as u32;
        let _ = write!(out, "{} {:x} ", node_name(hop.node), dir_u32);
        let info = if hop.edge >= 0 {
            edge_info(hop.edge)
        } else {
            None
        };
        out.push_str(&format_edge_line(info));
    }
    out
}

/// Pure-Rust owned road graph and route-table container for headless simulation and tests.
#[derive(Debug, Clone, Default)]
pub struct RoadGraph {
    pub node_edges: Vec<[Vec<i32>; 2]>,
    pub node_flags: Vec<u32>,
    pub edges: Vec<EdgeEndpoints>,
    pub edge_costs: Vec<[[f64; 2]; 2]>,
    pub route_tables: [Vec<Vec<u8>>; 2],
    pub node_costs: Vec<f64>,
    pub errors: Vec<RoadError>,
}

impl RoadGraph {
    /// Creates an empty graph with `node_count` nodes and initialized route tables (`255`).
    pub fn new(node_count: usize) -> Self {
        Self {
            node_edges: vec![[Vec::new(), Vec::new()]; node_count],
            node_flags: vec![0; node_count],
            edges: Vec::new(),
            edge_costs: Vec::new(),
            route_tables: [
                vec![vec![ROUTE_UNKNOWN; node_count]; node_count],
                vec![vec![ROUTE_UNKNOWN; node_count]; node_count],
            ],
            node_costs: vec![NO_ROUTE_COST; node_count],
            errors: Vec::new(),
        }
    }

    /// Adds a directed/bidirectional edge between `from_node` and `to_node` with per-`(dir, side)` costs.
    pub fn add_edge(&mut self, from_node: i32, to_node: i32, costs: [[f64; 2]; 2]) -> i32 {
        let id = self.edges.len() as i32;
        self.edges.push(EdgeEndpoints { from_node, to_node });
        self.edge_costs.push(costs);
        self.node_edges[from_node as usize][0].push(id);
        self.node_edges[to_node as usize][1].push(id);
        id
    }

    /// Resets all route tables for `side` to `ROUTE_UNKNOWN` (`255`) for nodes without flag `8`.
    pub fn reset_side(&mut self, side: usize) {
        let count = self.node_edges.len();
        for (i, row) in self.route_tables[side].iter_mut().enumerate() {
            if (self.node_flags[i] & 8) != 0 {
                row.clear();
            } else {
                row.clear();
                row.resize(count, ROUTE_UNKNOWN);
            }
        }
    }

    /// Resets `node_costs` to [`NO_ROUTE_COST`] and resets both sides' route tables.
    pub fn reset_costs(&mut self) {
        self.node_costs.fill(NO_ROUTE_COST);
        self.reset_side(0);
        self.reset_side(1);
    }
}

impl RoadGraphHost for RoadGraph {
    fn node_count(&self) -> u32 {
        self.node_edges.len() as u32
    }

    fn node_edge_count(&self, node: i32, dir: usize) -> u32 {
        self.node_edges[node as usize][dir].len() as u32
    }

    fn node_edge_at(&self, node: i32, dir: usize, slot: u32) -> i32 {
        self.node_edges[node as usize][dir][slot as usize]
    }

    fn edge_endpoints(&self, edge: i32) -> EdgeEndpoints {
        self.edges[edge as usize]
    }

    fn route_table_get(&self, node: i32, side: usize, target: i32) -> u8 {
        self.route_tables[side][node as usize][target as usize]
    }

    fn route_table_set(&mut self, node: i32, side: usize, target: i32, code: u8) {
        self.route_tables[side][node as usize][target as usize] = code;
    }

    fn edge_cost(&mut self, side: usize, edge: i32, dir: usize) -> f64 {
        self.edge_costs[edge as usize][dir][side]
    }

    fn report_error(&mut self, err: RoadError) {
        self.errors.push(err);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_graph() -> RoadGraph {
        // 0 --(e0:10/5)--> 1 --(e1:10/5)--> 3
        // 0 --(e2:15/1)--> 2 --(e3:5/1)-->  3
        // Node 4 is disconnected.
        let mut g = RoadGraph::new(5);
        g.add_edge(0, 1, [[10.0, 5.0], [10.0, 5.0]]);
        g.add_edge(1, 3, [[10.0, 5.0], [10.0, 5.0]]);
        g.add_edge(0, 2, [[15.0, 1.0], [15.0, 1.0]]);
        g.add_edge(2, 3, [[5.0, 1.0], [5.0, 1.0]]);
        g
    }

    #[test]
    fn dijkstra_tie_breaking_caching_and_intermediate_store() {
        let mut g = sample_graph();
        // Both 0->1->3 and 0->2->3 cost 20.0 on side 0; node 1 precedes node 2 in ascending `open`.
        let r1 = find_route(&mut g, 0, 0, 3);
        assert_eq!(r1.cost, 20.0);
        assert_eq!(
            r1.hops.iter().map(|h| (h.node, h.edge)).collect::<Vec<_>>(),
            vec![(0, 0), (1, 1), (3, -1)]
        );
        assert!(r1.computed_costs.is_some());
        // Cached hit must NOT return `computed_costs`.
        let r2 = find_route(&mut g, 0, 0, 3);
        assert_eq!(r2.hops, r1.hops);
        assert_eq!(r2.cost, 20.0);
        assert!(r2.computed_costs.is_none());

        // Intermediate 3-hop store_route without `u`: search 0 -> 4 along 0 -> 1 -> 2 -> 3 (cost 1 each),
        // with 4 unreachable. When node 2 is popped, `routes[2]` is [0->1, 1->2] (does NOT contain 2),
        // so `0 -> 1` IS stored via intermediate store_route, while `0 -> 2` and `1 -> 2` are NOT!
        let mut g3 = RoadGraph::new(5);
        g3.add_edge(0, 1, [[1.0, 1.0], [1.0, 1.0]]);
        g3.add_edge(1, 2, [[1.0, 1.0], [1.0, 1.0]]);
        g3.add_edge(2, 3, [[1.0, 1.0], [1.0, 1.0]]);
        // Search 0 -> 3: popping node 2 calls store_route([Hop(0,e0), Hop(1,e1)]) caching 0->1,
        // NOT 0->2 (since node 2 is not pushed until popped as `to`), then popping 3 caches 0->1,2,3!
        // To observe intermediate-only state before reaching a target, search to unreachable node 4,
        // where node 2 is popped (caches 0->1) and node 3 is popped (caches 0->1, 0->2, 1->2), while 0->3 stays unknown!
        let r3 = find_route(&mut g3, 0, 0, 4);
        assert!(r3.hops.is_empty());
        assert_eq!(g3.route_table_get(0, 0, 1), 0);
        assert_eq!(g3.route_table_get(0, 0, 2), 0);
        assert_eq!(g3.route_table_get(1, 0, 2), 0);
        assert_eq!(g3.route_table_get(0, 0, 3), ROUTE_UNKNOWN);
        assert_eq!(g3.route_table_get(1, 0, 3), ROUTE_UNKNOWN);
        assert_eq!(g3.route_table_get(2, 0, 3), ROUTE_UNKNOWN);
    }

    #[test]
    fn road_graph_reset_side_respects_no_table_flag_and_format_edge_line() {
        let mut g = RoadGraph::new(3);
        g.node_flags[1] = 8;
        g.route_table_set(0, 0, 2, 7);
        g.node_costs[0] = 5.0;
        g.reset_costs();
        assert_eq!(g.node_costs[0], NO_ROUTE_COST);
        assert_eq!(g.route_tables[0][0], vec![ROUTE_UNKNOWN; 3]);
        assert!(g.route_tables[0][1].is_empty());
        assert!(g.route_tables[1][1].is_empty());

        let line = format_edge_line(Some((0x2A, "TownA", "Hwy1", "TownB")));
        assert_eq!(line, " 0x2a ( TownA <- Hwy1 -> TownB )\n");
    }

    #[test]
    fn disconnected_and_corrupt_or_cyclic_tables_are_safe() {
        let mut g = sample_graph();
        let res = find_route(&mut g, 0, 0, 4);
        assert!(res.hops.is_empty());
        assert_eq!(res.cost, NO_ROUTE_COST);
        assert_eq!(g.route_table_get(0, 0, 4), ROUTE_UNREACHABLE);

        // Self-route does not touch computed_costs.
        let self_r = find_route(&mut g, 0, 2, 2);
        assert_eq!(self_r.hops, vec![Hop::terminal(2)]);
        assert_eq!(self_r.cost, 0.0);
        assert!(self_r.computed_costs.is_none());

        // Corrupt 255 in middle of route table reports 7892/7893 and bails safely.
        g.route_table_set(0, 0, 3, 0); // 0 -> 1
        g.route_table_set(1, 0, 3, ROUTE_UNKNOWN);
        let (wh, wc) = route_waypoints(&mut g, 0, 0, 3);
        assert!(wh.is_empty());
        assert_eq!(wc, NO_ROUTE_COST);
        assert_eq!(g.errors.last(), Some(&RoadError::Waypoints7892));
        assert_eq!(route_cost(&mut g, 0, 0, 3), NO_ROUTE_COST);
        assert_eq!(g.errors.last(), Some(&RoadError::RouteCost7893));

        // Cycle 0 -> 1 -> 0 in route table terminates via step guard.
        g.route_table_set(0, 0, 3, 0); // edge 0 dir 0 => 1
        g.route_table_set(1, 0, 3, 0x80); // edge 0 dir 1 => 0
        assert_eq!(route_cost(&mut g, 0, 0, 3), NO_ROUTE_COST);
        let (ch, cc) = route_waypoints(&mut g, 0, 0, 3);
        assert!(ch.is_empty());
        assert_eq!(cc, NO_ROUTE_COST);
    }

    #[test]
    fn node_cost_best_applies_ten_x_side1_rule() {
        let mut g = RoadGraph::new(2);
        // Side 0 cost = 100.0, side 1 cost = 9.0 => 9.0 * 10 = 90 < 100 => picks 9.0.
        g.add_edge(0, 1, [[100.0, 9.0], [100.0, 9.0]]);
        let (c, _) = node_cost_best(&mut g, 0, 0, 1);
        assert_eq!(c, 9.0);

        // Exact boundary: 10.0 * 10.0 >= 100.0 => keeps side 0 cost (100.0).
        let mut g2 = RoadGraph::new(2);
        g2.add_edge(0, 1, [[100.0, 10.0], [100.0, 10.0]]);
        let (c2, _) = node_cost_best(&mut g2, 0, 0, 1);
        assert_eq!(c2, 100.0);
    }

    #[test]
    fn orient_hops_preserves_high_bits_syncs_mid_loop_and_continues_on_errors() {
        let edges = [
            EdgeEndpoints {
                from_node: 0,
                to_node: 1,
            },
            EdgeEndpoints {
                from_node: 2,
                to_node: 1,
            },
        ];
        // Hop 0: reverse of e1 (1 -> 2), dir starts with high bits 0x00F0 | 0 -> becomes 0x00F1.
        // Hop 1: mismatched to_node on e0 (from=0 != 2, to=1 != 0) -> triggers IncorrectHops12;
        // callback must already observe hop 0's updated `dir == 0x00F1`!
        let mut hops = vec![
            Hop::new(1, 1, 0x00F0, 0),
            Hop::new(2, 0, 0x0002, 0),
            Hop::terminal(9),
        ];
        let mut seen_dir0_on_err = None;
        let mut errs = Vec::new();
        orient_hops(
            &mut hops,
            |e| edges[e as usize],
            |_| {},
            |err, live| {
                seen_dir0_on_err = Some(live[0].dir);
                errs.push(err);
            },
        );
        assert_eq!(hops[0].dir, 0x00F1);
        assert_eq!(seen_dir0_on_err, Some(0x00F1));
        assert_eq!(hops[1].dir, 0x0002); // IncorrectHops12 leaves dir untouched
        assert_eq!(errs, vec![RoadError::IncorrectHops12]);

        // IncorrectHops11: e0 has from=0, to=1. Hop has node=9, next=0 => e.from == next_node (0),
        // e.to (1) != node (9) => fires IncorrectHops11 AND still sets bit 0 (`|= 1`)!
        let mut hops11 = vec![Hop::new(9, 0, 0x0100, 0), Hop::terminal(0)];
        let mut errs11 = Vec::new();
        orient_hops(
            &mut hops11,
            |e| edges[e as usize],
            |_| {},
            |err, _| errs11.push(err),
        );
        assert_eq!(errs11, vec![RoadError::IncorrectHops11]);
        assert_eq!(hops11[0].dir, 0x0101);
    }

    #[test]
    fn min_turn_cos_and_format_hops() {
        let hops = [Hop::new(0, 0, 0, 0), Hop::new(1, 1, 1, 0), Hop::terminal(2)];
        let cos = min_turn_cos(&hops, |edge, at_end| match (edge, at_end) {
            (0, true) => DVec3::new(2.0, 0.0, 0.0),
            (1, true) => DVec3::new(0.0, -3.0, 0.0), // negated because b.dir & 1 != 0 => (0, +3, 0)
            _ => DVec3::new(1.0, 0.0, 0.0),
        });
        assert!((cos - 0.0).abs() < 1e-12);

        let neg_hop = [Hop::new(0, -1, -2, 255)];
        let txt = format_hops(&neg_hop, |_| "N0", |_| None);
        assert_eq!(txt, "N0 fffffffe (NULL)\n");
    }

    #[test]
    fn position_routing_snapping_same_edge_and_null_error() {
        struct MockPosHost {
            g: RoadGraph,
            force_same_edge_nan: bool,
        }
        impl RoadGraphHost for MockPosHost {
            fn node_count(&self) -> u32 {
                self.g.node_count()
            }
            fn node_edge_count(&self, n: i32, d: usize) -> u32 {
                self.g.node_edge_count(n, d)
            }
            fn node_edge_at(&self, n: i32, d: usize, s: u32) -> i32 {
                self.g.node_edge_at(n, d, s)
            }
            fn edge_endpoints(&self, e: i32) -> EdgeEndpoints {
                self.g.edge_endpoints(e)
            }
            fn route_table_get(&self, n: i32, s: usize, t: i32) -> u8 {
                self.g.route_table_get(n, s, t)
            }
            fn route_table_set(&mut self, n: i32, s: usize, t: i32, c: u8) {
                self.g.route_table_set(n, s, t, c);
            }
            fn edge_cost(&mut self, s: usize, e: i32, d: usize) -> f64 {
                self.g.edge_cost(s, e, d)
            }
            fn report_error(&mut self, err: RoadError) {
                self.g.report_error(err);
            }
        }
        impl PositionRouteHost for MockPosHost {
            fn edge_priced_length(
                &mut self,
                _side: usize,
                edge: i32,
                a: PositionId,
                b: PositionId,
            ) -> f64 {
                if self.force_same_edge_nan && a.node == 2 && b.node == -1 && a.road == b.road {
                    return f64::NAN;
                }
                let ta = if a.node == self.g.edges[edge as usize].from_node {
                    0.0
                } else if a.node == self.g.edges[edge as usize].to_node {
                    1.0
                } else {
                    a.t
                };
                let tb = if b.node == self.g.edges[edge as usize].from_node {
                    0.0
                } else if b.node == self.g.edges[edge as usize].to_node {
                    1.0
                } else {
                    b.t
                };
                (tb - ta).abs() * 10.0
            }
            fn edge_distance_between(&mut self, edge: i32, a: PositionId, b: PositionId) -> f64 {
                let ta = if a.node == self.g.edges[edge as usize].from_node {
                    0.0
                } else if a.node == self.g.edges[edge as usize].to_node {
                    1.0
                } else {
                    a.t
                };
                let tb = if b.node == self.g.edges[edge as usize].from_node {
                    0.0
                } else if b.node == self.g.edges[edge as usize].to_node {
                    1.0
                } else {
                    b.t
                };
                (tb - ta).abs() * 10.0
            }
        }

        let mut host = MockPosHost {
            g: sample_graph(),
            force_same_edge_nan: false,
        };
        // Position very close to node 0 (t = 0.005 => dist = 0.05 < 0.1) snaps to node 0!
        let near0 = PositionId::init(0, -1, 0.005);
        let at3 = PositionId::at_node(3);
        let res = find_position_route(&mut host, 0, near0, at3, DEFAULT_NODE_SNAP_EPSILON);
        assert_eq!(res.cost, 20.0);
        assert_eq!(res.hops[0].node, 0);

        // To-side snap: `to` within 0.1 of node 3 on edge 3 snaps to node 3!
        let near3 = PositionId::init(3, -1, 0.995);
        let res_to = find_position_route(
            &mut host,
            0,
            PositionId::at_node(0),
            near3,
            DEFAULT_NODE_SNAP_EPSILON,
        );
        assert_eq!(res_to.cost, 20.0);
        assert_eq!(res_to.hops.last().map(|h| h.node), Some(3));

        // Multi-edge mid-edge to mid-edge: mid E0 (0->1, t=0.6) to mid E3 (2->3, t=0.7)
        // Best via node 1 -> node 3 (cost 4 + 10 + 3 = 17.0):
        // v1[1] = (0, e0), route(1->3) = [(1, e1), (3, -1)], last.edge rewritten to e3, v2[1] = (2, -1)
        let mid_e0 = PositionId::init(0, -1, 0.6);
        let mid_e3 = PositionId::init(3, -1, 0.7);
        let multi = find_position_route(&mut host, 0, mid_e0, mid_e3, DEFAULT_NODE_SNAP_EPSILON);
        assert!((multi.cost - 17.0).abs() < 1e-12);
        assert_eq!(
            multi
                .hops
                .iter()
                .map(|h| (h.node, h.edge))
                .collect::<Vec<_>>(),
            vec![(0, 0), (1, 1), (3, 3), (2, -1)]
        );
        let (pc_multi, _) = position_cost(&mut host, 0, mid_e0, mid_e3, DEFAULT_NODE_SNAP_EPSILON);
        assert!((pc_multi - 17.0).abs() < 1e-12);

        // Same-edge mixed node (from = EdgeStart(0), to = mid of edge 0):
        let start0 = PositionId::init(0, 0, 0.0);
        let mid0 = PositionId::init(0, -1, 0.4);
        let same = find_position_route(&mut host, 0, start0, mid0, DEFAULT_NODE_SNAP_EPSILON);
        assert_eq!(same.cost, 4.0);
        assert_eq!(
            same.hops
                .iter()
                .map(|h| (h.node, h.edge))
                .collect::<Vec<_>>(),
            vec![(0, 0), (1, -1)]
        );

        // Empty-route `Waypoint_Make` fallback: same-edge direct returns NaN while `from.node == 2`
        // is disconnected from edge 0's endpoints {0, 1}, so `find_route(2, 0)` returns empty hops
        // with NO_ROUTE_COST and `lt_or_unordered(NO_ROUTE_COST, NaN)` triggers `Hop::terminal(2)`.
        let mut g_disc = RoadGraph::new(3);
        g_disc.add_edge(0, 1, [[10.0, 10.0], [10.0, 10.0]]);
        let mut disc_host = MockPosHost {
            g: g_disc,
            force_same_edge_nan: true,
        };
        let p_a = PositionId::init(0, 2, 0.3);
        let p_b = PositionId::init(0, -1, 0.7);
        let fb = find_position_route(&mut disc_host, 0, p_a, p_b, DEFAULT_NODE_SNAP_EPSILON);
        assert_eq!(fb.cost, NO_ROUTE_COST);
        assert_eq!(
            fb.hops.iter().map(|h| (h.node, h.edge)).collect::<Vec<_>>(),
            vec![(2, 0), (1, -1)]
        );

        // Null `from` with NaN `t` fires FindPositionFrom435 (level 512) without panicking.
        let mut null_nan = PositionId::nowhere();
        null_nan.t = f64::NAN;
        let bad = find_position_route(&mut host, 0, null_nan, at3, DEFAULT_NODE_SNAP_EPSILON);
        assert_eq!(bad.cost, NO_ROUTE_COST);
        assert_eq!(host.g.errors.last(), Some(&RoadError::FindPositionFrom435));
    }

    #[test]
    fn route_waypoints_reversed_side1_longest_path_self_loop_and_oob_guards() {
        // Chain of 4 nodes (0 -> 1 -> 2 -> 3): tests n - 1 = 3 edges in both directions & side 1.
        let mut g = RoadGraph::new(4);
        let e0 = g.add_edge(0, 1, [[1.0, 10.0], [2.0, 20.0]]);
        let e1 = g.add_edge(1, 2, [[3.0, 30.0], [4.0, 40.0]]);
        let e2 = g.add_edge(2, 3, [[5.0, 50.0], [6.0, 60.0]]);
        assert_eq!((e0, e1, e2), (0, 1, 2));

        // Forward n - 1 = 3 edges on side 0 (must NOT trip steps >= n cycle guard!).
        g.route_table_set(0, 0, 3, 0);
        g.route_table_set(1, 0, 3, 0);
        g.route_table_set(2, 0, 3, 0);
        let (fh, fc) = route_waypoints(&mut g, 0, 0, 3);
        assert_eq!(fc, 9.0);
        assert_eq!(
            fh,
            vec![
                Hop::new(0, 0, 0, 0),
                Hop::new(1, 1, 0, 0),
                Hop::new(2, 2, 0, 0),
                Hop::terminal(3),
            ]
        );

        // Reversed n - 1 = 3 edges (3 -> 2 -> 1 -> 0) on side 1 using bit 7 (`0x80 | slot`).
        g.route_table_set(3, 1, 0, 0x80);
        g.route_table_set(2, 1, 0, 0x80);
        g.route_table_set(1, 1, 0, 0x80);
        let (rh, rc) = route_waypoints(&mut g, 1, 3, 0);
        assert_eq!(rc, 120.0);
        assert_eq!(
            rh,
            vec![
                Hop::new(3, 2, 0, 0x80),
                Hop::new(2, 1, 0, 0x80),
                Hop::new(1, 0, 0, 0x80),
                Hop::terminal(0),
            ]
        );

        // Initial 127 and mid-path 127 return empty + NO_ROUTE_COST without error.
        g.errors.clear();
        g.route_table_set(0, 0, 2, ROUTE_UNREACHABLE);
        assert_eq!(
            route_waypoints(&mut g, 0, 0, 2),
            (Vec::new(), NO_ROUTE_COST)
        );
        g.route_table_set(0, 0, 2, 0);
        g.route_table_set(1, 0, 2, ROUTE_UNREACHABLE);
        assert_eq!(
            route_waypoints(&mut g, 0, 0, 2),
            (Vec::new(), NO_ROUTE_COST)
        );
        assert!(g.errors.is_empty());

        // Corrupt OOB slot, OOB from/to, and OOB edge endpoint bail safely without panicking.
        g.route_table_set(0, 0, 1, 5); // node 0 only has 1 edge in dir 0
        assert_eq!(
            route_waypoints(&mut g, 0, 0, 1),
            (Vec::new(), NO_ROUTE_COST)
        );
        assert_eq!(
            route_waypoints(&mut g, 0, -1, 1),
            (Vec::new(), NO_ROUTE_COST)
        );
        assert_eq!(
            route_waypoints(&mut g, 0, 0, 99),
            (Vec::new(), NO_ROUTE_COST)
        );

        let mut g_bad_next = RoadGraph::new(2);
        g_bad_next.edges.push(EdgeEndpoints {
            from_node: 0,
            to_node: 99,
        });
        g_bad_next.edge_costs.push([[1.0, 1.0], [1.0, 1.0]]);
        g_bad_next.node_edges[0][0].push(0);
        g_bad_next.route_table_set(0, 0, 1, 0);
        assert_eq!(
            route_waypoints(&mut g_bad_next, 0, 0, 1),
            (Vec::new(), NO_ROUTE_COST)
        );

        // from == to: 127 returns unreachable; a 1-edge self-loop produces 2 hops (node + terminal).
        let mut g_self = RoadGraph::new(2);
        let self_edge = g_self.add_edge(0, 0, [[7.5, 7.5], [7.5, 7.5]]);
        g_self.route_table_set(0, 0, 0, ROUTE_UNREACHABLE);
        assert_eq!(
            route_waypoints(&mut g_self, 0, 0, 0),
            (Vec::new(), NO_ROUTE_COST)
        );
        g_self.route_table_set(0, 0, 0, 0);
        assert_eq!(
            route_waypoints(&mut g_self, 0, 0, 0),
            (vec![Hop::new(0, self_edge, 0, 0), Hop::terminal(0)], 7.5)
        );
    }

    /// Verbatim retail `O(V^2)` reference `find_route` for differential parity tests.
    fn reference_find_route<H: RoadGraphHost + ?Sized>(
        host: &mut H,
        side: usize,
        from: i32,
        to: i32,
    ) -> FindRouteResult {
        if from == -1 {
            host.report_error(RoadError::FindRouteFrom435);
        }
        if to == -1 {
            host.report_error(RoadError::FindRouteTo436);
        }
        if from == to {
            return FindRouteResult {
                hops: vec![Hop::terminal(from)],
                cost: 0.0,
                computed_costs: None,
            };
        }
        let n = host.node_count();
        if from < 0 || (from as u32) >= n || to < 0 || (to as u32) >= n {
            return FindRouteResult {
                hops: Vec::new(),
                cost: NO_ROUTE_COST,
                computed_costs: None,
            };
        }
        if host.route_table_get(from, side, to) != ROUTE_UNKNOWN {
            let (hops, cost) = route_waypoints(host, side, from, to);
            return FindRouteResult {
                hops,
                cost,
                computed_costs: None,
            };
        }

        let count = n as usize;
        let mut routes: Vec<Vec<Hop>> = vec![Vec::new(); count];
        let mut costs: Vec<f64> = vec![NO_ROUTE_COST; count];
        let mut open: Vec<i32> = (0..n as i32).collect();
        let mut done: Vec<bool> = vec![false; count];

        let start = from as usize;
        done[start] = true;
        costs[start] = 0.0;

        while !open.is_empty() {
            let mut best_pos = 0usize;
            for pos in 1..open.len() {
                if costs[open[pos] as usize] < costs[open[best_pos] as usize] {
                    best_pos = pos;
                }
            }
            let u = open[best_pos];
            let u_idx = u as usize;
            if ge_or_unordered(costs[u_idx], NO_ROUTE_COST) {
                mark_unknown(host, side, from, to);
                return FindRouteResult {
                    hops: Vec::new(),
                    cost: NO_ROUTE_COST,
                    computed_costs: Some(costs),
                };
            }
            if u == to {
                routes[u_idx].push(Hop::terminal(to));
                let final_cost = costs[u_idx];
                store_route(host, side, &routes[u_idx]);
                let hops = if final_cost < NO_ROUTE_COST {
                    std::mem::take(&mut routes[u_idx])
                } else {
                    Vec::new()
                };
                return FindRouteResult {
                    hops,
                    cost: final_cost,
                    computed_costs: Some(costs),
                };
            }
            open.remove(best_pos);
            done[u_idx] = true;
            store_route(host, side, &routes[u_idx]);

            for k in 0..2 {
                let edge_cnt = host.node_edge_count(u, k);
                for slot in 0..edge_cnt {
                    let edge = host.node_edge_at(u, k, slot);
                    let ep = host.edge_endpoints(edge);
                    let nb = if (k ^ 1) != 0 {
                        ep.to_node
                    } else {
                        ep.from_node
                    };
                    if nb < 0 || (nb as u32) >= n {
                        continue;
                    }
                    let nb_idx = nb as usize;
                    if done[nb_idx] {
                        continue;
                    }
                    let c = host.edge_cost(side, edge, k) + costs[u_idx];
                    if ge_or_unordered(c, costs[nb_idx]) {
                        continue;
                    }
                    costs[nb_idx] = c;
                    let mut next_route = routes[u_idx].clone();
                    let code = ((k as u8) << 7) | ((slot as u8) & 127);
                    next_route.push(Hop::new(u, edge, 0, code));
                    routes[nb_idx] = next_route;
                }
            }
        }

        FindRouteResult {
            hops: Vec::new(),
            cost: 0.0,
            computed_costs: Some(costs),
        }
    }

    fn assert_find_route_parity(
        g_opt: &mut RoadGraph,
        g_ref: &mut RoadGraph,
        side: usize,
        from: i32,
        to: i32,
    ) {
        let opt = find_route(g_opt, side, from, to);
        let reference = reference_find_route(g_ref, side, from, to);
        assert_eq!(opt.hops, reference.hops, "hops mismatch ({from} -> {to})");
        assert_eq!(
            opt.cost.to_bits(),
            reference.cost.to_bits(),
            "cost bits mismatch ({from} -> {to})"
        );
        let opt_costs: Option<Vec<u64>> = opt
            .computed_costs
            .map(|v| v.into_iter().map(f64::to_bits).collect());
        let ref_costs: Option<Vec<u64>> = reference
            .computed_costs
            .map(|v| v.into_iter().map(f64::to_bits).collect());
        assert_eq!(
            opt_costs, ref_costs,
            "computed_costs bits mismatch ({from} -> {to})"
        );
        assert_eq!(
            g_opt.route_tables, g_ref.route_tables,
            "route_tables mismatch ({from} -> {to})"
        );
        assert_eq!(
            g_opt.errors, g_ref.errors,
            "errors mismatch ({from} -> {to})"
        );
    }

    #[test]
    fn heap_entry_normalizes_negative_zero_and_breaks_ties_by_ascending_node() {
        assert_eq!(HeapEntry::new(-0.0, 1), HeapEntry::new(0.0, 1));
        assert!(HeapEntry::new(-0.0, 2) < HeapEntry::new(0.0, 1));

        let mut heap = BinaryHeap::new();
        for (cost, node) in [
            (5.0, 0),
            (-0.0, 4),
            (0.0, 2),
            (-1.0, 5),
            (f64::NEG_INFINITY, 3),
            (f64::NEG_INFINITY, 1),
        ] {
            heap.push(HeapEntry::new(cost, node));
        }
        let popped: Vec<i32> = std::iter::from_fn(|| heap.pop().map(|e| e.node)).collect();
        assert_eq!(popped, vec![1, 3, 5, 2, 4, 0]);
    }

    #[test]
    fn find_route_differential_parity_adversarial_and_seeded_random_graphs() {
        // 1. Empty graph and out-of-range / self queries.
        let mut empty_opt = RoadGraph::new(0);
        let mut empty_ref = empty_opt.clone();
        for (from, to) in [(-1, 0), (0, -1), (-1, -1), (0, 0), (0, 1)] {
            assert_find_route_parity(&mut empty_opt, &mut empty_ref, 0, from, to);
        }

        // 2. Adversarial graph: ties, -0.0/+0.0, zero & negative weights, -inf ties,
        //    -inf + +inf => NaN, NaN/+inf/NO_ROUTE_COST edges, parallel edges, self-loops,
        //    pre-populated partial route table entries, and disconnected node 7.
        let mut adv = RoadGraph::new(8);
        adv.add_edge(0, 0, [[0.0, -5.0], [0.0, -5.0]]); // self-loop at start
        adv.add_edge(0, 2, [[5.0, f64::NEG_INFINITY], [5.0, 1.0]]);
        adv.add_edge(0, 1, [[5.0, f64::NEG_INFINITY], [5.0, 1.0]]); // ties with node 2
        adv.add_edge(1, 3, [[-0.0, f64::INFINITY], [1.0, 1.0]]); // -inf + +inf => NaN on side 1
        adv.add_edge(2, 3, [[0.0, 2.0], [1.0, 1.0]]);
        adv.add_edge(2, 3, [[0.0, 2.0], [1.0, 1.0]]); // parallel equal cost
        adv.add_edge(2, 3, [[-2.0, 1.0], [1.0, 1.0]]); // parallel strictly cheaper
        adv.add_edge(3, 4, [[f64::NAN, 3.0], [f64::MAX, 3.0]]);
        adv.add_edge(3, 5, [[1.0, -3.0], [1.0, -3.0]]);
        adv.add_edge(5, 6, [[NO_ROUTE_COST, 1.0], [f64::INFINITY, 1.0]]);
        adv.add_edge(5, 4, [[-4.0, 1.0], [2.0, 1.0]]);
        // Pre-seed untouched and touched cells to confirm identical overwrite/retention behavior.
        adv.route_table_set(6, 0, 7, 42);
        adv.route_table_set(0, 0, 1, 99);

        let mut adv_opt = adv.clone();
        let mut adv_ref = adv;
        for &(side, from, to) in &[
            (0, 0, 4),
            (0, 0, 7),
            (0, 1, 4),
            (1, 0, 4),
            (1, 0, 6),
            (1, 0, 7),
            (0, 4, 0),
        ] {
            assert_find_route_parity(&mut adv_opt, &mut adv_ref, side, from, to);
        }

        // 3. Seeded deterministic random graphs with multi-query shared route tables.
        let mut rng: u64 = 0x5EED_F1AD_D147_0001;
        let mut next_u64 = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };

        let weight_pool = [
            0.0,
            -0.0,
            1.0,
            2.0,
            3.0,
            5.0,
            -1.0,
            -2.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            NO_ROUTE_COST,
        ];

        for graph_idx in 0..60 {
            let n = 2 + (next_u64() as usize % 20);
            let mut g_base = RoadGraph::new(n);
            let edge_count = (n / 2) + (next_u64() as usize % (n * 3));
            for _ in 0..edge_count {
                let a = (next_u64() as usize % n) as i32;
                let b = (next_u64() as usize % n) as i32;
                let pick = |v: u64| {
                    if graph_idx % 3 == 0 {
                        weight_pool[(v as usize) % weight_pool.len()]
                    } else {
                        ((v % 7) as f64) * 0.5
                    }
                };
                let c00 = pick(next_u64());
                let c01 = pick(next_u64());
                let c10 = pick(next_u64());
                let c11 = pick(next_u64());
                g_base.add_edge(a, b, [[c00, c01], [c10, c11]]);
            }

            let mut g_opt = g_base.clone();
            let mut g_ref = g_base;
            for _ in 0..12 {
                let side = (next_u64() & 1) as usize;
                let from = (next_u64() as usize % n) as i32;
                let to = (next_u64() as usize % n) as i32;
                assert_find_route_parity(&mut g_opt, &mut g_ref, side, from, to);
            }
        }
    }

    #[test]
    fn find_route_writes_each_route_table_cell_at_most_once() {
        use std::collections::BTreeMap;

        struct CountingHost {
            inner: RoadGraph,
            writes: BTreeMap<(i32, usize, i32), usize>,
        }

        impl RoadGraphHost for CountingHost {
            fn node_count(&self) -> u32 {
                self.inner.node_count()
            }
            fn node_edge_count(&self, node: i32, dir: usize) -> u32 {
                self.inner.node_edge_count(node, dir)
            }
            fn node_edge_at(&self, node: i32, dir: usize, slot: u32) -> i32 {
                self.inner.node_edge_at(node, dir, slot)
            }
            fn edge_endpoints(&self, edge: i32) -> EdgeEndpoints {
                self.inner.edge_endpoints(edge)
            }
            fn route_table_get(&self, node: i32, side: usize, target: i32) -> u8 {
                self.inner.route_table_get(node, side, target)
            }
            fn route_table_set(&mut self, node: i32, side: usize, target: i32, code: u8) {
                *self.writes.entry((node, side, target)).or_insert(0) += 1;
                self.inner.route_table_set(node, side, target, code);
            }
            fn edge_cost(&mut self, side: usize, edge: i32, dir: usize) -> f64 {
                self.inner.edge_cost(side, edge, dir)
            }
            fn report_error(&mut self, err: RoadError) {
                self.inner.report_error(err);
            }
        }

        // Deep chain with branching subtrees sharing ancestors (0->1->2->3->4, 2->5->6, 3->7->8)
        // plus disconnected node 9.
        let mut g = RoadGraph::new(10);
        for &(a, b, w) in &[
            (0, 1, 1.0),
            (1, 2, 1.0),
            (2, 3, 1.0),
            (3, 4, 1.0),
            (2, 5, 1.0),
            (5, 6, 1.0),
            (3, 7, 1.0),
            (7, 8, 1.0),
            (2, 7, 10.0), // suboptimal cross-edge
        ] {
            g.add_edge(a, b, [[w, w], [w, w]]);
        }

        // Case A: unreachable target 9 settles the entire connected component.
        let mut host_a = CountingHost {
            inner: g.clone(),
            writes: BTreeMap::new(),
        };
        let mut ref_a = g.clone();
        let res_a = find_route(&mut host_a, 0, 0, 9);
        let ref_res_a = reference_find_route(&mut ref_a, 0, 0, 9);
        assert_eq!(res_a.hops, ref_res_a.hops);
        assert_eq!(host_a.inner.route_tables, ref_a.route_tables);
        assert!(!host_a.writes.is_empty());
        for (&cell, &count) in &host_a.writes {
            assert_eq!(
                count, 1,
                "cell {cell:?} written {count} times during unreachable search"
            );
        }
        // Unsettled leaves (4, 6, 8) must remain ROUTE_UNKNOWN as targets.
        for leaf in [4, 6, 8] {
            assert_eq!(host_a.inner.route_table_get(0, 0, leaf), ROUTE_UNKNOWN);
        }

        // Case B: reachable deep target 8.
        let mut host_b = CountingHost {
            inner: g.clone(),
            writes: BTreeMap::new(),
        };
        let mut ref_b = g;
        let res_b = find_route(&mut host_b, 0, 0, 8);
        let ref_res_b = reference_find_route(&mut ref_b, 0, 0, 8);
        assert_eq!(res_b.hops, ref_res_b.hops);
        assert_eq!(res_b.cost.to_bits(), ref_res_b.cost.to_bits());
        assert_eq!(host_b.inner.route_tables, ref_b.route_tables);
        for (&cell, &count) in &host_b.writes {
            assert_eq!(
                count, 1,
                "cell {cell:?} written {count} times during reachable search"
            );
        }
    }
}
