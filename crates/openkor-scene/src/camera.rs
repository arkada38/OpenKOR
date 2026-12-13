//! Pure-Rust headless camera controllers (`WobCamera` / `TvCamera`,
//! `WobChase` / `ChaseCamera`), scene occlusion sweeps (`Object_TraceRay`,
//! `Cam_AvoidObjects`), persistent turn hysteresis (`CamAvoidState`), and
//! pyramid FOV math (`Pyramid_SetSize`).
//!
//! Strictly Layer 2 headless (`#![forbid(unsafe_code)]`, zero global state,
//! zero GPU/UI dependencies). All camera outputs keep `(prev, curr)`
//! [`DynamicPoseSlot`] pairs for Stage 5 render interpolation.

use openkor_math::{Mat3x4, Vec3, safe_acos};

use crate::graph::{SceneGraph, SceneNodeKind, WayPath};
use crate::ids::NodeId;
use crate::spatial::{QueryFlags, SpatialQuery, TerrainCollisionHook, cast_ray_node};
use crate::transform::DynamicPoseSlot;

// Exact retail IEEE-754 constants from `src/truck/world_objects.cpp`.
const HALF_PI: f64 = f64::from_bits(0x3ff9_21fb_4d12_d84a);
const PI: f64 = f64::from_bits(0x4009_21fb_4d12_d84a);
const NEG_PI: f64 = f64::from_bits(0xc009_21fb_4d12_d84a);
const TWO_PI: f64 = f64::from_bits(0x4019_21fb_4d12_d84a);
const NEG_HALF_PI: f64 = f64::from_bits(0xbff9_21fb_4d12_d84a);

const TRACE_RADIUS: f32 = f32::from_bits(0x3e99_999a); // 0.3f
const PUSHOUT_SCALE: f32 = f32::from_bits(0x3f81_47ae); // 1.01f
const AVOID_CARDINAL_EPS: f64 = f64::from_bits(0x3fa0_15bf_8d7c_b363); // ~0.0314159
const AVOID_TILT_STEP: f64 = f64::from_bits(0x3fb4_1b2f_70db_e03b); // ~0.0785398
const AVOID_YAW_STEP: f64 = f64::from_bits(0x3fc4_1b2f_70db_e03b); // ~0.1570796
const AVOID_NORMAL_Z_THRESH: f64 = 0.75;

const FOLLOW_LAG_X: f64 = 0.92;
const FOLLOW_LAG_YZ: f64 = 0.97;
const FOLLOW_DONE_DIST: f64 = f64::from_bits(0x3fb9_9999_9999_999a); // 0.1
const CIRCLE_FREQ: f64 = 0.05;
const CIRCLE_SPEED: f64 = 0.314_159_265_358_979_3;
const CIRCLE_PITCH_RATIO: f64 = 1.0 / 3.0;
const TRACKSIDE_RADIUS: f32 = 20.0;

const CHASE_MAX_DT: f64 = f64::from_bits(0x3fd3_3333_3333_3333); // 0.3
const CHASE_MIN_K: f64 = f64::from_bits(0x3ee4_f8b5_88e3_68f1); // 1e-5
const CHASE_POW_RATE: f64 = 10.0;
const CHASE_ZOOM_SPEED: f64 = 15.0;
const CHASE_ORBIT_SPEED: f64 = f64::from_bits(0x3ff0_c152_3361_e586); // pi/3

const AXIS_Y: Vec3 = Vec3::new(0.0, 1.0, 0.0);

/// Wraps angle into `[-pi, pi]` matching retail `Angle_F2Pi`.
fn wrap_angle_pi(mut a: f32) -> f32 {
    if !a.is_finite() {
        return 0.0;
    }
    while f64::from(a) > PI {
        a = (f64::from(a) - TWO_PI) as f32;
    }
    while f64::from(a) < NEG_PI {
        a = (f64::from(a) + TWO_PI) as f32;
    }
    a
}

/// Retail `Matrix_FromPose(x, y, z, yaw, pitch, roll)` matching `vecmath.cpp`.
#[must_use]
pub fn matrix_from_pose(x: f64, y: f64, z: f64, yaw: f64, pitch: f64, roll: f64) -> Mat3x4 {
    let t = Mat3x4::translation(Vec3::new(x as f32, y as f32, z as f32));
    let rz = Mat3x4::rotation_z(yaw as f32);
    // Retail `Matrix_FromPose` (`vecmath.cpp`) negates pitch so positive `pol` pitches downward.
    let rx = Mat3x4::rotation_x((-pitch) as f32);
    let ry = Mat3x4::rotation_y(roll as f32);
    ry.mul_mat(&rx).mul_mat(&rz).mul_mat(&t)
}

/// Retail `Pyramid_SetSize` (`world_objects.cpp:522-535`) FOV calculation.
///
/// Returns `(fov_w, fov_h)` for the active camera mode, configured `xpyramid`
/// value (default `1.6` when `< 0.0`), and viewport `(width, height)`.
#[must_use]
pub fn compute_pyramid_fov(
    camera_mode_nonzero: bool,
    xpyramid: f64,
    viewport_width: u32,
    viewport_height: u32,
) -> (f32, f32) {
    let fov_h = if camera_mode_nonzero {
        2.0_f32
    } else if xpyramid >= 0.0 {
        xpyramid as f32
    } else {
        1.6_f32
    };
    let fov_w = if viewport_width > 0 {
        (f64::from(viewport_height) * f64::from(fov_h) / f64::from(viewport_width)) as f32
    } else {
        fov_h
    };
    (fov_w, fov_h)
}

/// Persistent cross-frame turn hysteresis state for [`cam_avoid_objects`]
/// (replaces retail globals `g_cv67e188` / `g_cv67e18c`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CamAvoidState {
    pub turn_positive: bool,
}

/// Layer-2-clean context for `Car_AskNear` (`world_objects.cpp:538-568`) queries.
#[derive(Debug, Clone, Copy, Default)]
pub struct CamNearContext<'a> {
    /// Up to 6 nearby dynamic entity nodes tested before room geometry.
    pub neighbor_nodes: &'a [NodeId],
    /// Optional `owner_tag` excluded from instance hits (e.g. player trailer).
    pub ignore_owner_tag: Option<u32>,
}

/// Recursively searches `root`'s subtree for a node matching `target_name` (`Scene_FindObject`).
fn find_in_subtree(
    graph: &SceneGraph,
    root: NodeId,
    target_name: &str,
    depth: usize,
) -> Option<NodeId> {
    if depth >= 64 {
        return None;
    }
    let node = graph.node(root)?;
    if node.name == target_name {
        return Some(root);
    }
    for slot in &node.slots {
        for &cid in slot {
            if let Some(found) = find_in_subtree(graph, cid, target_name, depth + 1) {
                return Some(found);
            }
        }
    }
    None
}

/// Retail `Model_FindPart2` (`"obj" + &room.name[4..]`) and `Model_FindPart1`
/// (`"road" + &room.name[4..]`, `src/truck/world.cpp:780-814`).
fn find_room_part(graph: &SceneGraph, room: NodeId, prefix: &str) -> Option<NodeId> {
    let room_node = graph.node(room)?;
    if room_node.name.len() < 4 || !room_node.name.is_char_boundary(4) {
        return None;
    }
    let target = format!("{prefix}{}", &room_node.name[4..]);
    find_in_subtree(graph, room, &target, 0)
}

/// Retail `Car_AskNear` (`world_objects.cpp:538-568`): tests neighbor nodes (flags `6`,
/// skipping any node matching `ctx.ignore_owner_tag`), room `obj*`/`road*` subtrees
/// (`Model_FindPart2`/`Model_FindPart1`, flags `6`), room portals (flags `0`), and on
/// bit-2 room transition re-tests the new room's `obj*`/`road*` subtrees (flags `6`).
fn car_ask_near(
    graph: &SceneGraph,
    room: NodeId,
    q: &mut SpatialQuery,
    ctx: CamNearContext<'_>,
    terrain: Option<&dyn TerrainCollisionHook>,
) -> u32 {
    let sweep_flags = QueryFlags(QueryFlags::SPHERE_SWEEP | QueryFlags::HIT_DYNAMIC);
    for &nid in ctx.neighbor_nodes.iter().take(6) {
        if let Some(skip_tag) = ctx.ignore_owner_tag
            && let Some(SceneNodeKind::Instance {
                owner_tag: Some(tag),
                ..
            }) = graph.node(nid).map(|n| &n.kind)
            && *tag == skip_tag
        {
            continue;
        }
        let r = cast_ray_node(graph, nid, sweep_flags, q, terrain);
        if r != 0 {
            return r;
        }
    }
    let part2 = find_room_part(graph, room, "obj");
    let part1 = find_room_part(graph, room, "road");
    if let Some(p2) = part2 {
        let r = cast_ray_node(graph, p2, sweep_flags, q, terrain);
        if r != 0 {
            return r;
        }
    }
    if let Some(p1) = part1 {
        let r = cast_ray_node(graph, p1, sweep_flags, q, terrain);
        if r != 0 {
            return r;
        }
    }
    // Fall back to direct room sweep when synthetic test rooms have no split obj*/road* subtrees.
    let room_flags = if part1.is_none() && part2.is_none() {
        sweep_flags
    } else {
        QueryFlags(0)
    };
    let r = cast_ray_node(graph, room, room_flags, q, terrain);
    if (r & 2) == 0 {
        return r;
    }
    if let Some(next_room) = q.hit.hit_room {
        let next_p2 = find_room_part(graph, next_room, "obj");
        let next_p1 = find_room_part(graph, next_room, "road");
        if let Some(p2) = next_p2 {
            let t = cast_ray_node(graph, p2, sweep_flags, q, terrain);
            if t != 0 {
                return t | r;
            }
        }
        if let Some(p1) = next_p1 {
            let t = cast_ray_node(graph, p1, sweep_flags, q, terrain);
            if t != 0 {
                return t | r;
            }
        }
    }
    r
}

/// Retail `Object_TraceRay` (`world_objects.cpp:1109-1169`).
///
/// Performs up to 10 sphere-sweep iterations (`radius = 0.3`, `flags | 2`), pushing
/// hits out by `1.01 * inv(mat).transform_point(normal * radius) + point`. On the 10th
/// hit (`i == 9`), resets to `from` and returns the original `room`.
#[must_use]
pub fn trace_ray_pushout(
    graph: &SceneGraph,
    room: NodeId,
    from: Vec3,
    to: Vec3,
    extra_flags: u32,
    ignore_owner_tag: Option<u32>,
    terrain: Option<&dyn TerrainCollisionHook>,
) -> (NodeId, Vec3, bool) {
    let mut q = SpatialQuery::new(from, to, TRACE_RADIUS);
    q.ignore_owner_tag = ignore_owner_tag;
    q.hit.hit_room = Some(room);
    let flags = QueryFlags(extra_flags | QueryFlags::SPHERE_SWEEP);
    let mut hit_any = false;

    for i in 0..10 {
        let r = cast_ray_node(graph, room, flags, &mut q, terrain);
        if (r & 1) == 0 {
            let final_room = q.hit.hit_room.unwrap_or(room);
            return (final_room, q.end_pos, hit_any);
        }
        hit_any = true;
        if i == 9 {
            return (room, q.start_pos, true);
        }
        let sc = q.radius;
        let t = Vec3::new(
            (f64::from(q.hit.normal.x) * f64::from(sc)) as f32,
            (f64::from(q.hit.normal.y) * f64::from(sc)) as f32,
            (f64::from(q.hit.normal.z) * f64::from(sc)) as f32,
        );
        // Retail `Object_TraceRay` (`world_objects.cpp:1145-1158`) transforms `t` via `inv(mat)`
        // as a point (including translation), scales by 1.01f, and adds `hit.point`.
        let inv = q.mat.inverse();
        let w = t.transform_point(&inv);
        let push = Vec3::new(
            (f64::from(w.x) * f64::from(PUSHOUT_SCALE)) as f32,
            (f64::from(w.y) * f64::from(PUSHOUT_SCALE)) as f32,
            (f64::from(w.z) * f64::from(PUSHOUT_SCALE)) as f32,
        );
        q.end_pos = Vec3::new(
            (f64::from(q.hit.point.x) + f64::from(push.x)) as f32,
            (f64::from(q.hit.point.y) + f64::from(push.y)) as f32,
            (f64::from(q.hit.point.z) + f64::from(push.z)) as f32,
        );
        q.hit.hit_room = Some(room);
        q.mat = Mat3x4::IDENTITY;
    }
    (room, q.end_pos, hit_any)
}

/// Retail NaN-mapping unit clamp (`world_objects.cpp:1045-1046`: `NaN` maps to `-1.0`).
#[inline]
fn clamp_unit_nan_neg(d: f64) -> f64 {
    if d > 1.0 {
        1.0
    } else if d < -1.0 || d.is_nan() {
        -1.0
    } else {
        d
    }
}

/// Single `Car_AskNear` probe result returned by callback-backed camera occlusion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CamProbeResult<R> {
    pub flags: u32,
    pub hit_room: R,
    pub hit_point: Vec3,
    pub hit_normal: Vec3,
    pub hit_mat: Mat3x4,
}

/// Computes `inv(mat).transform_point(hit_point + hit_normal * radius * 1.01)`
/// matching `Cam_AvoidObjects` (`world_objects.cpp:3326-3343, 3370-3382`).
fn avoid_pushout_point_raw(hit_point: Vec3, hit_normal: Vec3, radius: f32, mat: &Mat3x4) -> Vec3 {
    let k = f64::from(PUSHOUT_SCALE);
    let s = f64::from(radius);
    let p = Vec3::new(
        (f64::from(hit_point.x) + (f64::from(hit_normal.x) * s) * k) as f32,
        (f64::from(hit_point.y) + f64::from(((f64::from(hit_normal.y) * s) as f32) * (k as f32)))
            as f32,
        (f64::from(hit_point.z) + f64::from(((f64::from(hit_normal.z) * s) as f32) * (k as f32)))
            as f32,
    );
    p.transform_point(&mat.inverse())
}

/// Callback-generic retail `Cam_AvoidObjects` (`world_objects.cpp:3350-3544`).
///
/// `ask_near(room, start, end, radius, use_skip_in_room)` executes one `Car_AskNear` probe:
/// Phase 1 passes `use_skip_in_room = false` (retail only skips the trailer in the 6-slot
/// neighbor loop), while Phase 2+ passes `use_skip_in_room = true` (`q.pb120 = skip`).
#[must_use]
pub fn cam_avoid_objects_with<R: Copy, F>(
    room: R,
    car_body_mat: &Mat3x4,
    from: Vec3,
    to: Vec3,
    state: &mut CamAvoidState,
    mut ask_near: F,
) -> (R, Vec3)
where
    F: FnMut(R, Vec3, Vec3, f32, bool) -> CamProbeResult<R>,
{
    let car_origin = Vec3::new(car_body_mat.m[9], car_body_mat.m[10], car_body_mat.m[11]);
    let mut start_pos = car_origin;
    let mut end_pos = from;
    let mut cur_room = room;

    // Phase 1: push `from` out of geometry starting from `car_origin`.
    for i in 0..10 {
        let res = ask_near(room, start_pos, end_pos, TRACE_RADIUS, false);
        cur_room = res.hit_room;
        if (res.flags & 1) == 0 {
            break;
        }
        if i == 9 {
            end_pos = start_pos;
            cur_room = room;
            break;
        }
        end_pos =
            avoid_pushout_point_raw(res.hit_point, res.hit_normal, TRACE_RADIUS, &res.hit_mat);
        cur_room = room;
    }

    start_pos = end_pos;

    // Compute initial relative offset in `car_body_mat` frame.
    let inv_car = car_body_mat.inverse();
    let dx = f64::from(to.x) - f64::from(from.x);
    let dy = f64::from(to.y) - f64::from(from.y);
    let dz = f64::from(to.z) - f64::from(from.z);
    let im = &inv_car.m;
    let l = Vec3::new(
        (f64::from(im[0]) * dx + dz * f64::from(im[6]) + dy * f64::from(im[3])) as f32,
        (f64::from(im[1]) * dx + dz * f64::from(im[7]) + dy * f64::from(im[4])) as f32,
        0.0,
    );
    let lz = f64::from(im[2]) * dx + dz * f64::from(im[8]) + dy * f64::from(im[5]);
    let len = l.length();
    let nl = Vec3::new(-l.x, -l.y, 0.0).normalized();
    let c = clamp_unit_nan_neg(
        f64::from(nl.z) * f64::from(AXIS_Y.z)
            + f64::from(nl.y) * f64::from(AXIS_Y.y)
            + f64::from(nl.x) * f64::from(AXIS_Y.x),
    );
    let mut ang = safe_acos(c);
    if l.x < 0.0 {
        ang = -ang;
    }

    let mut tilt = 0.0_f64;
    let ny = (-len) as f32;
    let nz = lz as f32;
    let mut last_blocked_end = Vec3::ZERO;
    let mut hit_table = [Vec3::ZERO; 10];

    for (e, slot) in hit_table.iter_mut().enumerate() {
        let rx = Mat3x4::rotation_x(tilt as f32);
        let u = Vec3::new(0.0, ny, nz).transform_point(&rx);
        let rz = Mat3x4::rotation_z(ang as f32);
        let w = u.transform_point(&rz);
        let em = &car_body_mat.m;
        let offset = Vec3::new(
            (f64::from(w.z) * f64::from(em[6])
                + f64::from(w.y) * f64::from(em[3])
                + f64::from(w.x) * f64::from(em[0])) as f32,
            (f64::from(w.z) * f64::from(em[7])
                + f64::from(w.y) * f64::from(em[4])
                + f64::from(w.x) * f64::from(em[1])) as f32,
            (f64::from(w.z) * f64::from(em[8])
                + f64::from(w.y) * f64::from(em[5])
                + f64::from(w.x) * f64::from(em[2])) as f32,
        );
        end_pos = start_pos + offset;

        let res = ask_near(cur_room, start_pos, end_pos, TRACE_RADIUS, true);
        if (res.flags & 1) == 0 {
            if e == 0 {
                return (res.hit_room, end_pos);
            }
            // Refine from this free probe back toward `last_blocked_end`.
            let refine_start = end_pos;
            let free_room = res.hit_room;
            let mut refine_end = last_blocked_end;
            for i in 0..10 {
                let r2 = ask_near(free_room, refine_start, refine_end, TRACE_RADIUS, true);
                if (r2.flags & 1) == 0 {
                    return (r2.hit_room, refine_end);
                }
                if i == 9 {
                    return (free_room, refine_start);
                }
                refine_end =
                    avoid_pushout_point_raw(r2.hit_point, r2.hit_normal, TRACE_RADIUS, &r2.hit_mat);
            }
        }

        last_blocked_end = end_pos;
        let inv_hit = res.hit_mat.inverse();
        *slot = res.hit_point.transform_point(&inv_hit);

        if e == 9 {
            // Fallback: pick nearest recorded contact point and push out.
            let mut best_dist = (start_pos - hit_table[0]).length();
            let mut best_idx = 0;
            for (k, &pt) in hit_table.iter().enumerate().skip(1) {
                let d = (start_pos - pt).length();
                if d < best_dist {
                    best_dist = d;
                    best_idx = k;
                }
            }
            let mut fb_end = hit_table[best_idx];
            for i in 0..10 {
                let r2 = ask_near(cur_room, start_pos, fb_end, TRACE_RADIUS, true);
                if (r2.flags & 1) == 0 {
                    return (r2.hit_room, fb_end);
                }
                if i == 9 {
                    return (cur_room, start_pos);
                }
                fb_end =
                    avoid_pushout_point_raw(r2.hit_point, r2.hit_normal, TRACE_RADIUS, &r2.hit_mat);
            }
            return (cur_room, fb_end);
        }

        let world_normal = res.hit_normal.transform_dir(&inv_hit);
        let near_cardinal = ang.abs() < AVOID_CARDINAL_EPS
            || (ang - HALF_PI).abs() < AVOID_CARDINAL_EPS
            || (ang - PI).abs() < AVOID_CARDINAL_EPS
            || (ang + PI).abs() < AVOID_CARDINAL_EPS
            || (ang + HALF_PI).abs() < AVOID_CARDINAL_EPS;
        let turn = if near_cardinal {
            state.turn_positive
        } else if ang < 0.0 && ang > NEG_HALF_PI {
            true
        } else if ang <= HALF_PI {
            false
        } else {
            ang < PI
        };
        state.turn_positive = turn;

        if f64::from(world_normal.z) > AVOID_NORMAL_Z_THRESH {
            tilt -= AVOID_TILT_STEP;
        } else if f64::from(world_normal.z) < -AVOID_NORMAL_Z_THRESH {
            tilt += AVOID_TILT_STEP;
        } else if turn {
            ang += AVOID_YAW_STEP;
        } else {
            ang -= AVOID_YAW_STEP;
        }
        if ang > PI {
            ang -= TWO_PI;
        }
        if ang < NEG_PI {
            ang += TWO_PI;
        }
    }

    (cur_room, to)
}

/// Retail `Cam_AvoidObjects` (`world_objects.cpp:3350-3544`).
///
/// Steps `from` out of geometry from `car_mat` origin (up to 10 push-out iterations),
/// then probes up to 10 yaw/tilt evasion offsets from `from` to `to` while updating
/// persistent cross-frame turn hysteresis in `state`.
#[must_use]
#[allow(clippy::too_many_arguments)]
fn probe_scene_graph(
    graph: &SceneGraph,
    ctx: CamNearContext<'_>,
    terrain: Option<&dyn TerrainCollisionHook>,
    probe_room: NodeId,
    start: Vec3,
    end: Vec3,
    radius: f32,
    use_skip: bool,
) -> CamProbeResult<NodeId> {
    let mut q = SpatialQuery::new(start, end, radius);
    if use_skip {
        q.ignore_owner_tag = ctx.ignore_owner_tag;
    }
    q.hit.hit_room = Some(probe_room);
    let flags = car_ask_near(graph, probe_room, &mut q, ctx, terrain);
    CamProbeResult {
        flags,
        hit_room: q.hit.hit_room.unwrap_or(probe_room),
        hit_point: q.hit.point,
        hit_normal: q.hit.normal,
        hit_mat: q.mat,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cam_avoid_objects(
    graph: &SceneGraph,
    room: NodeId,
    car_mat: &Mat3x4,
    from: Vec3,
    to: Vec3,
    ctx: CamNearContext<'_>,
    state: &mut CamAvoidState,
    terrain: Option<&dyn TerrainCollisionHook>,
) -> (NodeId, Vec3) {
    cam_avoid_objects_with(room, car_mat, from, to, state, |r, s, e, rad, skip| {
        probe_scene_graph(graph, ctx, terrain, r, s, e, rad, skip)
    })
}

/// Retail TV/replay camera modes (`WobCamera::mode`, `0..=5`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TvCameraMode {
    /// Mode `0`: fixed local offset behind/beside car.
    #[default]
    FixedRear = 0,
    /// Mode `1`: lagged follow relative to car frame.
    CarFollow = 1,
    /// Mode `2`: variable-speed orbit around car.
    Circle = 2,
    /// Mode `3`: road-path camera hovering `+6.0` above ground, `-10.0` behind tangent.
    RoadAbove = 3,
    /// Mode `4`: road-path camera hovering `+2.0` above ground, `+8.0` ahead along tangent.
    RoadLow = 4,
    /// Mode `5`: low front or fixed trackside camera.
    Trackside = 5,
}

impl TvCameraMode {
    #[must_use]
    pub const fn from_raw(mode: i32) -> Self {
        match mode {
            1 => Self::CarFollow,
            2 => Self::Circle,
            3 => Self::RoadAbove,
            4 => Self::RoadLow,
            5 => Self::Trackside,
            _ => Self::FixedRear,
        }
    }

    /// Retail shot-cycle sequence `[2, 4, 1, 0, 3, 1]` (`ReplayCam_NextShot`).
    #[must_use]
    pub const fn next_in_cycle(self) -> Self {
        match self {
            Self::FixedRear => Self::Circle,
            Self::CarFollow => Self::RoadLow,
            Self::Circle => Self::CarFollow,
            Self::RoadAbove => Self::FixedRear,
            Self::RoadLow => Self::RoadAbove,
            Self::Trackside => Self::CarFollow,
        }
    }

    /// Shot timeout limit in seconds (`TvCamera_Update`, `world_objects.cpp:2374-2398`).
    #[must_use]
    pub const fn timeout_secs(self) -> Option<f32> {
        match self {
            Self::FixedRear => Some(7.0),
            Self::CarFollow => None,
            Self::Circle => Some(15.0),
            Self::RoadAbove | Self::RoadLow | Self::Trackside => Some(10.0),
        }
    }
}

/// Fixed trackside camera point (`g_rcPoints`/`g_rcFrames`/`g_rcNames`).
#[derive(Debug, Clone, PartialEq)]
pub struct TracksideCameraPoint {
    pub pos: Vec3,
    pub frame: Mat3x4,
    pub room_name: String,
}

/// Pure-Rust headless TV / replay camera (`WobCamera`, `world_objects.h:129-187`).
#[derive(Debug, Clone)]
pub struct TvCamera {
    pub mat_world: Mat3x4,
    pub target_mat: Mat3x4,
    pub shot_offset: Mat3x4,
    pub follow_mat: Mat3x4,
    pub output_pose: DynamicPoseSlot,
    pub circle_t0: f32,
    pub shot_time: f32,
    pub circle_angle: f32,
    pub anchor: Vec3,
    pub room: Option<NodeId>,
    pub stopped: bool,
    pub want_next: bool,
    pub mode: TvCameraMode,
    pub avoid_state: CamAvoidState,
}

impl Default for TvCamera {
    fn default() -> Self {
        Self::new()
    }
}

impl TvCamera {
    #[must_use]
    pub fn new() -> Self {
        Self {
            mat_world: Mat3x4::IDENTITY,
            target_mat: Mat3x4::IDENTITY,
            shot_offset: Mat3x4::IDENTITY,
            follow_mat: Mat3x4::IDENTITY,
            output_pose: DynamicPoseSlot::identity(),
            circle_t0: 0.0,
            shot_time: 0.0,
            circle_angle: 0.0,
            anchor: Vec3::ZERO,
            room: None,
            stopped: false,
            want_next: false,
            mode: TvCameraMode::FixedRear,
            avoid_state: CamAvoidState::default(),
        }
    }

    /// Computes look-at matrix aimed from `from_mat` toward `target_pos` (`Object_AimMatrix`).
    #[must_use]
    pub fn aim_matrix(from_mat: &Mat3x4, target_pos: Vec3) -> Mat3x4 {
        let inv = from_mat.inverse();
        let p = target_pos.transform_point(&inv);
        let (az, pol) = p.to_angles();
        let tp = (f64::from(pol) - HALF_PI) as f32;
        let ta = (f64::from(az) - HALF_PI) as f32;
        let rz = Mat3x4::rotation_z(ta);
        let rx = Mat3x4::rotation_x(-tp);
        rx.mul_mat(&rz).mul_mat(from_mat)
    }

    /// Mode `1`: exponential follow lag toward `shot_offset` (`TvCamera_Follow`).
    pub fn step_follow(&mut self, auto_replay: bool) -> Mat3x4 {
        let dx = self.follow_mat.m[9] - self.shot_offset.m[9];
        let dy = self.follow_mat.m[10] - self.shot_offset.m[10];
        let dz = self.follow_mat.m[11] - self.shot_offset.m[11];
        let s = Vec3::new(
            (f64::from(dx) * FOLLOW_LAG_X) as f32,
            (f64::from(dy) * FOLLOW_LAG_YZ) as f32,
            (f64::from(dz) * FOLLOW_LAG_YZ) as f32,
        );
        if s.length() < FOLLOW_DONE_DIST && auto_replay {
            self.want_next = true;
        }
        self.follow_mat = Mat3x4::translation(s).mul_mat(&self.shot_offset);
        self.follow_mat.mul_mat(&self.target_mat)
    }

    /// Mode `2`: variable-speed orbit around `target_mat` position (`TvCamera_Circle`).
    pub fn step_circle(&mut self, game_time: f64, dt: f64) -> Mat3x4 {
        let sv = ((game_time - f64::from(self.circle_t0)) * CIRCLE_FREQ).sin();
        let speed = sv.abs() * sv * CIRCLE_SPEED;
        let next_ang = (speed * dt + f64::from(self.circle_angle)) as f32;
        self.circle_angle = wrap_angle_pi(next_ang);

        let target_pos = Vec3::new(
            self.target_mat.m[9],
            self.target_mat.m[10],
            self.target_mat.m[11],
        );
        let m1 = Mat3x4::translation(target_pos);
        let m2 = Mat3x4::rotation_z(self.circle_angle);
        let m3 = Mat3x4::translation(Vec3::new(
            0.0,
            f32::from_bits(0xc120_0000), // -10.0
            f32::from_bits(0x4055_5555), // 3.3333333
        ));
        let m4 = Mat3x4::rotation_x((-CIRCLE_PITCH_RATIO.atan2(1.0)) as f32);
        m4.mul_mat(&m3).mul_mat(&m2).mul_mat(&m1)
    }

    /// Modes `3`/`4`: nearest road `WayPath` tangent frame + ground ray (`PathCam_Frame`).
    pub fn path_cam_frame(
        &mut self,
        graph: &SceneGraph,
        is_replay_monitor: bool,
        terrain: Option<&dyn TerrainCollisionHook>,
    ) -> Mat3x4 {
        let Some(room_id) = self.room else {
            if !is_replay_monitor {
                self.want_next = true;
            }
            return self.mat_world;
        };
        let ways: &[WayPath] = match graph.node(room_id).map(|n| &n.kind) {
            Some(SceneNodeKind::Room { ways, .. }) => ways,
            _ => &[],
        };
        let target_pos = Vec3::new(
            self.target_mat.m[9],
            self.target_mat.m[10],
            self.target_mat.m[11],
        );
        if let Some(dir) = nearest_way_tangent(ways, target_pos) {
            let mut d = Vec3::new(dir.x, dir.y, 0.0);
            d.normalize_in_place();
            let mut m = self.target_mat;
            let shift = match self.mode {
                TvCameraMode::RoadAbove => -10.0_f32,
                TvCameraMode::RoadLow => 8.0_f32,
                _ => 0.0_f32,
            };
            if shift != 0.0 {
                let v = Vec3::new(
                    (f64::from(d.x) * f64::from(shift)) as f32,
                    (f64::from(d.y) * f64::from(shift)) as f32,
                    (f64::from(d.z) * f64::from(shift)) as f32,
                );
                m.transform_in_place(&Mat3x4::translation(v));
            }
            let pos = Vec3::new(m.m[9], m.m[10], m.m[11]);
            let up_span = Vec3::new(0.0, 0.0, 20.0);
            let mut q = SpatialQuery::new(pos + up_span, pos - up_span, 0.0);
            if (cast_ray_node(
                graph,
                room_id,
                QueryFlags(QueryFlags::HIT_DYNAMIC),
                &mut q,
                terrain,
            ) & 1)
                != 0
            {
                let hover = if self.mode == TvCameraMode::RoadAbove {
                    6.0_f64
                } else {
                    2.0_f64
                };
                m.m[11] = (f64::from(q.hit.point.z) + hover) as f32;
            } else {
                m.m[11] = self.mat_world.m[11];
            }
            self.shot_offset = m;
            return m;
        }
        if !ways.is_empty() || !is_replay_monitor {
            self.want_next = true;
        }
        self.mat_world
    }

    /// Initializes a TV camera shot (`TvCamera_StartMode`, `world_objects.cpp:4173-4236`).
    #[allow(clippy::too_many_arguments)]
    pub fn start_mode(
        &mut self,
        graph: &SceneGraph,
        mode: TvCameraMode,
        room: NodeId,
        target_mat: Mat3x4,
        car_point_neg1: Vec3,
        game_time: f64,
        dt: f64,
        ignore_owner_tag: Option<u32>,
        terrain: Option<&dyn TerrainCollisionHook>,
    ) {
        self.mode = mode;
        self.target_mat = target_mat;
        self.shot_time = 0.0;

        match mode {
            TvCameraMode::FixedRear => {
                // `Tm_Two(AXIS_Y, 0.1, AXIS_X, 1.9) + AXIS_Z`
                let off = Vec3::new(
                    f32::from_bits(0x3ff3_3333), // 1.9
                    f32::from_bits(0x3dcc_cccd), // 0.1
                    1.0,
                );
                self.shot_offset = Mat3x4::translation(off);
                self.mat_world = self.shot_offset.mul_mat(&self.target_mat);
            }
            TvCameraMode::CarFollow => {
                let p = car_point_neg1;
                self.shot_offset = Mat3x4::translation(Vec3::new(
                    (f64::from(p.x) + 0.9) as f32,
                    (f64::from(p.y) + 1.0) as f32,
                    p.z,
                ));
                self.follow_mat = Mat3x4::translation(Vec3::new(
                    (f64::from(p.x) - 0.9) as f32,
                    (f64::from(p.y) - 2.0) as f32,
                    (f64::from(p.z) + 2.0) as f32,
                ));
                self.mat_world = self.follow_mat.mul_mat(&self.target_mat);
            }
            TvCameraMode::Circle => {
                let c = self.step_circle(game_time, dt);
                self.mat_world = c;
                self.output_pose.snap(c);
            }
            TvCameraMode::RoadAbove | TvCameraMode::RoadLow => {
                let m = Mat3x4::translation(Vec3::new(0.0, 0.0, 4.0)).mul_mat(&self.target_mat);
                self.mat_world = m;
                self.shot_offset = m;
                self.anchor = Vec3::new(target_mat.m[9], target_mat.m[10], target_mat.m[11]);
            }
            TvCameraMode::Trackside => {
                let t = Mat3x4::translation(Vec3::new(
                    0.0,
                    20.0,
                    f32::from_bits(0xbf4c_cccd), // -0.8
                ));
                let r1 = Mat3x4::rotation_z(3.141_592_5);
                let r2 = Mat3x4::rotation_x(0.392_699_06);
                let m = r2.mul_mat(&r1).mul_mat(&t).mul_mat(&self.target_mat);
                self.shot_offset = m;
                self.mat_world = m;
            }
        }

        let from = Vec3::new(target_mat.m[9], target_mat.m[10], target_mat.m[11]);
        let to = Vec3::new(
            self.mat_world.m[9],
            self.mat_world.m[10],
            self.mat_world.m[11],
        );
        let (final_room, hit_pos, _) = trace_ray_pushout(
            graph,
            room,
            from,
            to,
            QueryFlags::HIT_DYNAMIC,
            ignore_owner_tag,
            terrain,
        );
        self.mat_world.m[9] = hit_pos.x;
        self.mat_world.m[10] = hit_pos.y;
        self.mat_world.m[11] = hit_pos.z;
        self.room = Some(final_room);
        self.output_pose.snap(self.mat_world);
    }

    /// Checks trackside proximity (`< 20.0`) and `want_next` transitions (`ReplayCam_NextShot`).
    #[allow(clippy::too_many_arguments)]
    pub fn check_next_shot(
        &mut self,
        graph: &SceneGraph,
        auto_replay: bool,
        room: NodeId,
        target_mat: Mat3x4,
        car_point_neg1: Vec3,
        game_time: f64,
        dt: f64,
        trackside_points: &[TracksideCameraPoint],
        ignore_owner_tag: Option<u32>,
        terrain: Option<&dyn TerrainCollisionHook>,
    ) -> bool {
        if !auto_replay {
            return false;
        }
        let target_pos = Vec3::new(target_mat.m[9], target_mat.m[10], target_mat.m[11]);
        if self.mode != TvCameraMode::Trackside {
            for pt in trackside_points {
                if (target_pos - pt.pos).length() < f64::from(TRACKSIDE_RADIUS) {
                    self.mode = TvCameraMode::Trackside;
                    self.shot_offset = pt.frame;
                    self.mat_world = pt.frame;
                    self.shot_time = 0.0;
                    self.room = graph.find_by_name(&pt.room_name).or(Some(room));
                    self.output_pose.snap(pt.frame);
                    return true;
                }
            }
        }
        if !self.want_next {
            return false;
        }
        self.want_next = false;
        let next = self.mode.next_in_cycle();
        self.start_mode(
            graph,
            next,
            room,
            target_mat,
            car_point_neg1,
            game_time,
            dt,
            ignore_owner_tag,
            terrain,
        );
        true
    }

    /// Steps the TV camera one frame (`TvCamera_Update`, `world_objects.cpp:2356-2423`).
    #[allow(clippy::too_many_arguments)]
    pub fn update(
        &mut self,
        graph: &SceneGraph,
        dt: f64,
        game_time: f64,
        auto_replay: bool,
        is_replay_monitor: bool,
        target_mat: Mat3x4,
        car_room: NodeId,
        car_point_1: Vec3,
        car_point_neg1: Vec3,
        near_ctx: CamNearContext<'_>,
        trackside_points: &[TracksideCameraPoint],
        terrain: Option<&dyn TerrainCollisionHook>,
    ) -> Option<(NodeId, Mat3x4)> {
        if self.stopped {
            return None;
        }
        self.target_mat = target_mat;
        if self.mode != TvCameraMode::Trackside {
            self.room = Some(car_room);
        }
        self.check_next_shot(
            graph,
            auto_replay,
            car_room,
            target_mat,
            car_point_neg1,
            game_time,
            dt,
            trackside_points,
            near_ctx.ignore_owner_tag,
            terrain,
        );
        self.shot_time = (f64::from(self.shot_time) + dt) as f32;

        let target_pos = Vec3::new(target_mat.m[9], target_mat.m[10], target_mat.m[11]);
        let mut m = match self.mode {
            TvCameraMode::Trackside => Self::aim_matrix(&self.shot_offset, target_pos),
            TvCameraMode::Circle => self.step_circle(game_time, dt),
            TvCameraMode::FixedRear => self.shot_offset.mul_mat(&self.target_mat),
            TvCameraMode::CarFollow => self.step_follow(auto_replay),
            TvCameraMode::RoadAbove | TvCameraMode::RoadLow => {
                self.path_cam_frame(graph, is_replay_monitor, terrain)
            }
        };

        if let Some(limit) = self.mode.timeout_secs()
            && self.shot_time > limit
            && auto_replay
        {
            self.want_next = true;
        }

        let active_room = self.room.unwrap_or(car_room);
        match self.mode {
            TvCameraMode::CarFollow
            | TvCameraMode::Circle
            | TvCameraMode::RoadAbove
            | TvCameraMode::RoadLow => {
                let from = target_pos + car_point_1;
                let to = Vec3::new(m.m[9], m.m[10], m.m[11]);
                let (next_room, safe_pos) = cam_avoid_objects(
                    graph,
                    active_room,
                    &self.target_mat,
                    from,
                    to,
                    near_ctx,
                    &mut self.avoid_state,
                    terrain,
                );
                self.room = Some(next_room);
                m.m[9] = safe_pos.x;
                m.m[10] = safe_pos.y;
                m.m[11] = safe_pos.z;
            }
            TvCameraMode::FixedRear => {
                let to = Vec3::new(m.m[9], m.m[10], m.m[11]);
                let (next_room, safe_pos, _) = trace_ray_pushout(
                    graph,
                    active_room,
                    target_pos,
                    to,
                    QueryFlags::HIT_DYNAMIC,
                    near_ctx.ignore_owner_tag,
                    terrain,
                );
                self.room = Some(next_room);
                m.m[9] = safe_pos.x;
                m.m[10] = safe_pos.y;
                m.m[11] = safe_pos.z;
            }
            TvCameraMode::Trackside => {}
        }

        let final_mat = match self.mode {
            TvCameraMode::Circle | TvCameraMode::RoadAbove | TvCameraMode::RoadLow => {
                Self::aim_matrix(&m, target_pos)
            }
            _ => m,
        };
        self.mat_world = final_mat;
        self.output_pose.advance(final_mat);
        Some((self.room.unwrap_or(car_room), final_mat))
    }
}

/// Finds tangent direction of the nearest segment across `ways` (`Ctl_FindNearest` + `Path_DirectionAt`).
fn nearest_way_tangent(ways: &[WayPath], pos: Vec3) -> Option<Vec3> {
    let mut best_dist_sq = f64::INFINITY;
    let mut best_dir = None;
    for way in ways {
        if way.points.len() < 2 {
            continue;
        }
        for pair in way.points.windows(2) {
            let a = pair[0];
            let b = pair[1];
            let ab = b - a;
            let ab_len_sq = ab.length_sq();
            if ab_len_sq <= 1e-10 {
                continue;
            }
            let ap = pos - a;
            let t = (ap.dot(ab) / ab_len_sq).clamp(0.0, 1.0);
            let closest = Vec3::new(
                (f64::from(a.x) + f64::from(ab.x) * t) as f32,
                (f64::from(a.y) + f64::from(ab.y) * t) as f32,
                (f64::from(a.z) + f64::from(ab.z) * t) as f32,
            );
            let d2 = (pos - closest).length_sq();
            if d2 < best_dist_sq {
                best_dist_sq = d2;
                best_dir = Some(ab.normalized());
            }
        }
    }
    best_dir
}

/// Discrete input controls polled by [`ChaseCamera::step`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChaseCameraInput {
    pub zoom_in: bool,
    pub zoom_out: bool,
    pub orbit_left: bool,
    pub orbit_right: bool,
    pub allow_zoom: bool,
}

/// Pure-Rust headless player chase camera (`WobChase`, `world_objects.h:261-291`).
#[derive(Debug, Clone, PartialEq)]
pub struct ChaseCamera {
    pub smoothed_mat: Mat3x4,
    pub output_pose: DynamicPoseSlot,
    pub room: Option<NodeId>,
    pub distance: f64,
    pub orbit_yaw: f64,
    pub look_az: f64,
    pub look_pol: f64,
    pub reset_flag: bool,
    pub avoid_state: CamAvoidState,
}

impl Default for ChaseCamera {
    fn default() -> Self {
        Self::new()
    }
}

impl ChaseCamera {
    #[must_use]
    pub fn new() -> Self {
        Self {
            smoothed_mat: Mat3x4::IDENTITY,
            output_pose: DynamicPoseSlot::identity(),
            room: None,
            distance: 5.0,
            orbit_yaw: 0.0,
            look_az: 0.0,
            look_pol: 0.0,
            reset_flag: true,
            avoid_state: CamAvoidState::default(),
        }
    }

    /// Resets orbit/zoom smoothing (`WorldObj_Reset`, `world_objects.cpp:1485-1503`).
    pub fn reset(&mut self, distance: f64) {
        self.distance = distance;
        self.orbit_yaw = 0.0;
        self.look_az = 0.0;
        self.look_pol = 0.0;
        self.reset_flag = true;
    }

    /// Retail `WorldObj_Reset` (`world_objects.cpp:1485-1503`): seeds `smoothed_mat = car_node_mat`,
    /// sets `distance = 11.5` and `orbit_yaw = 0.0`, runs an initial `k = 0.0` step writing the
    /// output pose back into `smoothed_mat`, zeroes `look_az`/`look_pol`, and arms `reset_flag`.
    #[allow(clippy::too_many_arguments)]
    pub fn reset_with<R: Copy, F>(
        &mut self,
        dt: f64,
        input: ChaseCameraInput,
        car_node_mat: &Mat3x4,
        car_body_mat: &Mat3x4,
        car_point_1: Vec3,
        has_trailer_zoom: bool,
        car_room: R,
        ask_near: F,
    ) -> R
    where
        F: FnMut(R, Vec3, Vec3, f32, bool) -> CamProbeResult<R>,
    {
        self.smoothed_mat = *car_node_mat;
        self.distance = f64::from_bits(0x4027_0000_0000_0000); // 11.5
        self.orbit_yaw = 0.0;
        let (final_room, out) = self.step_with(
            dt,
            0.0,
            input,
            car_node_mat,
            car_body_mat,
            car_point_1,
            has_trailer_zoom,
            car_room,
            ask_near,
        );
        self.smoothed_mat = out;
        self.look_az = 0.0;
        self.look_pol = 0.0;
        self.reset_flag = true;
        final_room
    }

    /// Computes unsmoothed target frame behind `car_node_mat` (`Object_WheelMatrix`, `world_objects.cpp:1036-1067`).
    #[must_use]
    pub fn wheel_matrix(&self, car_node_mat: &Mat3x4, car_point_1: Vec3) -> Mat3x4 {
        let m = &car_node_mat.m;
        // Retail `g_fwd702620 = (0, 1, 0)` (forward Y), `g_up702640b = (1, 0, 0)` (right X).
        let fwd_xy = Vec3::new(m[3], m[4], 0.0).normalized();
        let d = clamp_unit_nan_neg(f64::from(fwd_xy.y));
        let mut ang = safe_acos(d);
        if f64::from(fwd_xy.x) > 0.0 {
            ang = -ang;
        }
        let p = Vec3::new(
            (f64::from(car_point_1.x) + f64::from(m[9])) as f32,
            (f64::from(car_point_1.y) + f64::from(m[10])) as f32,
            (f64::from(car_point_1.z) + f64::from(m[11])) as f32,
        );
        let side = Vec3::new(
            0.0,
            (-self.distance) as f32,
            (self.distance * self.distance * 0.001) as f32,
        );
        let t1 = Mat3x4::translation(p);
        let rz = Mat3x4::rotation_z((ang + self.orbit_yaw) as f32);
        let t2 = Mat3x4::translation(side);
        t2.mul_mat(&rz).mul_mat(&t1)
    }

    /// Callback-generic retail `Cam_ChaseStep` (`world_objects.cpp:3575-3684`).
    ///
    /// Distinguishes `car_node_mat` (`Node_Matrix`, used for `wheel_matrix` and `from`)
    /// from `car_body_mat` (`SceneObj_Matrix1`, used for `cam_avoid_objects_with` and look-at).
    #[allow(clippy::too_many_arguments)]
    pub fn step_with<R: Copy, F>(
        &mut self,
        dt: f64,
        smooth_k: f64,
        input: ChaseCameraInput,
        car_node_mat: &Mat3x4,
        car_body_mat: &Mat3x4,
        car_point_1: Vec3,
        has_trailer_zoom: bool,
        car_room: R,
        ask_near: F,
    ) -> (R, Mat3x4)
    where
        F: FnMut(R, Vec3, Vec3, f32, bool) -> CamProbeResult<R>,
    {
        let mut k = smooth_k;
        let was_reset = self.reset_flag;
        if self.reset_flag {
            self.reset_flag = false;
            k = 0.0;
        }
        let t = dt.min(CHASE_MAX_DT);
        if k < CHASE_MIN_K {
            k = CHASE_MIN_K;
        }
        k = k.powf(t * CHASE_POW_RATE);

        let (near_z, far_z) = if has_trailer_zoom {
            (18.0_f64, 25.0_f64)
        } else {
            (8.0_f64, 15.0_f64)
        };
        if input.zoom_in && input.allow_zoom {
            let v = dt * CHASE_ZOOM_SPEED;
            if near_z + v < self.distance {
                self.distance -= v;
            }
        }
        if input.zoom_out && input.allow_zoom && far_z > self.distance {
            self.distance += dt * CHASE_ZOOM_SPEED;
        }
        if input.orbit_left {
            self.orbit_yaw -= dt * CHASE_ORBIT_SPEED;
        }
        if input.orbit_right {
            self.orbit_yaw += dt * CHASE_ORBIT_SPEED;
        }
        if !self.orbit_yaw.is_finite() {
            self.orbit_yaw = 0.0;
        }
        while self.orbit_yaw > PI {
            self.orbit_yaw -= TWO_PI;
        }
        while self.orbit_yaw < NEG_PI {
            self.orbit_yaw += TWO_PI;
        }

        let mut target = self.wheel_matrix(car_node_mat, car_point_1);
        let q = 1.0 - k;
        target.m[9] = ((f64::from(target.m[9]) * q) as f32 as f64
            + (k * f64::from(self.smoothed_mat.m[9])) as f32 as f64) as f32;
        target.m[10] = ((f64::from(target.m[10]) * q) as f32 as f64
            + (k * f64::from(self.smoothed_mat.m[10])) as f32 as f64) as f32;
        target.m[11] =
            (k * f64::from(self.smoothed_mat.m[11]) + q * f64::from(target.m[11])) as f32;
        self.smoothed_mat = target;

        let from = Vec3::new(
            (f64::from(car_node_mat.m[9]) + f64::from(car_point_1.x)) as f32,
            (f64::from(car_node_mat.m[10]) + f64::from(car_point_1.y)) as f32,
            (f64::from(car_node_mat.m[11]) + f64::from(car_point_1.z)) as f32,
        );
        let to = Vec3::new(target.m[9], target.m[10], target.m[11]);
        let (final_room, safe_pos) = cam_avoid_objects_with(
            car_room,
            car_body_mat,
            from,
            to,
            &mut self.avoid_state,
            ask_near,
        );

        let d = Vec3::new(
            (f64::from(safe_pos.x) - f64::from(car_body_mat.m[9])) as f32,
            (f64::from(safe_pos.y) - f64::from(car_body_mat.m[10])) as f32,
            (f64::from(safe_pos.z) - f64::from(car_body_mat.m[11])) as f32,
        );
        let (mut az2, mut pol) = (0.0_f32, 0.0_f32);
        if !d.nearly_equal(Vec3::ZERO) {
            let nd = Vec3::new(-d.x, -d.y, -d.z).normalized();
            let (raw_az, raw_pol) = nd.to_angles();
            let pa = f64::from(raw_pol) - HALF_PI;
            let mut a = f64::from(raw_az) - HALF_PI;
            if self.look_az - a > PI {
                a += TWO_PI;
            }
            if self.look_az - a < NEG_PI {
                a -= TWO_PI;
            }
            let qq = 1.0 - k;
            az2 = (a * qq + k * self.look_az) as f32;
            if az2 < 0.0 {
                az2 = (f64::from(az2) + TWO_PI) as f32;
            }
            if f64::from(az2) > TWO_PI {
                az2 = (f64::from(az2) - TWO_PI) as f32;
            }
            pol = (pa * qq + k * self.look_pol) as f32;
            self.look_az = f64::from(az2);
            self.look_pol = f64::from(pol);
        }

        let out = matrix_from_pose(
            f64::from(safe_pos.x),
            f64::from(safe_pos.y),
            f64::from(safe_pos.z),
            f64::from(az2),
            f64::from(pol),
            0.0,
        );
        if was_reset {
            self.output_pose.snap(out);
        } else {
            self.output_pose.advance(out);
        }
        (final_room, out)
    }

    /// Steps the player chase camera (`Cam_ChaseStep`, `world_objects.cpp:3575-3684`) over [`SceneGraph`].
    #[allow(clippy::too_many_arguments)]
    pub fn step(
        &mut self,
        graph: &SceneGraph,
        dt: f64,
        smooth_k: f64,
        input: ChaseCameraInput,
        car_mat: &Mat3x4,
        car_point_1: Vec3,
        has_trailer: bool,
        car_room: NodeId,
        near_ctx: CamNearContext<'_>,
        terrain: Option<&dyn TerrainCollisionHook>,
    ) -> (NodeId, Mat3x4) {
        let (final_room, out) = self.step_with(
            dt,
            smooth_k,
            input,
            car_mat,
            car_mat,
            car_point_1,
            has_trailer,
            car_room,
            |r, s, e, rad, skip| probe_scene_graph(graph, near_ctx, terrain, r, s, e, rad, skip),
        );
        self.room = Some(final_room);
        (final_room, out)
    }
}
