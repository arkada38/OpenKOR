//! Pure-Rust deterministic rigid-body collision detection and contact solver
//! (Deviation DEV-049: Modern SAT + Sutherland-Hodgman Contact Manifold +
//! Iterative Sequential Impulse PGS + 3-DOF Kingpin Joint + Split Impulse).
//!
//! Replaces retail `king.exe`'s concave vertex-vs-B3D-mesh sweep and damped
//! `* 0.2` single-contact impulse solver while keeping `Car_V` suspension,
//! tires, drivetrain, and damage/FX hooks intact.

use openkor_math::{DVec3, Mat3x4, Vec3, safe_sqrt};

/// Selects between retail 1:1 collision physics and the modern SAT + Sequential
/// Impulse solver (Deviation DEV-049).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CollisionSolverMode {
    /// Retail `v8.0` collision sweep and impulse formulas (required for `.tr`
    /// replay playback/recording and `openkor-oracle` parity).
    #[default]
    Classic,
    /// Modern beveled convex-hull SAT + 4-point contact manifold + joint
    /// Sequential Impulse (PGS) + 3-DOF kingpin + Split Impulse solver.
    Modern,
}

// ---------------------------------------------------------------------------
// Constants & Tuning
// ---------------------------------------------------------------------------

/// Maximum vertices kept in a single convex hull collider.
pub const MAX_HULL_VERTS: usize = 32;
/// Maximum faces kept in a single convex hull collider.
pub const MAX_HULL_FACES: usize = 24;
/// Maximum contact points kept per colliding body pair (standard 4-point manifold).
pub const MAX_MANIFOLD_POINTS: usize = 4;

/// Default XY corner chamfer width (`m`) for wheeled vehicles to prevent sharp
/// 90-degree rear-beam / bumper corner snagging during close overtakes.
pub const VEHICLE_CORNER_BEVEL_XY: f32 = 0.18;

/// Velocity iterations per Sequential Impulse island solve.
const VELOCITY_ITERATIONS: usize = 8;
/// Split-impulse positional depenetration iterations per island solve.
const POSITION_ITERATIONS: usize = 4;

/// Penetration allowance (`m`) below which no positional correction is applied.
const PENETRATION_SLOP: f64 = 0.015;
/// Closing speed (`m/s`) below which restitution is suppressed (prevents resting jitter).
const RESTITUTION_SLOP: f64 = 1.5;
/// Split-impulse Baumgarte correction fraction per step.
const SPLIT_BAUMGARTE: f64 = 0.28;
/// Kingpin joint position error Baumgarte fraction per step.
const HITCH_SPLIT_BAUMGARTE: f64 = 0.45;
/// Maximum linear depenetration speed (`m/s`) during Split Impulse.
const MAX_DEPENETRATION_SPEED: f64 = 6.0;
/// Maximum angular depenetration step (`rad`) per frame during Split Impulse.
const MAX_DEPENETRATION_ANGLE: f64 = 0.12;
/// Maximum post-collision linear speed (`m/s`), safely below `CabFleet::set_position`'s
/// `100.0 m/s` (`Body_SetPosition`) fatal box check.
const MAX_SOLVER_SPEED: f64 = 95.0;
/// Maximum post-collision angular velocity (`rad/s`).
const MAX_SOLVER_OMEGA: f64 = 12.0;

/// Vehicle-to-vehicle restitution coefficient (trucks are steel, not rubber).
pub const VEHICLE_VEHICLE_RESTITUTION: f64 = 0.18;
/// Low metal-on-metal sliding friction so sideswipes glance cleanly instead of sticking.
pub const VEHICLE_VEHICLE_FRICTION: f64 = 0.12;
/// Vehicle-to-world wall restitution coefficient.
pub const VEHICLE_WALL_RESTITUTION: f64 = 0.12;
/// Guardrail/wall sliding friction (retail `PerformItemWallSmoothCollision` used `2.0`).
pub const VEHICLE_WALL_FRICTION: f64 = 0.18;

/// Maximum vertical lever-arm offset (`m`) allowed for lateral impulses on wheeled
/// vehicles so low bumper/skirt impacts do not flip or catapult the chassis.
const LATERAL_ARM_Z_CLAMP: f64 = 0.22;
/// Pitch/roll inverse-inertia attenuation for upright wheeled vehicles during
/// collisions. Retail `inertia_v404` X/Y components are ~3-4x smaller than a real
/// truck chassis, so unattenuated bumper impacts otherwise pitch/flip the truck.
const WHEELED_PITCH_ROLL_INV_INERTIA_SCALE: f64 = 0.25;

// ---------------------------------------------------------------------------
// Vector / Matrix Helpers (f64 precision, OpenKOR row-vector convention)
// ---------------------------------------------------------------------------

#[inline]
fn normalize_or_zero(v: DVec3) -> DVec3 {
    let len = v.length();
    if len > 1e-12 && len.is_finite() {
        v / len
    } else {
        DVec3::ZERO
    }
}

/// Transforms a local-space direction by OpenKOR's row-major `Mat3x4` (`v * R`).
#[inline]
#[must_use]
pub fn mat_rotate_dir_d(m: &Mat3x4, v: DVec3) -> DVec3 {
    let r = &m.m;
    DVec3::new(
        v.x * f64::from(r[0]) + v.y * f64::from(r[3]) + v.z * f64::from(r[6]),
        v.x * f64::from(r[1]) + v.y * f64::from(r[4]) + v.z * f64::from(r[7]),
        v.x * f64::from(r[2]) + v.y * f64::from(r[5]) + v.z * f64::from(r[8]),
    )
}

/// Transforms a world-space direction into local space by transpose of `Mat3x4`'s 3x3 rotation.
#[inline]
#[must_use]
pub fn mat_inv_rotate_dir_d(m: &Mat3x4, v: DVec3) -> DVec3 {
    let r = &m.m;
    DVec3::new(
        v.x * f64::from(r[0]) + v.y * f64::from(r[1]) + v.z * f64::from(r[2]),
        v.x * f64::from(r[3]) + v.y * f64::from(r[4]) + v.z * f64::from(r[5]),
        v.x * f64::from(r[6]) + v.y * f64::from(r[7]) + v.z * f64::from(r[8]),
    )
}

/// Transforms a local-space point into world space (`p * R + T`).
#[inline]
#[must_use]
pub fn mat_transform_point_d(m: &Mat3x4, p: DVec3) -> DVec3 {
    let d = mat_rotate_dir_d(m, p);
    DVec3::new(
        d.x + f64::from(m.m[9]),
        d.y + f64::from(m.m[10]),
        d.z + f64::from(m.m[11]),
    )
}

/// Extracts world position `m[9..12]` as `DVec3`.
#[inline]
#[must_use]
pub fn mat_pos_d(m: &Mat3x4) -> DVec3 {
    DVec3::new(f64::from(m.m[9]), f64::from(m.m[10]), f64::from(m.m[11]))
}

/// Linearly interpolates two orthonormal poses (position lerp + basis orthonormalization)
/// for midpoint/TOI anti-tunneling probes at `t in [0, 1]`.
#[must_use]
pub fn lerp_pose(a: &Mat3x4, b: &Mat3x4, t: f64) -> Mat3x4 {
    let u = t.clamp(0.0, 1.0);
    let w = 1.0 - u;
    let lerp_v = |ai: usize| -> DVec3 {
        DVec3::new(
            f64::from(a.m[ai]) * w + f64::from(b.m[ai]) * u,
            f64::from(a.m[ai + 1]) * w + f64::from(b.m[ai + 1]) * u,
            f64::from(a.m[ai + 2]) * w + f64::from(b.m[ai + 2]) * u,
        )
    };
    let mut up = normalize_or_zero(lerp_v(6));
    if up.length_sq() < 0.5 {
        up = DVec3::AXIS_Z;
    }
    let mut front = lerp_v(3);
    let mut right = normalize_or_zero(front.cross(up));
    if right.length_sq() < 0.5 {
        right = DVec3::AXIS_X;
    }
    front = normalize_or_zero(up.cross(right));
    let pos = lerp_v(9);
    Mat3x4 {
        m: [
            right.x as f32,
            right.y as f32,
            right.z as f32,
            front.x as f32,
            front.y as f32,
            front.z as f32,
            up.x as f32,
            up.y as f32,
            up.z as f32,
            pos.x as f32,
            pos.y as f32,
            pos.z as f32,
        ],
    }
}

/// Applies a small world-space angular displacement vector `dtheta` (axis * angle)
/// and linear translation `dpos` to an orthonormal `Mat3x4`, preserving orthonormality.
#[must_use]
pub fn integrate_pose_delta(m: &Mat3x4, dpos: DVec3, dtheta: DVec3) -> Mat3x4 {
    let mut front = DVec3::new(f64::from(m.m[3]), f64::from(m.m[4]), f64::from(m.m[5]));
    let mut up = DVec3::new(f64::from(m.m[6]), f64::from(m.m[7]), f64::from(m.m[8]));

    let ang = dtheta.length();
    if ang > 1e-9 && ang.is_finite() {
        let clamped_ang = ang.min(MAX_DEPENETRATION_ANGLE);
        let axis = dtheta / ang;
        let rodrigues = |v: DVec3| -> DVec3 {
            let c = clamped_ang.cos();
            let s = clamped_ang.sin();
            v * c + axis.cross(v) * s + axis * (axis.dot(v) * (1.0 - c))
        };
        front = rodrigues(front);
        up = rodrigues(up);
    }

    up = normalize_or_zero(up);
    if up.length_sq() < 0.5 {
        up = DVec3::AXIS_Z;
    }
    let mut right = normalize_or_zero(front.cross(up));
    if right.length_sq() < 0.5 {
        right = DVec3::AXIS_X;
    }
    front = normalize_or_zero(up.cross(right));

    let pos = mat_pos_d(m) + dpos;
    Mat3x4 {
        m: [
            right.x as f32,
            right.y as f32,
            right.z as f32,
            front.x as f32,
            front.y as f32,
            front.z as f32,
            up.x as f32,
            up.y as f32,
            up.z as f32,
            pos.x as f32,
            pos.y as f32,
            pos.z as f32,
        ],
    }
}

/// Computes `I_world^-1 * v` where local inertia diagonals are `inv_inertia_local`
/// and body basis rows in world space are `rot.m[0..9]`.
#[inline]
fn apply_inv_inertia_world(rot: &Mat3x4, inv_inertia_local: DVec3, v: DVec3) -> DVec3 {
    let loc = mat_inv_rotate_dir_d(rot, v);
    let scaled = DVec3::new(
        loc.x * inv_inertia_local.x,
        loc.y * inv_inertia_local.y,
        loc.z * inv_inertia_local.z,
    );
    mat_rotate_dir_d(rot, scaled)
}

/// Solves a symmetric 3x3 linear system `M * x = rhs` via exact cofactor/Cramer in `f64`.
fn solve_3x3(m: [[f64; 3]; 3], rhs: DVec3) -> DVec3 {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = m[1][2] * m[2][0] - m[1][0] * m[2][2];
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    if det.abs() < 1e-12 || !det.is_finite() {
        return DVec3::ZERO;
    }
    let inv_det = 1.0 / det;
    let c10 = m[0][2] * m[2][1] - m[0][1] * m[2][2];
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = m[0][1] * m[2][0] - m[0][0] * m[2][1];
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = m[0][2] * m[1][0] - m[0][0] * m[1][2];
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    DVec3::new(
        (c00 * rhs.x + c10 * rhs.y + c20 * rhs.z) * inv_det,
        (c01 * rhs.x + c11 * rhs.y + c21 * rhs.z) * inv_det,
        (c02 * rhs.x + c12 * rhs.y + c22 * rhs.z) * inv_det,
    )
}

/// Constructs an orthonormal tangent pair `(t1, t2)` perpendicular to unit normal `n`,
/// aligning `t1` with `rel_vel` when tangential speed is significant.
fn build_tangent_basis(n: DVec3, rel_vel: DVec3) -> (DVec3, DVec3) {
    let vn = rel_vel.dot(n);
    let vt = rel_vel - n * vn;
    let vt_len = vt.length();
    let t1 = if vt_len > 1e-5 {
        vt / vt_len
    } else {
        let ref_axis = if n.z.abs() < 0.9 {
            DVec3::AXIS_Z
        } else {
            DVec3::AXIS_X
        };
        normalize_or_zero(n.cross(ref_axis))
    };
    let t2 = normalize_or_zero(n.cross(t1));
    (t1, t2)
}

// ---------------------------------------------------------------------------
// Convex Hull Geometry (Half-space intersection + XY corner beveling)
// ---------------------------------------------------------------------------

/// One planar face of a [`ConvexHull`] in body-local CG coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct HullFace {
    /// Unit outward normal in body-local space.
    pub normal: Vec3,
    /// Signed offset `d` such that points inside satisfy `dot(p, normal) + d <= 0`.
    pub dist: f32,
    /// Indices into [`ConvexHull::vertices`] ordered CCW around `normal`.
    pub indices: Vec<u8>,
}

/// Watertight convex polyhedron collider in body-local CG coordinates.
#[derive(Debug, Clone, PartialEq)]
pub struct ConvexHull {
    pub vertices: Vec<Vec3>,
    pub faces: Vec<HullFace>,
    /// Deduplicated unit edge directions for SAT edge-edge cross axes.
    pub edge_dirs: Vec<Vec3>,
    /// Unique undirected edge vertex-index pairs `(v0, v1)`.
    pub edges: Vec<(u8, u8)>,
    /// Geometric center of vertices in body-local space.
    pub center: Vec3,
    /// Local AABB half-extents `[hx, hy, hz]`.
    pub half_extents: Vec3,
    /// Bounding sphere radius around `center`.
    pub bounding_radius: f32,
}

/// Half-space plane `dot(n, x) + d <= 0` (outward normal `n`).
#[derive(Debug, Clone, Copy)]
struct HalfSpace {
    n: DVec3,
    d: f64,
}

impl ConvexHull {
    /// Builds a clean, snag-free beveled box hull directly from normalized AABB bounds
    /// `[min_x, max_x, min_y, max_y, min_z, max_z]`.
    #[must_use]
    pub fn from_box_bounds(bounds: [f32; 6], bevel_xy: f32) -> Self {
        let mut min_x = f64::from(bounds[0]);
        let mut max_x = f64::from(bounds[1]);
        let mut min_y = f64::from(bounds[2]);
        let mut max_y = f64::from(bounds[3]);
        let mut min_z = f64::from(bounds[4]);
        let mut max_z = f64::from(bounds[5]);

        if !min_x.is_finite() || !max_x.is_finite() || max_x - min_x < 0.05 || max_x - min_x > 100.0
        {
            min_x = -0.5;
            max_x = 0.5;
        }
        if !min_y.is_finite() || !max_y.is_finite() || max_y - min_y < 0.05 || max_y - min_y > 100.0
        {
            min_y = -0.5;
            max_y = 0.5;
        }
        if !min_z.is_finite() || !max_z.is_finite() || max_z - min_z < 0.05 || max_z - min_z > 100.0
        {
            min_z = -0.5;
            max_z = 0.5;
        }

        let mut spaces = vec![
            HalfSpace {
                n: DVec3::new(1.0, 0.0, 0.0),
                d: -max_x,
            },
            HalfSpace {
                n: DVec3::new(-1.0, 0.0, 0.0),
                d: min_x,
            },
            HalfSpace {
                n: DVec3::new(0.0, 1.0, 0.0),
                d: -max_y,
            },
            HalfSpace {
                n: DVec3::new(0.0, -1.0, 0.0),
                d: min_y,
            },
            HalfSpace {
                n: DVec3::new(0.0, 0.0, 1.0),
                d: -max_z,
            },
            HalfSpace {
                n: DVec3::new(0.0, 0.0, -1.0),
                d: min_z,
            },
        ];

        Self::append_xy_bevels(&mut spaces, [min_x, max_x, min_y, max_y], bevel_xy);
        Self::from_half_spaces(&spaces).unwrap_or_else(|| Self::unit_box(bounds))
    }

    /// Builds a beveled convex hull from a mover's CG-space retail `planes`
    /// (`(normal, dist)` where `dot(n, p) + dist <= 0` is inside) and normalized
    /// local bounds `[min_x, max_x, min_y, max_y, min_z, max_z]`.
    ///
    /// Adds 45-degree XY corner chamfer planes (when `bevel_xy > 0.0`) to eliminate
    /// sharp corner snagging on rear taillight bars and bumpers, and falls back
    /// cleanly to [`Self::from_box_bounds`] if the plane set is empty or degenerate.
    #[must_use]
    pub fn from_planes_and_bounds(
        planes: &[([f32; 3], f32)],
        bounds: [f32; 6],
        bevel_xy: f32,
    ) -> Self {
        let mut spaces: Vec<HalfSpace> = Vec::with_capacity(planes.len() + 10);
        for &(n_arr, d_raw) in planes {
            let n_raw = DVec3::new(
                f64::from(n_arr[0]),
                f64::from(n_arr[1]),
                f64::from(n_arr[2]),
            );
            let len = n_raw.length();
            if !(len > 1e-4 && len.is_finite() && d_raw.is_finite()) {
                continue;
            }
            let n = n_raw / len;
            let d = f64::from(d_raw) / len;
            let mut merged = false;
            for existing in &mut spaces {
                if existing.n.dot(n) > 0.9995 {
                    if d > existing.d {
                        existing.d = d;
                    }
                    merged = true;
                    break;
                }
            }
            if !merged {
                spaces.push(HalfSpace { n, d });
            }
        }

        if spaces.len() < 4 {
            return Self::from_box_bounds(bounds, bevel_xy);
        }

        let min_x = f64::from(bounds[0]);
        let max_x = f64::from(bounds[1]);
        let min_y = f64::from(bounds[2]);
        let max_y = f64::from(bounds[3]);
        let min_z = f64::from(bounds[4]);
        let max_z = f64::from(bounds[5]);
        let bounds_valid = min_x.is_finite()
            && max_x.is_finite()
            && max_x > min_x + 0.05
            && max_x - min_x < 100.0
            && min_y.is_finite()
            && max_y.is_finite()
            && max_y > min_y + 0.05
            && max_y - min_y < 100.0
            && min_z.is_finite()
            && max_z.is_finite()
            && max_z > min_z + 0.05
            && max_z - min_z < 100.0;

        if bounds_valid {
            const SLACK: f64 = 0.02;
            let box_guards = [
                HalfSpace {
                    n: DVec3::new(1.0, 0.0, 0.0),
                    d: -(max_x + SLACK),
                },
                HalfSpace {
                    n: DVec3::new(-1.0, 0.0, 0.0),
                    d: min_x - SLACK,
                },
                HalfSpace {
                    n: DVec3::new(0.0, 1.0, 0.0),
                    d: -(max_y + SLACK),
                },
                HalfSpace {
                    n: DVec3::new(0.0, -1.0, 0.0),
                    d: min_y - SLACK,
                },
                HalfSpace {
                    n: DVec3::new(0.0, 0.0, 1.0),
                    d: -(max_z + SLACK),
                },
                HalfSpace {
                    n: DVec3::new(0.0, 0.0, -1.0),
                    d: min_z - SLACK,
                },
            ];
            for g in box_guards {
                if !spaces.iter().any(|s| s.n.dot(g.n) > 0.98) {
                    spaces.push(g);
                }
            }
            Self::append_xy_bevels(&mut spaces, [min_x, max_x, min_y, max_y], bevel_xy);
        }

        if let Some(hull) = Self::from_half_spaces(&spaces)
            && hull.faces.len() >= 4
            && hull.vertices.len() >= 4
            && hull.bounding_radius > 0.05
            && hull.bounding_radius < 50.0
        {
            return hull;
        }
        Self::from_box_bounds(bounds, bevel_xy)
    }

    fn append_xy_bevels(spaces: &mut Vec<HalfSpace>, xy: [f64; 4], bevel_xy: f32) {
        let [min_x, max_x, min_y, max_y] = xy;
        let width = max_x - min_x;
        let length = max_y - min_y;
        let bevel = f64::from(bevel_xy).min(0.16 * width.min(length));
        if bevel < 0.02 {
            return;
        }
        let inv_sqrt2 = core::f64::consts::FRAC_1_SQRT_2;
        let corners = [
            (DVec3::new(inv_sqrt2, inv_sqrt2, 0.0), max_x, max_y),
            (DVec3::new(-inv_sqrt2, inv_sqrt2, 0.0), min_x, max_y),
            (DVec3::new(inv_sqrt2, -inv_sqrt2, 0.0), max_x, min_y),
            (DVec3::new(-inv_sqrt2, -inv_sqrt2, 0.0), min_x, min_y),
        ];
        for (n, cx, cy) in corners {
            let corner_proj = n.x * cx + n.y * cy;
            let limit = corner_proj - bevel * inv_sqrt2;
            let d = -limit;
            if !spaces.iter().any(|s| s.n.dot(n) > 0.995) {
                spaces.push(HalfSpace { n, d });
            }
        }
    }

    /// Intersects convex half-spaces by clipping a large quad on each plane
    /// against every other half-space (exact Sutherland-Hodgman in `f64`).
    fn from_half_spaces(spaces: &[HalfSpace]) -> Option<Self> {
        if spaces.len() < 4 {
            return None;
        }
        const BIG: f64 = 200.0;
        const EPS: f64 = 1e-5;

        let mut raw_faces: Vec<(HalfSpace, Vec<DVec3>)> = Vec::with_capacity(spaces.len());

        for (i, &hs) in spaces.iter().enumerate() {
            let ref_axis = if hs.n.z.abs() < 0.9 {
                DVec3::AXIS_Z
            } else {
                DVec3::AXIS_X
            };
            let u = normalize_or_zero(ref_axis.cross(hs.n));
            let v = normalize_or_zero(hs.n.cross(u));
            let origin = hs.n * (-hs.d);

            let mut poly = vec![
                origin + (-u - v) * BIG,
                origin + (u - v) * BIG,
                origin + (u + v) * BIG,
                origin + (-u + v) * BIG,
            ];

            for (j, &clip) in spaces.iter().enumerate() {
                if i == j {
                    continue;
                }
                poly = clip_polygon_against_halfspace(&poly, clip.n, clip.d, EPS);
                if poly.len() < 3 {
                    break;
                }
            }

            let mut clean: Vec<DVec3> = Vec::with_capacity(poly.len());
            for p in poly {
                let dup = clean
                    .last()
                    .is_some_and(|prev| (*prev - p).length_sq() < 1e-8);
                if !dup {
                    clean.push(p);
                }
            }
            if clean.len() >= 2 && (clean[0] - *clean.last().expect("non-empty")).length_sq() < 1e-8
            {
                clean.pop();
            }
            if clean.len() < 3 {
                continue;
            }
            let mut area2 = DVec3::ZERO;
            let p0 = clean[0];
            for k in 1..clean.len() - 1 {
                area2 += (clean[k] - p0).cross(clean[k + 1] - p0);
            }
            if area2.length() < 1e-5 {
                continue;
            }
            if area2.dot(hs.n) < 0.0 {
                clean.reverse();
            }
            raw_faces.push((hs, clean));
        }

        if raw_faces.len() < 4 {
            return None;
        }
        if raw_faces.len() > MAX_HULL_FACES {
            raw_faces.truncate(MAX_HULL_FACES);
        }

        let mut vertices_d: Vec<DVec3> = Vec::new();
        let mut faces: Vec<HullFace> = Vec::with_capacity(raw_faces.len());
        for (hs, poly) in raw_faces {
            let mut indices: Vec<u8> = Vec::with_capacity(poly.len());
            for p in poly {
                let idx = if let Some(pos) =
                    vertices_d.iter().position(|v| (*v - p).length_sq() < 1e-6)
                {
                    pos
                } else {
                    if vertices_d.len() >= MAX_HULL_VERTS {
                        return None;
                    }
                    vertices_d.push(p);
                    vertices_d.len() - 1
                };
                if indices.last().copied() != Some(idx as u8) {
                    indices.push(idx as u8);
                }
            }
            if indices.len() >= 2 && indices.first() == indices.last() {
                indices.pop();
            }
            if indices.len() >= 3 {
                faces.push(HullFace {
                    normal: hs.n.to_vec3(),
                    dist: hs.d as f32,
                    indices,
                });
            }
        }

        if vertices_d.len() < 4 || faces.len() < 4 {
            return None;
        }

        let mut edges: Vec<(u8, u8)> = Vec::new();
        let mut edge_dirs: Vec<Vec3> = Vec::new();
        for f in &faces {
            let n = f.indices.len();
            for k in 0..n {
                let a = f.indices[k];
                let b = f.indices[(k + 1) % n];
                let key = if a < b { (a, b) } else { (b, a) };
                if !edges.contains(&key) {
                    edges.push(key);
                    let dir = normalize_or_zero(vertices_d[b as usize] - vertices_d[a as usize]);
                    if dir.length_sq() > 0.5 {
                        let dup = edge_dirs
                            .iter()
                            .any(|e| DVec3::from_vec3(*e).dot(dir).abs() > 0.998);
                        if !dup {
                            edge_dirs.push(dir.to_vec3());
                        }
                    }
                }
            }
        }

        let mut min_v = vertices_d[0];
        let mut max_v = vertices_d[0];
        let mut sum = DVec3::ZERO;
        for &v in &vertices_d {
            min_v.x = min_v.x.min(v.x);
            min_v.y = min_v.y.min(v.y);
            min_v.z = min_v.z.min(v.z);
            max_v.x = max_v.x.max(v.x);
            max_v.y = max_v.y.max(v.y);
            max_v.z = max_v.z.max(v.z);
            sum += v;
        }
        let center_d = sum / (vertices_d.len() as f64);
        let half_extents = DVec3::new(
            (max_v.x - min_v.x) * 0.5,
            (max_v.y - min_v.y) * 0.5,
            (max_v.z - min_v.z) * 0.5,
        )
        .to_vec3();

        let mut max_r2 = 0.0_f64;
        for &v in &vertices_d {
            let d2 = (v - center_d).length_sq();
            if d2 > max_r2 {
                max_r2 = d2;
            }
        }

        Some(Self {
            vertices: vertices_d.into_iter().map(DVec3::to_vec3).collect(),
            faces,
            edge_dirs,
            edges,
            center: center_d.to_vec3(),
            half_extents,
            bounding_radius: safe_sqrt(max_r2) as f32,
        })
    }

    fn unit_box(bounds: [f32; 6]) -> Self {
        let valid = |lo: f32, hi: f32| -> (f64, f64) {
            if lo.is_finite() && hi.is_finite() && hi > lo + 0.05 && hi - lo < 100.0 {
                (f64::from(lo), f64::from(hi))
            } else {
                (-0.5, 0.5)
            }
        };
        let (min_x, max_x) = valid(bounds[0], bounds[1]);
        let (min_y, max_y) = valid(bounds[2], bounds[3]);
        let (min_z, max_z) = valid(bounds[4], bounds[5]);
        let spaces = [
            HalfSpace {
                n: DVec3::AXIS_X,
                d: -max_x,
            },
            HalfSpace {
                n: DVec3::new(-1.0, 0.0, 0.0),
                d: min_x,
            },
            HalfSpace {
                n: DVec3::AXIS_Y,
                d: -max_y,
            },
            HalfSpace {
                n: DVec3::new(0.0, -1.0, 0.0),
                d: min_y,
            },
            HalfSpace {
                n: DVec3::AXIS_Z,
                d: -max_z,
            },
            HalfSpace {
                n: DVec3::new(0.0, 0.0, -1.0),
                d: min_z,
            },
        ];
        Self::from_half_spaces(&spaces).expect("axis-aligned box is always a valid convex hull")
    }

    /// Returns the world-space support vertex farthest along `dir_world`.
    #[inline]
    fn support_world(&self, pose: &Mat3x4, dir_world: DVec3) -> DVec3 {
        let dir_local = mat_inv_rotate_dir_d(pose, dir_world);
        let mut best_idx = 0usize;
        let mut best_dot = f64::NEG_INFINITY;
        for (i, &v) in self.vertices.iter().enumerate() {
            let d = DVec3::from_vec3(v).dot(dir_local);
            if d > best_dot {
                best_dot = d;
                best_idx = i;
            }
        }
        mat_transform_point_d(pose, DVec3::from_vec3(self.vertices[best_idx]))
    }

    /// Projects the hull onto unit axis `axis_world`, returning `(min_proj, max_proj)`.
    #[inline]
    fn project_interval(&self, pose: &Mat3x4, axis_world: DVec3) -> (f64, f64) {
        let dir_local = mat_inv_rotate_dir_d(pose, axis_world);
        let pos_proj = mat_pos_d(pose).dot(axis_world);
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in &self.vertices {
            let d = DVec3::from_vec3(v).dot(dir_local);
            if d < lo {
                lo = d;
            }
            if d > hi {
                hi = d;
            }
        }
        (lo + pos_proj, hi + pos_proj)
    }

    /// Returns `(closest_point, outward_normal, signed_distance)` in body-local space.
    fn closest_point_local(&self, q: DVec3) -> (DVec3, DVec3, f64) {
        let mut deepest_signed = f64::NEG_INFINITY;
        let mut nearest_face = 0usize;
        for (i, f) in self.faces.iter().enumerate() {
            let n = DVec3::from_vec3(f.normal);
            let sd = n.dot(q) + f64::from(f.dist);
            if sd > deepest_signed {
                deepest_signed = sd;
                nearest_face = i;
            }
        }
        if deepest_signed <= 0.0 {
            let n = DVec3::from_vec3(self.faces[nearest_face].normal);
            let pt = q - n * deepest_signed;
            return (pt, n, deepest_signed);
        }

        let mut best_pt = q;
        let mut best_dist_sq = f64::INFINITY;
        for f in &self.faces {
            let n = DVec3::from_vec3(f.normal);
            let sd = n.dot(q) + f64::from(f.dist);
            if sd < -1e-6 {
                continue;
            }
            let proj = q - n * sd;
            let clamped = closest_point_on_face_polygon(proj, n, &self.vertices, &f.indices);
            let d2 = (q - clamped).length_sq();
            if d2 < best_dist_sq {
                best_dist_sq = d2;
                best_pt = clamped;
            }
        }
        let diff = q - best_pt;
        let dist = diff.length();
        let n = if dist > 1e-9 {
            diff / dist
        } else {
            DVec3::from_vec3(self.faces[nearest_face].normal)
        };
        (best_pt, n, dist)
    }
}

/// Clips polygon `poly` to half-space `dot(n, x) + d <= eps`.
fn clip_polygon_against_halfspace(poly: &[DVec3], n: DVec3, d: f64, eps: f64) -> Vec<DVec3> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 2);
    let mut prev = *poly.last().expect("non-empty");
    let mut prev_dist = n.dot(prev) + d;
    let mut prev_in = prev_dist <= eps;

    for &cur in poly {
        let cur_dist = n.dot(cur) + d;
        let cur_in = cur_dist <= eps;
        if cur_in != prev_in {
            let denom = prev_dist - cur_dist;
            let t = if denom.abs() > 1e-12 {
                (prev_dist / denom).clamp(0.0, 1.0)
            } else {
                0.5
            };
            out.push(prev + (cur - prev) * t);
        }
        if cur_in {
            out.push(cur);
        }
        prev = cur;
        prev_dist = cur_dist;
        prev_in = cur_in;
    }
    out
}

fn closest_point_on_segment(p: DVec3, a: DVec3, b: DVec3) -> DVec3 {
    let ab = b - a;
    let len_sq = ab.length_sq();
    if len_sq < 1e-12 {
        return a;
    }
    let t = ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0);
    a + ab * t
}

fn closest_point_on_face_polygon(
    p_on_plane: DVec3,
    face_normal: DVec3,
    verts: &[Vec3],
    indices: &[u8],
) -> DVec3 {
    let n = indices.len();
    let mut inside = true;
    for k in 0..n {
        let a = DVec3::from_vec3(verts[indices[k] as usize]);
        let b = DVec3::from_vec3(verts[indices[(k + 1) % n] as usize]);
        let edge_out = (b - a).cross(face_normal);
        if (p_on_plane - a).dot(edge_out) > 1e-6 {
            inside = false;
            break;
        }
    }
    if inside {
        return p_on_plane;
    }
    let mut best = DVec3::from_vec3(verts[indices[0] as usize]);
    let mut best_d2 = f64::INFINITY;
    for k in 0..n {
        let a = DVec3::from_vec3(verts[indices[k] as usize]);
        let b = DVec3::from_vec3(verts[indices[(k + 1) % n] as usize]);
        let cand = closest_point_on_segment(p_on_plane, a, b);
        let d2 = (p_on_plane - cand).length_sq();
        if d2 < best_d2 {
            best_d2 = d2;
            best = cand;
        }
    }
    best
}

// ---------------------------------------------------------------------------
// Narrowphase: SAT + Sutherland-Hodgman 4-Point Contact Manifold
// ---------------------------------------------------------------------------

/// Collider primitive attached to a dynamic or kinematic body.
#[derive(Debug, Clone, PartialEq)]
pub enum ColliderShape<'a> {
    Convex(&'a ConvexHull),
    Sphere { center: Vec3, radius: f32 },
}

impl ColliderShape<'_> {
    /// Minimum characteristic half-extent (`m`) used for anti-tunneling thresholds.
    #[must_use]
    pub fn min_half_extent(&self) -> f64 {
        match self {
            Self::Convex(h) => f64::from(h.half_extents.x)
                .min(f64::from(h.half_extents.y))
                .min(f64::from(h.half_extents.z))
                .max(0.1),
            Self::Sphere { radius, .. } => f64::from(*radius).max(0.1),
        }
    }
}

/// One contact point in a [`ContactManifold`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManifoldPoint {
    /// Contact position in world space.
    pub point: DVec3,
    /// Penetration depth (`> 0` when overlapping).
    pub depth: f64,
}

/// Up to 4 coplanar contact points generated between body `A` and body `B`.
///
/// Convention: [`Self::normal`] is a unit vector pointing **from A toward B**,
/// so positive normal impulse pushes `A` along `-normal` and `B` along `+normal`.
#[derive(Debug, Clone, PartialEq)]
pub struct ContactManifold {
    pub normal: DVec3,
    pub points: Vec<ManifoldPoint>,
}

/// Computes closest points `(c1, c2)` between world segments `p1..q1` and `p2..q2`.
fn closest_points_segments(p1: DVec3, q1: DVec3, p2: DVec3, q2: DVec3) -> (DVec3, DVec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.dot(d1);
    let e = d2.dot(d2);
    let f = d2.dot(r);

    let (s, t) = if a <= 1e-12 && e <= 1e-12 {
        (0.0, 0.0)
    } else if a <= 1e-12 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-12 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s_val = if denom.abs() > 1e-12 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t_val = (b * s_val + f) / e;
            if t_val < 0.0 {
                t_val = 0.0;
                s_val = (-c / a).clamp(0.0, 1.0);
            } else if t_val > 1.0 {
                t_val = 1.0;
                s_val = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s_val, t_val)
        }
    };
    (p1 + d1 * s, p2 + d2 * t)
}

/// Reduces a clipped contact polygon to at most 4 maximally-spread points
/// (deepest point + furthest + largest triangle + largest quad).
fn reduce_manifold_points(pts: Vec<ManifoldPoint>, normal: DVec3) -> Vec<ManifoldPoint> {
    if pts.len() <= MAX_MANIFOLD_POINTS {
        return pts;
    }
    let mut chosen = [0usize; MAX_MANIFOLD_POINTS];

    let mut best0 = 0usize;
    for (i, p) in pts.iter().enumerate() {
        if p.depth > pts[best0].depth {
            best0 = i;
        }
    }
    chosen[0] = best0;

    let mut best1 = 0usize;
    let mut max_d2 = -1.0_f64;
    for (i, p) in pts.iter().enumerate() {
        let d2 = (p.point - pts[best0].point).length_sq();
        if d2 > max_d2 {
            max_d2 = d2;
            best1 = i;
        }
    }
    chosen[1] = best1;

    let mut best2 = 0usize;
    let mut max_area = -1.0_f64;
    let e01 = pts[best1].point - pts[best0].point;
    for (i, p) in pts.iter().enumerate() {
        let area = e01.cross(p.point - pts[best0].point).dot(normal).abs();
        if area > max_area {
            max_area = area;
            best2 = i;
        }
    }
    chosen[2] = best2;

    let mut best3 = 0usize;
    let mut max_quad = -1.0_f64;
    let p0 = pts[chosen[0]].point;
    let p1 = pts[chosen[1]].point;
    let p2 = pts[chosen[2]].point;
    for (i, p) in pts.iter().enumerate() {
        if i == chosen[0] || i == chosen[1] || i == chosen[2] {
            continue;
        }
        let q = p.point;
        let a1 = (p1 - p0).cross(q - p0).dot(normal).abs();
        let a2 = (p2 - p1).cross(q - p1).dot(normal).abs();
        let a3 = (p0 - p2).cross(q - p2).dot(normal).abs();
        let score = a1.max(a2).max(a3);
        if score > max_quad {
            max_quad = score;
            best3 = i;
        }
    }
    chosen[3] = best3;

    let mut out = Vec::with_capacity(MAX_MANIFOLD_POINTS);
    for &idx in &chosen {
        if !out
            .iter()
            .any(|m: &ManifoldPoint| (m.point - pts[idx].point).length_sq() < 1e-6)
        {
            out.push(pts[idx]);
        }
    }
    out
}

/// Runs exact 3D SAT + Sutherland-Hodgman manifold clipping between two convex hulls.
///
/// Returned normal points **from A toward B**.
#[must_use]
pub fn collide_convex_convex(
    hull_a: &ConvexHull,
    pose_a: &Mat3x4,
    hull_b: &ConvexHull,
    pose_b: &Mat3x4,
    both_upright_vehicles: bool,
) -> Option<ContactManifold> {
    let center_a = mat_transform_point_d(pose_a, DVec3::from_vec3(hull_a.center));
    let center_b = mat_transform_point_d(pose_b, DVec3::from_vec3(hull_b.center));
    let reach = f64::from(hull_a.bounding_radius) + f64::from(hull_b.bounding_radius) + 0.05;
    if (center_b - center_a).length_sq() > reach * reach {
        return None;
    }

    let up_a = normalize_or_zero(DVec3::new(
        f64::from(pose_a.m[6]),
        f64::from(pose_a.m[7]),
        f64::from(pose_a.m[8]),
    ));
    let up_b = normalize_or_zero(DVec3::new(
        f64::from(pose_b.m[6]),
        f64::from(pose_b.m[7]),
        f64::from(pose_b.m[8]),
    ));
    let a_upright = up_a.z > 0.75;
    let b_upright = up_b.z > 0.75;
    let ref_up = if a_upright && b_upright {
        normalize_or_zero(up_a + up_b)
    } else if a_upright {
        up_a
    } else if b_upright {
        up_b
    } else {
        DVec3::AXIS_Z
    };
    // Two ground vehicles on the same road/parking lot (neither resting on top of the other's
    // roof) must separate along horizontal bumper/side faces rather than riding up sloped
    // hood/windshield planes (`n·up > 0.35`) like a launch ramp.
    let same_ground_level = if both_upright_vehicles && (a_upright || b_upright) {
        let (min_a_u, max_a_u) = hull_a.project_interval(pose_a, ref_up);
        let (min_b_u, max_b_u) = hull_b.project_interval(pose_b, ref_up);
        let mid_a_u = 0.5 * (min_a_u + max_a_u);
        let mid_b_u = 0.5 * (min_b_u + max_b_u);
        min_a_u <= mid_b_u + 0.15 && min_b_u <= mid_a_u + 0.15
    } else {
        false
    };
    const HORIZ_MAX_UP_DOT: f64 = 0.35;

    // 1. Face normals of A.
    let mut best_a_sep = f64::NEG_INFINITY;
    let mut best_a_face = 0usize;
    let mut best_a_normal = DVec3::AXIS_X;
    let mut best_ha_sep = f64::NEG_INFINITY;
    let mut best_ha_face = 0usize;
    let mut best_ha_normal = DVec3::AXIS_X;
    let mut has_ha = false;
    for (i, f) in hull_a.faces.iter().enumerate() {
        let n_world = normalize_or_zero(mat_rotate_dir_d(pose_a, DVec3::from_vec3(f.normal)));
        let face_pt = mat_transform_point_d(
            pose_a,
            DVec3::from_vec3(hull_a.vertices[f.indices[0] as usize]),
        );
        let sup_b = hull_b.support_world(pose_b, -n_world);
        let sep = (sup_b - face_pt).dot(n_world);
        if sep > 0.0 {
            return None;
        }
        if sep > best_a_sep {
            best_a_sep = sep;
            best_a_face = i;
            best_a_normal = n_world;
        }
        if same_ground_level && n_world.dot(ref_up).abs() <= HORIZ_MAX_UP_DOT && sep > best_ha_sep {
            best_ha_sep = sep;
            best_ha_face = i;
            best_ha_normal = n_world;
            has_ha = true;
        }
    }

    // 2. Face normals of B.
    let mut best_b_sep = f64::NEG_INFINITY;
    let mut best_b_face = 0usize;
    let mut best_b_normal = DVec3::AXIS_X;
    let mut best_hb_sep = f64::NEG_INFINITY;
    let mut best_hb_face = 0usize;
    let mut best_hb_normal = DVec3::AXIS_X;
    let mut has_hb = false;
    for (i, f) in hull_b.faces.iter().enumerate() {
        let n_world = normalize_or_zero(mat_rotate_dir_d(pose_b, DVec3::from_vec3(f.normal)));
        let face_pt = mat_transform_point_d(
            pose_b,
            DVec3::from_vec3(hull_b.vertices[f.indices[0] as usize]),
        );
        let sup_a = hull_a.support_world(pose_a, -n_world);
        let sep = (sup_a - face_pt).dot(n_world);
        if sep > 0.0 {
            return None;
        }
        if sep > best_b_sep {
            best_b_sep = sep;
            best_b_face = i;
            best_b_normal = n_world;
        }
        if same_ground_level && n_world.dot(ref_up).abs() <= HORIZ_MAX_UP_DOT && sep > best_hb_sep {
            best_hb_sep = sep;
            best_hb_face = i;
            best_hb_normal = n_world;
            has_hb = true;
        }
    }

    // 3. Edge-edge cross products (skip near-parallel edges |eA x eB| < 1e-4).
    let mut best_edge_sep = f64::NEG_INFINITY;
    let mut best_edge_axis = DVec3::AXIS_X;
    let mut has_edge_axis = false;
    let ab_center = center_b - center_a;

    for &ea_loc in &hull_a.edge_dirs {
        let ea = mat_rotate_dir_d(pose_a, DVec3::from_vec3(ea_loc));
        for &eb_loc in &hull_b.edge_dirs {
            let eb = mat_rotate_dir_d(pose_b, DVec3::from_vec3(eb_loc));
            let cross = ea.cross(eb);
            let len_sq = cross.length_sq();
            if len_sq < 1e-8 {
                continue;
            }
            let mut axis = cross / safe_sqrt(len_sq);
            if axis.dot(ab_center) < 0.0 {
                axis = -axis;
            }
            let (min_a, max_a) = hull_a.project_interval(pose_a, axis);
            let (min_b, max_b) = hull_b.project_interval(pose_b, axis);
            let sep = (min_b - max_a).max(min_a - max_b);
            if sep > 0.0 {
                return None;
            }
            if (!same_ground_level || axis.dot(ref_up).abs() <= HORIZ_MAX_UP_DOT)
                && sep > best_edge_sep
            {
                best_edge_sep = sep;
                best_edge_axis = axis;
                has_edge_axis = true;
            }
        }
    }

    const FACE_REL_TOL: f64 = 0.95;
    const FACE_ABS_TOL: f64 = 0.004;

    let (eff_a_sep, eff_a_face, eff_a_normal, eff_b_sep, eff_b_face, eff_b_normal) =
        if same_ground_level && (has_ha || has_hb) {
            (
                if has_ha {
                    best_ha_sep
                } else {
                    f64::NEG_INFINITY
                },
                best_ha_face,
                best_ha_normal,
                if has_hb {
                    best_hb_sep
                } else {
                    f64::NEG_INFINITY
                },
                best_hb_face,
                best_hb_normal,
            )
        } else {
            (
                best_a_sep,
                best_a_face,
                best_a_normal,
                best_b_sep,
                best_b_face,
                best_b_normal,
            )
        };

    let best_face_sep = eff_a_sep.max(eff_b_sep);
    let use_edge = has_edge_axis && (best_edge_sep > FACE_REL_TOL * best_face_sep + FACE_ABS_TOL);

    let mut manifold = if use_edge {
        build_edge_edge_manifold(
            hull_a,
            pose_a,
            hull_b,
            pose_b,
            best_edge_axis,
            -best_edge_sep,
        )
    } else if eff_b_sep > FACE_REL_TOL * eff_a_sep + 0.001 {
        let mut m = build_face_manifold(hull_b, pose_b, eff_b_face, eff_b_normal, hull_a, pose_a);
        m.normal = -m.normal;
        m
    } else {
        build_face_manifold(hull_a, pose_a, eff_a_face, eff_a_normal, hull_b, pose_b)
    };

    if manifold.points.is_empty() {
        return None;
    }

    if same_ground_level {
        // Keep ground-level vehicle-to-vehicle separation parallel to the road plane so
        // sloped car hoods/windshields never act as vertical launch ramps.
        let mut horiz = manifold.normal - ref_up * manifold.normal.dot(ref_up);
        if horiz.length_sq() < 1e-4 {
            horiz = ab_center - ref_up * ab_center.dot(ref_up);
        }
        let n_horiz = normalize_or_zero(horiz);
        if n_horiz.length_sq() > 0.5 {
            manifold.normal = n_horiz;
        }
    }

    if both_upright_vehicles {
        apply_glancing_corner_deflection(
            hull_a,
            pose_a,
            hull_b,
            pose_b,
            center_a,
            center_b,
            &mut manifold,
        );
    }

    Some(manifold)
}

fn build_face_manifold(
    ref_hull: &ConvexHull,
    ref_pose: &Mat3x4,
    ref_face_idx: usize,
    ref_normal: DVec3,
    inc_hull: &ConvexHull,
    inc_pose: &Mat3x4,
) -> ContactManifold {
    let ref_face = &ref_hull.faces[ref_face_idx];

    let mut inc_idx = 0usize;
    let mut min_dot = f64::INFINITY;
    for (i, f) in inc_hull.faces.iter().enumerate() {
        let wn = mat_rotate_dir_d(inc_pose, DVec3::from_vec3(f.normal));
        let d = wn.dot(ref_normal);
        if d < min_dot {
            min_dot = d;
            inc_idx = i;
        }
    }

    let inc_face = &inc_hull.faces[inc_idx];
    let mut poly: Vec<DVec3> = inc_face
        .indices
        .iter()
        .map(|&vi| {
            mat_transform_point_d(inc_pose, DVec3::from_vec3(inc_hull.vertices[vi as usize]))
        })
        .collect();

    let ref_verts: Vec<DVec3> = ref_face
        .indices
        .iter()
        .map(|&vi| {
            mat_transform_point_d(ref_pose, DVec3::from_vec3(ref_hull.vertices[vi as usize]))
        })
        .collect();
    let rn = ref_verts.len();
    for k in 0..rn {
        let v0 = ref_verts[k];
        let v1 = ref_verts[(k + 1) % rn];
        let side_n = normalize_or_zero((v1 - v0).cross(ref_normal));
        if side_n.length_sq() < 0.5 {
            continue;
        }
        let side_d = -side_n.dot(v0);
        poly = clip_polygon_against_halfspace(&poly, side_n, side_d, 1e-4);
        if poly.is_empty() {
            break;
        }
    }

    let ref_plane_d = -ref_normal.dot(ref_verts[0]);
    let mut contacts: Vec<ManifoldPoint> = Vec::with_capacity(poly.len());
    for p in poly {
        let signed = ref_normal.dot(p) + ref_plane_d;
        let depth = -signed;
        if depth >= -0.01 {
            let mid = p + ref_normal * (depth.max(0.0) * 0.5);
            contacts.push(ManifoldPoint {
                point: mid,
                depth: depth.max(0.0),
            });
        }
    }

    if contacts.is_empty() {
        let sup = inc_hull.support_world(inc_pose, -ref_normal);
        let depth = (-(ref_normal.dot(sup) + ref_plane_d)).max(0.0);
        contacts.push(ManifoldPoint { point: sup, depth });
    }

    let reduced = reduce_manifold_points(contacts, ref_normal);
    ContactManifold {
        normal: ref_normal,
        points: reduced,
    }
}

fn build_edge_edge_manifold(
    hull_a: &ConvexHull,
    pose_a: &Mat3x4,
    hull_b: &ConvexHull,
    pose_b: &Mat3x4,
    axis_a_to_b: DVec3,
    depth: f64,
) -> ContactManifold {
    let pick_support_edge = |hull: &ConvexHull, pose: &Mat3x4, dir: DVec3| -> (DVec3, DVec3) {
        let mut best_score = f64::NEG_INFINITY;
        let mut best_pair = (DVec3::ZERO, DVec3::ZERO);
        for &(i0, i1) in &hull.edges {
            let p0 = mat_transform_point_d(pose, DVec3::from_vec3(hull.vertices[i0 as usize]));
            let p1 = mat_transform_point_d(pose, DVec3::from_vec3(hull.vertices[i1 as usize]));
            let score = (p0.dot(dir) + p1.dot(dir)) * 0.5;
            if score > best_score {
                best_score = score;
                best_pair = (p0, p1);
            }
        }
        best_pair
    };

    let (a0, a1) = pick_support_edge(hull_a, pose_a, axis_a_to_b);
    let (b0, b1) = pick_support_edge(hull_b, pose_b, -axis_a_to_b);
    let (ca, cb) = closest_points_segments(a0, a1, b0, b1);
    let mid = (ca + cb) * 0.5;
    ContactManifold {
        normal: axis_a_to_b,
        points: vec![ManifoldPoint {
            point: mid,
            depth: depth.max(0.0),
        }],
    }
}

/// Smoothly deflects shallow longitudinal corner clips between two nearly-parallel
/// upright vehicles toward their lateral separation axis so overtaking side-by-side
/// glides cleanly instead of dead-stopping on a bumper corner.
fn apply_glancing_corner_deflection(
    hull_a: &ConvexHull,
    pose_a: &Mat3x4,
    hull_b: &ConvexHull,
    pose_b: &Mat3x4,
    center_a: DVec3,
    center_b: DVec3,
    manifold: &mut ContactManifold,
) {
    let up_a = DVec3::new(
        f64::from(pose_a.m[6]),
        f64::from(pose_a.m[7]),
        f64::from(pose_a.m[8]),
    );
    let up_b = DVec3::new(
        f64::from(pose_b.m[6]),
        f64::from(pose_b.m[7]),
        f64::from(pose_b.m[8]),
    );
    if up_a.z < 0.8 || up_b.z < 0.8 || up_a.dot(up_b) < 0.85 {
        return;
    }
    let front_a = normalize_or_zero(DVec3::new(
        f64::from(pose_a.m[3]),
        f64::from(pose_a.m[4]),
        f64::from(pose_a.m[5]),
    ));
    let front_b = normalize_or_zero(DVec3::new(
        f64::from(pose_b.m[3]),
        f64::from(pose_b.m[4]),
        f64::from(pose_b.m[5]),
    ));
    if front_a.dot(front_b).abs() < 0.82 {
        return;
    }

    if manifold.normal.dot(front_a).abs() < 0.65 {
        return;
    }

    let right_a = normalize_or_zero(DVec3::new(
        f64::from(pose_a.m[0]),
        f64::from(pose_a.m[1]),
        f64::from(pose_a.m[2]),
    ));
    let delta = center_b - center_a;
    let lat_sep = delta.dot(right_a);
    let combined_half_w = f64::from(hull_a.half_extents.x) + f64::from(hull_b.half_extents.x);
    let lat_overlap = combined_half_w - lat_sep.abs();

    if lat_overlap > 0.0 && lat_overlap < 0.28 && lat_sep.abs() > 0.25 {
        let lat_dir = if lat_sep >= 0.0 { right_a } else { -right_a };
        let blend = (1.0 - lat_overlap / 0.28).clamp(0.0, 1.0);
        let deflected =
            normalize_or_zero(manifold.normal * (1.0 - 0.92 * blend) + lat_dir * (0.92 * blend));
        if deflected.length_sq() > 0.5 {
            manifold.normal = deflected;
            for pt in &mut manifold.points {
                pt.depth = pt.depth.min(lat_overlap);
            }
        }
    }
}

/// Narrowphase dispatcher supporting Convex-Convex, Convex-Sphere, and Sphere-Sphere.
#[must_use]
pub fn collide_shapes(
    shape_a: &ColliderShape<'_>,
    pose_a: &Mat3x4,
    shape_b: &ColliderShape<'_>,
    pose_b: &Mat3x4,
    both_upright_vehicles: bool,
) -> Option<ContactManifold> {
    match (shape_a, shape_b) {
        (ColliderShape::Convex(ha), ColliderShape::Convex(hb)) => {
            collide_convex_convex(ha, pose_a, hb, pose_b, both_upright_vehicles)
        }
        (
            ColliderShape::Sphere {
                center: ca,
                radius: ra,
            },
            ColliderShape::Sphere {
                center: cb,
                radius: rb,
            },
        ) => {
            let wa = mat_transform_point_d(pose_a, DVec3::from_vec3(*ca));
            let wb = mat_transform_point_d(pose_b, DVec3::from_vec3(*cb));
            let diff = wb - wa;
            let dist = diff.length();
            let sum_r = f64::from(*ra) + f64::from(*rb);
            if dist >= sum_r {
                return None;
            }
            let normal = if dist > 1e-6 {
                diff / dist
            } else {
                DVec3::AXIS_X
            };
            let depth = sum_r - dist;
            let point = wa + normal * (f64::from(*ra) - depth * 0.5);
            Some(ContactManifold {
                normal,
                points: vec![ManifoldPoint { point, depth }],
            })
        }
        (
            ColliderShape::Convex(ha),
            ColliderShape::Sphere {
                center: cb,
                radius: rb,
            },
        ) => collide_convex_sphere(ha, pose_a, *cb, *rb, pose_b),
        (
            ColliderShape::Sphere {
                center: ca,
                radius: ra,
            },
            ColliderShape::Convex(hb),
        ) => {
            let mut m = collide_convex_sphere(hb, pose_b, *ca, *ra, pose_a)?;
            m.normal = -m.normal;
            Some(m)
        }
    }
}

/// Evaluates narrowphase with 3-step TOI bisection when relative displacement over `dt`
/// exceeds `0.5 * min_extent` to prevent high-speed tunneling.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn collide_shapes_swept(
    shape_a: &ColliderShape<'_>,
    prev_pose_a: &Mat3x4,
    curr_pose_a: &Mat3x4,
    shape_b: &ColliderShape<'_>,
    prev_pose_b: &Mat3x4,
    curr_pose_b: &Mat3x4,
    both_upright_vehicles: bool,
) -> Option<ContactManifold> {
    let disp_a = mat_pos_d(curr_pose_a) - mat_pos_d(prev_pose_a);
    let disp_b = mat_pos_d(curr_pose_b) - mat_pos_d(prev_pose_b);
    let rel_disp = disp_a - disp_b;
    let min_ext = shape_a.min_half_extent().min(shape_b.min_half_extent());

    // Fast path: discrete overlap at end-of-tick when relative step is moderate.
    if rel_disp.length_sq() <= (0.5 * min_ext) * (0.5 * min_ext) {
        return collide_shapes(
            shape_a,
            curr_pose_a,
            shape_b,
            curr_pose_b,
            both_upright_vehicles,
        );
    }

    // High-speed closing step: probe along (0, 1] and bisect in 3 steps to locate
    // an early clean pre-tunneling contact normal.
    let mut hit_t: Option<f64> = None;
    let mut hit_manifold: Option<ContactManifold> = None;
    for &t in &[0.33, 0.66, 1.0] {
        let pa = lerp_pose(prev_pose_a, curr_pose_a, t);
        let pb = lerp_pose(prev_pose_b, curr_pose_b, t);
        if let Some(m) = collide_shapes(shape_a, &pa, shape_b, &pb, both_upright_vehicles) {
            hit_t = Some(t);
            hit_manifold = Some(m);
            break;
        }
    }
    let mut hi = hit_t?;
    let mut lo = (hi - 0.33).max(0.0);
    let mut best = hit_manifold?;
    for _ in 0..3 {
        let mid = 0.5 * (lo + hi);
        let pa = lerp_pose(prev_pose_a, curr_pose_a, mid);
        let pb = lerp_pose(prev_pose_b, curr_pose_b, mid);
        if let Some(m) = collide_shapes(shape_a, &pa, shape_b, &pb, both_upright_vehicles) {
            hi = mid;
            best = m;
        } else {
            lo = mid;
        }
    }

    if hi < 1.0 {
        // When both bodies still overlap at end-of-tick without flipping normal, prefer
        // the exact `t = 1.0` manifold so Split Impulse sees true penetration depth and
        // lever arms relative to `curr_pose`. Otherwise (true tunneling / flipped normal),
        // project the pre-tunneling TOI manifold forward to `t = 1.0`.
        if let Some(curr_m) = collide_shapes(
            shape_a,
            curr_pose_a,
            shape_b,
            curr_pose_b,
            both_upright_vehicles,
        ) && curr_m.normal.dot(best.normal) > 0.5
        {
            return Some(curr_m);
        }
        let rem = (1.0 - hi).clamp(0.0, 1.0);
        let mid_shift = (disp_a + disp_b) * (0.5 * rem);
        let extra_depth = (rel_disp.dot(best.normal) * rem).max(0.0);
        for mp in &mut best.points {
            mp.point += mid_shift;
            mp.depth += extra_depth;
        }
    }
    Some(best)
}

fn collide_convex_sphere(
    hull_a: &ConvexHull,
    pose_a: &Mat3x4,
    sphere_center_b: Vec3,
    sphere_radius_b: f32,
    pose_b: &Mat3x4,
) -> Option<ContactManifold> {
    let center_b_w = mat_transform_point_d(pose_b, DVec3::from_vec3(sphere_center_b));
    let center_a_w = mat_transform_point_d(pose_a, DVec3::from_vec3(hull_a.center));
    let reach = f64::from(hull_a.bounding_radius) + f64::from(sphere_radius_b) + 0.05;
    if (center_b_w - center_a_w).length_sq() > reach * reach {
        return None;
    }

    let q_local = mat_inv_rotate_dir_d(pose_a, center_b_w - mat_pos_d(pose_a));
    let (closest_loc, normal_loc, signed_dist) = hull_a.closest_point_local(q_local);
    let r = f64::from(sphere_radius_b);
    if signed_dist >= r {
        return None;
    }
    let depth = r - signed_dist;
    let normal_w = normalize_or_zero(mat_rotate_dir_d(pose_a, normal_loc));
    let point_w = mat_transform_point_d(pose_a, closest_loc);
    Some(ContactManifold {
        normal: normal_w,
        points: vec![ManifoldPoint {
            point: point_w,
            depth,
        }],
    })
}

// ---------------------------------------------------------------------------
// Iterative Sequential Impulse (PGS) + 3-DOF Kingpin + Split Impulse Solver
// ---------------------------------------------------------------------------

/// Rigid body input/output state for [`solve_contact_island`].
#[derive(Debug, Clone, PartialEq)]
pub struct SolverBody {
    pub pos: DVec3,
    pub rot: Mat3x4,
    pub vel: DVec3,
    /// World-space angular velocity `omega` (`rad/s`).
    pub omega: DVec3,
    /// Inverse mass (`0.0` for immovable/static bodies; remote MP bodies use
    /// real mass during solve and discard writes if `apply_outputs == false`).
    pub inv_mass: f64,
    /// Inverse principal local inertia `[1/Ix, 1/Iy, 1/Iz]`.
    pub inv_inertia_local: DVec3,
    /// Local principal inertia `[Ix, Iy, Iz]` for `world_spin` angular momentum conversion.
    pub inertia_local: DVec3,
    /// True for wheeled vehicles on `Car_V` suspension (enables anti-catapult
    /// vertical lever-arm attenuation on lateral impacts).
    pub is_wheeled_vehicle: bool,
    /// Split-impulse positional velocity accumulator (output).
    pub pseudo_vel: DVec3,
    /// Split-impulse angular velocity accumulator (output).
    pub pseudo_omega: DVec3,
}

impl SolverBody {
    /// Creates a [`SolverBody`] from OpenKOR body state.
    #[must_use]
    pub fn from_mover(
        pose: &Mat3x4,
        vel: [f32; 3],
        local_spin: [f32; 3],
        mass: f32,
        inertia_local: [f32; 3],
        is_dynamic: bool,
        is_wheeled_vehicle: bool,
    ) -> Self {
        let inv_mass = if is_dynamic && mass > 1e-3 && mass.is_finite() {
            1.0 / f64::from(mass)
        } else {
            0.0
        };
        let inv_i = |v: f32| -> f64 {
            if is_dynamic && v > 1e-3 && v.is_finite() {
                1.0 / f64::from(v)
            } else {
                0.0
            }
        };
        let omega_local = DVec3::new(
            f64::from(local_spin[0]),
            f64::from(local_spin[1]),
            f64::from(local_spin[2]),
        );
        let omega_world = mat_rotate_dir_d(pose, omega_local);
        let pitch_roll_scale = if is_wheeled_vehicle && f64::from(pose.m[8]) > 0.7 {
            WHEELED_PITCH_ROLL_INV_INERTIA_SCALE
        } else {
            1.0
        };
        Self {
            pos: mat_pos_d(pose),
            rot: *pose,
            vel: DVec3::new(f64::from(vel[0]), f64::from(vel[1]), f64::from(vel[2])),
            omega: omega_world,
            inv_mass,
            inv_inertia_local: DVec3::new(
                inv_i(inertia_local[0]) * pitch_roll_scale,
                inv_i(inertia_local[1]) * pitch_roll_scale,
                inv_i(inertia_local[2]),
            ),
            inertia_local: DVec3::new(
                f64::from(inertia_local[0]).max(1e-3),
                f64::from(inertia_local[1]).max(1e-3),
                f64::from(inertia_local[2]).max(1e-3),
            ),
            is_wheeled_vehicle,
            pseudo_vel: DVec3::ZERO,
            pseudo_omega: DVec3::ZERO,
        }
    }

    /// Converts solved world-space angular velocity back to body-local `local_spin`.
    #[must_use]
    pub fn local_spin_out(&self) -> [f32; 3] {
        let loc = mat_inv_rotate_dir_d(&self.rot, self.omega);
        [loc.x as f32, loc.y as f32, loc.z as f32]
    }

    /// Converts solved world-space angular velocity into OpenKOR world angular momentum
    /// `L = R * (I_local * omega_local)` (`MovingItemState::world_spin` / `CabFleet::set_velocity`).
    #[must_use]
    pub fn world_angular_momentum_out(&self) -> [f32; 3] {
        let loc = mat_inv_rotate_dir_d(&self.rot, self.omega);
        let l_loc = DVec3::new(
            loc.x * self.inertia_local.x,
            loc.y * self.inertia_local.y,
            loc.z * self.inertia_local.z,
        );
        let l_world = mat_rotate_dir_d(&self.rot, l_loc);
        [l_world.x as f32, l_world.y as f32, l_world.z as f32]
    }

    /// Computes Split Impulse linear position correction `dpos` for step `dt`.
    #[must_use]
    pub fn split_pos_delta(&self, dt: f64) -> DVec3 {
        self.pseudo_vel * dt
    }

    /// Computes Split Impulse angular correction `dtheta` for step `dt`, suppressing
    /// unwanted roll/pitch on upright wheeled vehicles.
    #[must_use]
    pub fn split_rot_delta(&self, dt: f64) -> DVec3 {
        let d = self.pseudo_omega * dt;
        if self.is_wheeled_vehicle {
            DVec3::new(d.x * 0.15, d.y * 0.15, d.z)
        } else {
            d
        }
    }
}

/// Pairwise contact manifold input into [`solve_contact_island`].
#[derive(Debug, Clone)]
pub struct ContactPairInput {
    pub body_a: usize,
    pub body_b: usize,
    pub manifold: ContactManifold,
    pub restitution: f64,
    pub friction: f64,
}

/// 3-DOF ball-and-socket fifth-wheel kingpin constraint solved jointly inside
/// [`solve_contact_island`] for coupled tractor-trailer pairs (replacing dead
/// retail `car_hitch_impulse`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HitchConstraintInput {
    pub body_a: usize,
    pub body_b: usize,
    /// Anchor offset on `body_a` in `body_a` local CG space.
    pub anchor_local_a: Vec3,
    /// Anchor offset on `body_b` in `body_b` local CG space.
    pub anchor_local_b: Vec3,
}

/// Per-pair solved impulse summary for downstream damage/sparks/sound/guilt hooks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContactPairResult {
    pub body_a: usize,
    pub body_b: usize,
    /// Representative world contact point (manifold centroid, avoiding roof-corner bias).
    pub point: DVec3,
    /// Unit contact normal pointing **A -> B**.
    pub normal: DVec3,
    /// Total accumulated normal impulse scalar (`N·s`, `>= 0`).
    pub total_normal_impulse: f64,
}

struct PreparedPoint {
    r_a_eff: DVec3,
    r_b_eff: DVec3,
    depth: f64,
    eff_mass_n: f64,
    t1: DVec3,
    t2: DVec3,
    eff_mass_t1: f64,
    eff_mass_t2: f64,
    restitution_bias: f64,
    lambda_n: f64,
    lambda_t1: f64,
    lambda_t2: f64,
    lambda_pos: f64,
}

struct PreparedPair {
    body_a: usize,
    body_b: usize,
    normal: DVec3,
    friction: f64,
    rep_point: DVec3,
    points: Vec<PreparedPoint>,
}

struct PreparedHitch {
    body_a: usize,
    body_b: usize,
    r_a: DVec3,
    r_b: DVec3,
    pos_error: DVec3,
    k_mat: [[f64; 3]; 3],
}

#[inline]
fn effective_arm(body: &SolverBody, arm: DVec3, _normal: DVec3) -> DVec3 {
    if body.is_wheeled_vehicle {
        DVec3::new(
            arm.x,
            arm.y,
            arm.z.clamp(-LATERAL_ARM_Z_CLAMP, LATERAL_ARM_Z_CLAMP),
        )
    } else {
        arm
    }
}

#[inline]
fn directional_eff_mass(a: &SolverBody, b: &SolverBody, r_a: DVec3, r_b: DVec3, dir: DVec3) -> f64 {
    let rn_a = r_a.cross(dir);
    let rn_b = r_b.cross(dir);
    let ang_a = apply_inv_inertia_world(&a.rot, a.inv_inertia_local, rn_a)
        .cross(r_a)
        .dot(dir);
    let ang_b = apply_inv_inertia_world(&b.rot, b.inv_inertia_local, rn_b)
        .cross(r_b)
        .dot(dir);
    let k = a.inv_mass + b.inv_mass + ang_a.max(0.0) + ang_b.max(0.0);
    if k > 1e-12 { 1.0 / k } else { 0.0 }
}

/// Builds the 3x3 effective inverse-mass matrix `K` for a 3-DOF ball-and-socket joint
/// between `a` (arm `r_a`) and `b` (arm `r_b`): column `c` is the relative anchor
/// acceleration induced by a unit impulse along world axis `e_c`.
fn build_hitch_k_matrix(a: &SolverBody, b: &SolverBody, r_a: DVec3, r_b: DVec3) -> [[f64; 3]; 3] {
    let axes = [DVec3::AXIS_X, DVec3::AXIS_Y, DVec3::AXIS_Z];
    let mut k = [[0.0_f64; 3]; 3];
    for (col, &e) in axes.iter().enumerate() {
        let da = e * a.inv_mass
            + apply_inv_inertia_world(&a.rot, a.inv_inertia_local, r_a.cross(e)).cross(r_a);
        let db = e * b.inv_mass
            + apply_inv_inertia_world(&b.rot, b.inv_inertia_local, r_b.cross(e)).cross(r_b);
        let v = da + db;
        k[0][col] = v.x;
        k[1][col] = v.y;
        k[2][col] = v.z;
    }
    k
}

/// Jointly solves velocity impulses (Sequential Impulse PGS with radial 2D Coulomb
/// friction cone), coupled 3-DOF fifth-wheel kingpin constraints, and `dt`-normalized
/// Split Impulse positional depenetration for all active bodies in one tick.
pub fn solve_contact_island(
    bodies: &mut [SolverBody],
    pairs: &[ContactPairInput],
    hitches: &[HitchConstraintInput],
    dt: f64,
) -> Vec<ContactPairResult> {
    if pairs.is_empty() || dt <= 1e-6 {
        return Vec::new();
    }

    for b in bodies.iter_mut() {
        b.pseudo_vel = DVec3::ZERO;
        b.pseudo_omega = DVec3::ZERO;
    }

    // 1. Pre-step contacts.
    let mut prepared: Vec<PreparedPair> = Vec::with_capacity(pairs.len());
    for pair in pairs {
        if pair.body_a >= bodies.len()
            || pair.body_b >= bodies.len()
            || pair.body_a == pair.body_b
            || pair.manifold.points.is_empty()
        {
            continue;
        }
        let a = &bodies[pair.body_a];
        let b = &bodies[pair.body_b];
        if a.inv_mass == 0.0 && b.inv_mass == 0.0 {
            continue;
        }
        let n = normalize_or_zero(pair.manifold.normal);
        if n.length_sq() < 0.5 {
            continue;
        }

        let mut pt_sum = DVec3::ZERO;
        let mut pts = Vec::with_capacity(pair.manifold.points.len());

        for mp in &pair.manifold.points {
            pt_sum += mp.point;
            let r_a = mp.point - a.pos;
            let r_b = mp.point - b.pos;
            let r_a_eff = effective_arm(a, r_a, n);
            let r_b_eff = effective_arm(b, r_b, n);

            let va = a.vel + a.omega.cross(r_a_eff);
            let vb = b.vel + b.omega.cross(r_b_eff);
            let rel_v = vb - va;
            let vn = rel_v.dot(n);

            let restitution_bias = if -vn > RESTITUTION_SLOP {
                pair.restitution * (-vn - RESTITUTION_SLOP)
            } else {
                0.0
            };

            let (t1, t2) = build_tangent_basis(n, rel_v);
            let eff_mass_n = directional_eff_mass(a, b, r_a_eff, r_b_eff, n);
            let eff_mass_t1 = directional_eff_mass(a, b, r_a_eff, r_b_eff, t1);
            let eff_mass_t2 = directional_eff_mass(a, b, r_a_eff, r_b_eff, t2);

            pts.push(PreparedPoint {
                r_a_eff,
                r_b_eff,
                depth: mp.depth,
                eff_mass_n,
                t1,
                t2,
                eff_mass_t1,
                eff_mass_t2,
                restitution_bias,
                lambda_n: 0.0,
                lambda_t1: 0.0,
                lambda_t2: 0.0,
                lambda_pos: 0.0,
            });
        }

        let rep_point = pt_sum * (1.0 / pair.manifold.points.len() as f64);
        prepared.push(PreparedPair {
            body_a: pair.body_a,
            body_b: pair.body_b,
            normal: n,
            friction: pair.friction,
            rep_point,
            points: pts,
        });
    }

    // 1b. Pre-step 3-DOF fifth-wheel kingpin constraints for coupled tractor-trailers.
    let mut prepared_hitches: Vec<PreparedHitch> = Vec::with_capacity(hitches.len());
    for h in hitches {
        if h.body_a >= bodies.len() || h.body_b >= bodies.len() || h.body_a == h.body_b {
            continue;
        }
        let a = &bodies[h.body_a];
        let b = &bodies[h.body_b];
        if a.inv_mass == 0.0 && b.inv_mass == 0.0 {
            continue;
        }
        let wa = mat_transform_point_d(&a.rot, DVec3::from_vec3(h.anchor_local_a));
        let wb = mat_transform_point_d(&b.rot, DVec3::from_vec3(h.anchor_local_b));
        let r_a = wa - a.pos;
        let r_b = wb - b.pos;
        let k_mat = build_hitch_k_matrix(a, b, r_a, r_b);
        prepared_hitches.push(PreparedHitch {
            body_a: h.body_a,
            body_b: h.body_b,
            r_a,
            r_b,
            pos_error: wb - wa,
            k_mat,
        });
    }

    // 2. Velocity Sequential Impulse iterations (contacts + coupled 3-DOF kingpins).
    for _ in 0..VELOCITY_ITERATIONS {
        for pair in &mut prepared {
            let n = pair.normal;
            let mu = pair.friction;
            let ia = pair.body_a;
            let ib = pair.body_b;

            for pt in &mut pair.points {
                if pt.eff_mass_n <= 0.0 {
                    continue;
                }
                let va = bodies[ia].vel + bodies[ia].omega.cross(pt.r_a_eff);
                let vb = bodies[ib].vel + bodies[ib].omega.cross(pt.r_b_eff);
                let rel_v = vb - va;
                let vn = rel_v.dot(n);

                let delta_n = -(vn - pt.restitution_bias) * pt.eff_mass_n;
                let old_n = pt.lambda_n;
                pt.lambda_n = (old_n + delta_n).max(0.0);
                let j_n = pt.lambda_n - old_n;
                if j_n.abs() > 1e-12 {
                    let imp = n * j_n;
                    apply_velocity_impulse(&mut bodies[ia], -imp, pt.r_a_eff);
                    apply_velocity_impulse(&mut bodies[ib], imp, pt.r_b_eff);
                }

                // Coupled radial 2D Coulomb friction cone: |lambda_t| <= mu * lambda_n.
                if mu > 0.0 && pt.lambda_n > 0.0 {
                    let va2 = bodies[ia].vel + bodies[ia].omega.cross(pt.r_a_eff);
                    let vb2 = bodies[ib].vel + bodies[ib].omega.cross(pt.r_b_eff);
                    let rel_v2 = vb2 - va2;

                    let d1 = -rel_v2.dot(pt.t1) * pt.eff_mass_t1;
                    let d2 = -rel_v2.dot(pt.t2) * pt.eff_mass_t2;

                    let old_t1 = pt.lambda_t1;
                    let old_t2 = pt.lambda_t2;
                    let mut new_t1 = old_t1 + d1;
                    let mut new_t2 = old_t2 + d2;

                    let max_t = mu * pt.lambda_n;
                    let mag_sq = new_t1 * new_t1 + new_t2 * new_t2;
                    if mag_sq > max_t * max_t {
                        let inv_mag = max_t / safe_sqrt(mag_sq);
                        new_t1 *= inv_mag;
                        new_t2 *= inv_mag;
                    }
                    pt.lambda_t1 = new_t1;
                    pt.lambda_t2 = new_t2;

                    let jt1 = new_t1 - old_t1;
                    let jt2 = new_t2 - old_t2;
                    if jt1.abs() > 1e-12 || jt2.abs() > 1e-12 {
                        let imp_t = pt.t1 * jt1 + pt.t2 * jt2;
                        apply_velocity_impulse(&mut bodies[ia], -imp_t, pt.r_a_eff);
                        apply_velocity_impulse(&mut bodies[ib], imp_t, pt.r_b_eff);
                    }
                }
            }
        }

        for h in &prepared_hitches {
            let va = bodies[h.body_a].vel + bodies[h.body_a].omega.cross(h.r_a);
            let vb = bodies[h.body_b].vel + bodies[h.body_b].omega.cross(h.r_b);
            let rhs = -(vb - va);
            let imp = solve_3x3(h.k_mat, rhs);
            if imp.length_sq() > 1e-18 {
                apply_velocity_impulse(&mut bodies[h.body_a], -imp, h.r_a);
                apply_velocity_impulse(&mut bodies[h.body_b], imp, h.r_b);
            }
        }
    }

    // 3. Split Impulse positional depenetration iterations (zero velocity energy injection!).
    let inv_dt = 1.0 / dt;
    for _ in 0..POSITION_ITERATIONS {
        for pair in &mut prepared {
            let n = pair.normal;
            let ia = pair.body_a;
            let ib = pair.body_b;
            for pt in &mut pair.points {
                if pt.eff_mass_n <= 0.0 || pt.depth <= PENETRATION_SLOP {
                    continue;
                }
                let target_sep_vel = ((pt.depth - PENETRATION_SLOP) * SPLIT_BAUMGARTE * inv_dt)
                    .min(MAX_DEPENETRATION_SPEED);
                let pva = bodies[ia].pseudo_vel + bodies[ia].pseudo_omega.cross(pt.r_a_eff);
                let pvb = bodies[ib].pseudo_vel + bodies[ib].pseudo_omega.cross(pt.r_b_eff);
                let pvn = (pvb - pva).dot(n);

                let delta_p = (target_sep_vel - pvn) * pt.eff_mass_n;
                let old_p = pt.lambda_pos;
                pt.lambda_pos = (old_p + delta_p).max(0.0);
                let jp = pt.lambda_pos - old_p;
                if jp.abs() > 1e-12 {
                    let imp = n * jp;
                    apply_pseudo_impulse(&mut bodies[ia], -imp, pt.r_a_eff);
                    apply_pseudo_impulse(&mut bodies[ib], imp, pt.r_b_eff);
                }
            }
        }

        for h in &prepared_hitches {
            let pva = bodies[h.body_a].pseudo_vel + bodies[h.body_a].pseudo_omega.cross(h.r_a);
            let pvb = bodies[h.body_b].pseudo_vel + bodies[h.body_b].pseudo_omega.cross(h.r_b);
            let bias = -h.pos_error * (HITCH_SPLIT_BAUMGARTE * inv_dt);
            let rhs = bias - (pvb - pva);
            let imp = solve_3x3(h.k_mat, rhs);
            if imp.length_sq() > 1e-18 {
                apply_pseudo_impulse(&mut bodies[h.body_a], -imp, h.r_a);
                apply_pseudo_impulse(&mut bodies[h.body_b], imp, h.r_b);
            }
        }
    }

    for b in bodies.iter_mut() {
        if b.inv_mass > 0.0 {
            let v_len = b.vel.length();
            if v_len > MAX_SOLVER_SPEED {
                b.vel *= MAX_SOLVER_SPEED / v_len;
            }
            let w_len = b.omega.length();
            if w_len > MAX_SOLVER_OMEGA {
                b.omega *= MAX_SOLVER_OMEGA / w_len;
            }
            let pv_len = b.pseudo_vel.length();
            if pv_len > MAX_DEPENETRATION_SPEED {
                b.pseudo_vel *= MAX_DEPENETRATION_SPEED / pv_len;
            }
        }
    }

    prepared
        .into_iter()
        .map(|p| {
            let mut total_n = 0.0_f64;
            for pt in &p.points {
                total_n += pt.lambda_n;
            }
            ContactPairResult {
                body_a: p.body_a,
                body_b: p.body_b,
                point: p.rep_point,
                normal: p.normal,
                total_normal_impulse: total_n,
            }
        })
        .collect()
}

#[inline]
fn apply_velocity_impulse(body: &mut SolverBody, impulse: DVec3, arm: DVec3) {
    if body.inv_mass <= 0.0 {
        return;
    }
    body.vel += impulse * body.inv_mass;
    let torque = arm.cross(impulse);
    body.omega += apply_inv_inertia_world(&body.rot, body.inv_inertia_local, torque);
}

#[inline]
fn apply_pseudo_impulse(body: &mut SolverBody, impulse: DVec3, arm: DVec3) {
    if body.inv_mass <= 0.0 {
        return;
    }
    body.pseudo_vel += impulse * body.inv_mass;
    let torque = arm.cross(impulse);
    body.pseudo_omega += apply_inv_inertia_world(&body.rot, body.inv_inertia_local, torque);
}

// ---------------------------------------------------------------------------
// Modern Static Wall / Guardrail Contact Solver (1-body SI + anti-catapult)
// ---------------------------------------------------------------------------

/// Input for [`solve_static_wall_contact`].
#[derive(Debug, Clone, Copy)]
pub struct StaticWallContactInput {
    pub pose: Mat3x4,
    pub vel: [f32; 3],
    pub local_spin: [f32; 3],
    pub mass: f32,
    pub inertia_local: [f32; 3],
    pub contact_point: [f32; 3],
    /// Outward surface normal pointing **from wall toward vehicle**.
    pub contact_normal: [f32; 3],
    pub restitution: f64,
    pub friction: f64,
    pub is_wheeled_vehicle: bool,
}

/// Output of [`solve_static_wall_contact`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticWallContactOutput {
    pub new_vel: [f32; 3],
    pub new_local_spin: [f32; 3],
    /// Applied normal impulse magnitude (`N·s`).
    pub normal_impulse: f64,
}

/// Solves a single-body collision against static world geometry (guardrail, wall,
/// tunnel, bridge rail) using physically accurate 3D impulse + Coulomb friction
/// with wheeled-vehicle vertical lever-arm clamping to prevent wall-scrape catapults.
#[must_use]
pub fn solve_static_wall_contact(inp: &StaticWallContactInput) -> StaticWallContactOutput {
    let n = normalize_or_zero(DVec3::new(
        f64::from(inp.contact_normal[0]),
        f64::from(inp.contact_normal[1]),
        f64::from(inp.contact_normal[2]),
    ));
    if n.length_sq() < 0.5 || inp.mass <= 1e-3 || !inp.mass.is_finite() {
        return StaticWallContactOutput {
            new_vel: inp.vel,
            new_local_spin: inp.local_spin,
            normal_impulse: 0.0,
        };
    }

    let mut body = SolverBody::from_mover(
        &inp.pose,
        inp.vel,
        inp.local_spin,
        inp.mass,
        inp.inertia_local,
        true,
        inp.is_wheeled_vehicle,
    );
    let pt = DVec3::new(
        f64::from(inp.contact_point[0]),
        f64::from(inp.contact_point[1]),
        f64::from(inp.contact_point[2]),
    );
    let r_raw = pt - body.pos;
    let r_eff = effective_arm(&body, r_raw, n);

    let v_pt = body.vel + body.omega.cross(r_eff);
    let vn = v_pt.dot(n);
    if vn >= 0.0 {
        return StaticWallContactOutput {
            new_vel: inp.vel,
            new_local_spin: inp.local_spin,
            normal_impulse: 0.0,
        };
    }

    let rn = r_eff.cross(n);
    let ang_term = apply_inv_inertia_world(&body.rot, body.inv_inertia_local, rn)
        .cross(r_eff)
        .dot(n);
    let k_n = body.inv_mass + ang_term.max(0.0);
    if k_n <= 1e-12 {
        return StaticWallContactOutput {
            new_vel: inp.vel,
            new_local_spin: inp.local_spin,
            normal_impulse: 0.0,
        };
    }

    let e = if -vn > RESTITUTION_SLOP {
        inp.restitution
    } else {
        0.0
    };
    let j_n = (-(1.0 + e) * vn / k_n).max(0.0);
    apply_velocity_impulse(&mut body, n * j_n, r_eff);

    if inp.friction > 0.0 && j_n > 0.0 {
        let v_after = body.vel + body.omega.cross(r_eff);
        let vt = v_after - n * v_after.dot(n);
        let vt_len = vt.length();
        if vt_len > 1e-5 {
            let t_dir = vt / vt_len;
            let rt = r_eff.cross(t_dir);
            let ang_t = apply_inv_inertia_world(&body.rot, body.inv_inertia_local, rt)
                .cross(r_eff)
                .dot(t_dir);
            let k_t = body.inv_mass + ang_t.max(0.0);
            if k_t > 1e-12 {
                let j_t = (vt_len / k_t).min(inp.friction * j_n);
                apply_velocity_impulse(&mut body, -t_dir * j_t, r_eff);
            }
        }
    }

    let v_len = body.vel.length();
    if v_len > MAX_SOLVER_SPEED {
        body.vel *= MAX_SOLVER_SPEED / v_len;
    }
    let w_len = body.omega.length();
    if w_len > MAX_SOLVER_OMEGA {
        body.omega *= MAX_SOLVER_OMEGA / w_len;
    }

    StaticWallContactOutput {
        new_vel: [body.vel.x as f32, body.vel.y as f32, body.vel.z as f32],
        new_local_spin: body.local_spin_out(),
        normal_impulse: j_n,
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn box_hull(hx: f32, hy: f32, hz: f32, bevel_xy: f32) -> ConvexHull {
        ConvexHull::from_box_bounds([-hx, hx, -hy, hy, -hz, hz], bevel_xy)
    }

    #[test]
    fn beveled_vehicle_hull_is_valid_and_has_chamfer_faces() {
        let hull = box_hull(1.25, 3.6, 1.4, VEHICLE_CORNER_BEVEL_XY);
        assert_eq!(hull.faces.len(), 10);
        assert_eq!(hull.vertices.len(), 16);
        assert!(hull.bounding_radius > 3.6);
        assert!((hull.half_extents.x - 1.25).abs() < 1e-3);
        assert!((hull.half_extents.y - 3.6).abs() < 1e-3);
    }

    #[test]
    fn beveled_from_planes_handles_sloped_tractor_and_empty_fallback() {
        let planes = [
            ([1.0, 0.0, 0.0], -1.2),
            ([-1.0, 0.0, 0.0], -1.2),
            ([0.0, 1.0, 0.0], -3.2),
            ([0.0, -1.0, 0.0], -3.2),
            ([0.0, 0.0, 1.0], -1.5),
            ([0.0, 0.0, -1.0], -1.0),
            ([0.0, -0.5, 0.866_025_4], -1.6),
        ];
        let bounds = [-1.2, 1.2, -3.2, 3.2, -1.0, 1.5];
        let hull = ConvexHull::from_planes_and_bounds(&planes, bounds, VEHICLE_CORNER_BEVEL_XY);
        assert!(hull.faces.len() >= 7);
        assert!(hull.vertices.len() >= 8);

        let fallback = ConvexHull::from_planes_and_bounds(&[], bounds, VEHICLE_CORNER_BEVEL_XY);
        assert_eq!(fallback.faces.len(), 10);
        assert!(fallback.bounding_radius > 3.2);
    }

    #[test]
    fn face_face_side_collision_produces_multi_point_manifold() {
        let truck = box_hull(1.25, 3.5, 1.4, VEHICLE_CORNER_BEVEL_XY);
        let car = box_hull(0.95, 2.2, 0.75, VEHICLE_CORNER_BEVEL_XY);
        let pose_a = Mat3x4::translation(Vec3::new(0.0, 0.0, 1.4));
        let pose_b = Mat3x4::translation(Vec3::new(2.10, 0.0, 0.8));

        let m = collide_convex_convex(&truck, &pose_a, &car, &pose_b, true)
            .expect("expected side-by-side contact");
        assert!(m.normal.x > 0.95, "expected +X normal, got {:?}", m.normal);
        assert!(
            m.points.len() >= 2,
            "expected multi-point manifold, got {}",
            m.points.len()
        );
        assert!((m.points[0].depth - 0.10).abs() < 0.02);
    }

    #[test]
    fn edge_edge_and_sphere_contacts_detect_cleanly() {
        // Two tilted boxes meeting edge-to-edge.
        let b = box_hull(1.0, 1.0, 1.0, 0.0);
        let pa = Mat3x4::rotation_z(core::f32::consts::FRAC_PI_4)
            .mul_mat(&Mat3x4::translation(Vec3::new(0.0, 0.0, 0.0)));
        let pb = Mat3x4::rotation_x(core::f32::consts::FRAC_PI_4)
            .mul_mat(&Mat3x4::translation(Vec3::new(0.0, 2.70, 0.0)));
        let m = collide_convex_convex(&b, &pa, &b, &pb, false).expect("expected edge-edge contact");
        assert!(m.normal.y > 0.8, "normal={:?}", m.normal);
        assert!(!m.points.is_empty());

        // Convex vs Sphere.
        let s = ColliderShape::Sphere {
            center: Vec3::ZERO,
            radius: 0.6,
        };
        let ps = Mat3x4::translation(Vec3::new(1.45, 0.0, 0.0));
        let ms = collide_shapes(
            &ColliderShape::Convex(&b),
            &Mat3x4::IDENTITY,
            &s,
            &ps,
            false,
        )
        .expect("expected convex-sphere contact");
        assert!(ms.normal.x > 0.95);
        assert!((ms.points[0].depth - 0.15).abs() < 0.02);
    }

    #[test]
    fn zil_rear_corner_overtake_glances_sideways_without_dead_stop() {
        let zil = box_hull(1.25, 3.6, 1.35, VEHICLE_CORNER_BEVEL_XY);
        let car = box_hull(0.95, 2.3, 0.75, VEHICLE_CORNER_BEVEL_XY);

        // Overlap across the rear-right / front-left corner (~0.18 m laterally, ~0.30 m longitudinally).
        let pose_zil = Mat3x4::translation(Vec3::new(0.0, 5.60, 1.35));
        let pose_car = Mat3x4::translation(Vec3::new(2.02, 0.0, 0.75));

        let m = collide_convex_convex(&zil, &pose_zil, &car, &pose_car, true)
            .expect("expected corner clip contact");
        assert!(
            m.normal.x > 0.65,
            "corner clip must deflect sideways, got normal {:?}",
            m.normal
        );

        // ZIL is ahead at 15 m/s; faster car in the right lane overtakes at 25 m/s
        // and clips ZIL's rear-right corner (the classic BackBumper1 snag geometry).
        let mut bodies = vec![
            SolverBody::from_mover(
                &pose_zil,
                [0.0, 15.0, 0.0],
                [0.0; 3],
                9_000.0,
                [12_000.0, 28_000.0, 30_000.0],
                true,
                true,
            ),
            SolverBody::from_mover(
                &pose_car,
                [0.0, 25.0, 0.0],
                [0.0; 3],
                1_500.0,
                [1_200.0, 2_400.0, 2_800.0],
                true,
                true,
            ),
        ];
        let pairs = vec![ContactPairInput {
            body_a: 0,
            body_b: 1,
            manifold: m,
            restitution: VEHICLE_VEHICLE_RESTITUTION,
            friction: VEHICLE_VEHICLE_FRICTION,
        }];
        let _ = solve_contact_island(&mut bodies, &pairs, &[], 1.0 / 60.0);

        assert!(
            bodies[0].vel.y > 14.0,
            "ZIL should not be dragged to a stop: v={:?}",
            bodies[0].vel
        );
        assert!(
            bodies[1].vel.y > 20.0,
            "overtaking car should glance past without a dead stop: v={:?}",
            bodies[1].vel
        );
        assert!(
            bodies[1].vel.x > 0.5,
            "other car should deflect sideways: v={:?}",
            bodies[1].vel
        );
    }

    #[test]
    fn heavy_truck_vs_light_car_conserves_momentum_and_mass_ratio() {
        let truck = box_hull(1.25, 3.5, 1.4, VEHICLE_CORNER_BEVEL_XY);
        let car = box_hull(0.95, 2.2, 0.75, VEHICLE_CORNER_BEVEL_XY);
        let pose_t = Mat3x4::translation(Vec3::new(0.0, 0.0, 1.4));
        let pose_c = Mat3x4::translation(Vec3::new(0.0, 5.55, 0.75));

        let m = collide_convex_convex(&truck, &pose_t, &car, &pose_c, true)
            .expect("expected rear-end contact");
        let m_t = 12_000.0;
        let m_c = 1_500.0;
        let mut bodies = vec![
            SolverBody::from_mover(
                &pose_t,
                [0.0, 20.0, 0.0],
                [0.0; 3],
                m_t as f32,
                [15_000.0, 35_000.0, 38_000.0],
                true,
                true,
            ),
            SolverBody::from_mover(
                &pose_c,
                [0.0, 0.0, 0.0],
                [0.0; 3],
                m_c as f32,
                [1_200.0, 2_400.0, 2_800.0],
                true,
                true,
            ),
        ];
        let p_before = m_t * 20.0;
        let pairs = vec![ContactPairInput {
            body_a: 0,
            body_b: 1,
            manifold: m,
            restitution: VEHICLE_VEHICLE_RESTITUTION,
            friction: VEHICLE_VEHICLE_FRICTION,
        }];
        let res = solve_contact_island(&mut bodies, &pairs, &[], 1.0 / 60.0);
        let p_after = m_t * bodies[0].vel.y + m_c * bodies[1].vel.y;

        assert!(
            (p_after - p_before).abs() < 1e-3 * p_before,
            "linear momentum not conserved: before={p_before}, after={p_after}"
        );
        assert!(bodies[0].vel.y > 16.5);
        assert!(bodies[1].vel.y > 18.0);
        assert!(res[0].total_normal_impulse > 20_000.0);
    }

    #[test]
    fn coupled_tractor_trailer_kingpin_transfers_side_impact_without_tearing() {
        let tractor = box_hull(1.25, 3.2, 1.4, VEHICLE_CORNER_BEVEL_XY);
        let trailer = box_hull(1.25, 6.0, 1.6, VEHICLE_CORNER_BEVEL_XY);
        let striker = box_hull(1.25, 3.0, 1.3, VEHICLE_CORNER_BEVEL_XY);

        // Tractor at y=6, hitch at y=4.0 (local y=-2.0).
        // Trailer at y=-1, hitch at y=4.0 (local y=+5.0).
        let pose_tr = Mat3x4::translation(Vec3::new(0.0, 6.0, 1.4));
        let pose_tl = Mat3x4::translation(Vec3::new(0.0, -1.0, 1.6));
        // Striker rams the side of the trailer along +X at 18 m/s.
        let pose_st = Mat3x4::translation(Vec3::new(-2.40, 2.0, 1.3));

        let m = collide_convex_convex(&striker, &pose_st, &trailer, &pose_tl, true)
            .expect("expected striker-trailer side hit");
        let _ = tractor;
        let mut bodies = vec![
            SolverBody::from_mover(
                &pose_tr,
                [0.0; 3],
                [0.0; 3],
                8_000.0,
                [12_000.0, 25_000.0, 28_000.0],
                true,
                true,
            ),
            SolverBody::from_mover(
                &pose_tl,
                [0.0; 3],
                [0.0; 3],
                14_000.0,
                [20_000.0, 60_000.0, 65_000.0],
                true,
                true,
            ),
            SolverBody::from_mover(
                &pose_st,
                [18.0, 0.0, 0.0],
                [0.0; 3],
                9_000.0,
                [12_000.0, 28_000.0, 30_000.0],
                true,
                true,
            ),
        ];
        let pairs = vec![ContactPairInput {
            body_a: 2,
            body_b: 1,
            manifold: m,
            restitution: VEHICLE_VEHICLE_RESTITUTION,
            friction: VEHICLE_VEHICLE_FRICTION,
        }];
        let hitches = vec![HitchConstraintInput {
            body_a: 0,
            body_b: 1,
            anchor_local_a: Vec3::new(0.0, -2.0, 0.0),
            anchor_local_b: Vec3::new(0.0, 5.0, 0.0),
        }];
        let _ = solve_contact_island(&mut bodies, &pairs, &hitches, 1.0 / 60.0);

        // Anchor velocities on tractor and trailer stay tightly coupled!
        let r_tr = DVec3::new(0.0, -2.0, 0.0);
        let r_tl = DVec3::new(0.0, 5.0, 0.0);
        let v_hitch_tr = bodies[0].vel + bodies[0].omega.cross(r_tr);
        let v_hitch_tl = bodies[1].vel + bodies[1].omega.cross(r_tl);
        let rel_hitch = (v_hitch_tl - v_hitch_tr).length();
        assert!(
            rel_hitch < 0.25,
            "kingpin joint velocity drifted: rel={rel_hitch}, tr={v_hitch_tr:?}, tl={v_hitch_tl:?}"
        );
        // Tractor receives transferred lateral impulse through the kingpin.
        assert!(bodies[0].vel.x > 0.5, "tractor should feel trailer impact");
    }

    #[test]
    fn split_impulse_separates_overlap_without_injecting_velocity() {
        let car = box_hull(0.95, 2.2, 0.75, VEHICLE_CORNER_BEVEL_XY);
        let pose_a = Mat3x4::translation(Vec3::new(0.0, 0.0, 0.75));
        let pose_b = Mat3x4::translation(Vec3::new(1.70, 0.0, 0.75));

        let m = collide_convex_convex(&car, &pose_a, &car, &pose_b, true)
            .expect("expected resting overlap");
        let mut bodies = vec![
            SolverBody::from_mover(
                &pose_a,
                [0.0; 3],
                [0.0; 3],
                1_500.0,
                [1_200.0, 2_400.0, 2_800.0],
                true,
                true,
            ),
            SolverBody::from_mover(
                &pose_b,
                [0.0; 3],
                [0.0; 3],
                1_500.0,
                [1_200.0, 2_400.0, 2_800.0],
                true,
                true,
            ),
        ];
        let pairs = vec![ContactPairInput {
            body_a: 0,
            body_b: 1,
            manifold: m,
            restitution: VEHICLE_VEHICLE_RESTITUTION,
            friction: VEHICLE_VEHICLE_FRICTION,
        }];
        let _ = solve_contact_island(&mut bodies, &pairs, &[], 1.0 / 60.0);

        assert!(bodies[0].vel.length() < 1e-6);
        assert!(bodies[1].vel.length() < 1e-6);
        assert!(bodies[0].pseudo_vel.x < -0.5);
        assert!(bodies[1].pseudo_vel.x > 0.5);
    }

    #[test]
    fn three_car_pileup_resolves_jointly_in_one_island() {
        let car = box_hull(1.0, 2.2, 0.8, VEHICLE_CORNER_BEVEL_XY);
        let p0 = Mat3x4::translation(Vec3::new(0.0, 0.0, 0.8));
        let p1 = Mat3x4::translation(Vec3::new(0.0, 4.30, 0.8));
        let p2 = Mat3x4::translation(Vec3::new(0.0, 8.60, 0.8));

        let m01 = collide_convex_convex(&car, &p0, &car, &p1, true).expect("0-1");
        let m12 = collide_convex_convex(&car, &p1, &car, &p2, true).expect("1-2");
        let mut bodies = vec![
            SolverBody::from_mover(
                &p0,
                [0.0, 20.0, 0.0],
                [0.0; 3],
                2_000.0,
                [2_000.0; 3],
                true,
                true,
            ),
            SolverBody::from_mover(&p1, [0.0; 3], [0.0; 3], 2_000.0, [2_000.0; 3], true, true),
            SolverBody::from_mover(&p2, [0.0; 3], [0.0; 3], 2_000.0, [2_000.0; 3], true, true),
        ];
        let pairs = vec![
            ContactPairInput {
                body_a: 0,
                body_b: 1,
                manifold: m01,
                restitution: 0.15,
                friction: 0.12,
            },
            ContactPairInput {
                body_a: 1,
                body_b: 2,
                manifold: m12,
                restitution: 0.15,
                friction: 0.12,
            },
        ];
        let _ = solve_contact_island(&mut bodies, &pairs, &[], 1.0 / 60.0);

        assert!(bodies[2].vel.y > 4.0);
        assert!(bodies[0].vel.y <= bodies[1].vel.y + 0.5);
        assert!(bodies[1].vel.y <= bodies[2].vel.y + 0.5);
    }

    #[test]
    fn wall_scrape_slides_smoothly_without_vertical_catapult() {
        let pose = Mat3x4::translation(Vec3::new(0.0, 0.0, 1.4));
        let out = solve_static_wall_contact(&StaticWallContactInput {
            pose,
            vel: [3.0, 30.0, 0.0],
            local_spin: [0.0; 3],
            mass: 9_000.0,
            inertia_local: [12_000.0, 28_000.0, 30_000.0],
            contact_point: [1.25, 2.0, 0.4],
            contact_normal: [-1.0, 0.0, 0.0],
            restitution: VEHICLE_WALL_RESTITUTION,
            friction: VEHICLE_WALL_FRICTION,
            is_wheeled_vehicle: true,
        });
        // Contact point velocity must stop penetrating the wall (`v_pt.x <= 0`),
        // CG inward velocity drops significantly, forward speed glides > 28 m/s, zero catapult.
        let omega = DVec3::new(
            f64::from(out.new_local_spin[0]),
            f64::from(out.new_local_spin[1]),
            f64::from(out.new_local_spin[2]),
        );
        let r = DVec3::new(1.25, 2.0, -0.22);
        let v_pt = DVec3::new(
            f64::from(out.new_vel[0]),
            f64::from(out.new_vel[1]),
            f64::from(out.new_vel[2]),
        ) + omega.cross(r);
        assert!(
            v_pt.x <= 0.05,
            "contact point still penetrating wall: v_pt={v_pt:?}"
        );
        assert!(
            out.new_vel[0] < 2.0,
            "CG inward speed did not drop: {:?}",
            out.new_vel
        );
        assert!(out.new_vel[1] > 28.0);
        assert!(out.new_vel[2].abs() < 0.05);
        assert!(out.new_local_spin[1].abs() < 0.3);
    }

    #[test]
    fn high_speed_swept_bisection_catches_fast_tunneling_pass() {
        let car = box_hull(0.95, 1.8, 0.75, VEHICLE_CORNER_BEVEL_XY);
        // Car A jumps across car B at extreme speed in a single frame (discrete end poses separated!).
        let prev_a = Mat3x4::translation(Vec3::new(-4.0, 0.0, 0.75));
        let curr_a = Mat3x4::translation(Vec3::new(4.0, 0.0, 0.75));
        let fixed_b = Mat3x4::translation(Vec3::new(0.0, 0.0, 0.75));
        assert!(
            collide_shapes(
                &ColliderShape::Convex(&car),
                &curr_a,
                &ColliderShape::Convex(&car),
                &fixed_b,
                true
            )
            .is_none()
        );
        let swept = collide_shapes_swept(
            &ColliderShape::Convex(&car),
            &prev_a,
            &curr_a,
            &ColliderShape::Convex(&car),
            &fixed_b,
            &fixed_b,
            true,
        )
        .expect("3-step TOI bisection should catch tunneling pass");
        assert!(
            swept.normal.x > 0.9,
            "tunneling TOI normal must oppose incoming motion: {:?}",
            swept.normal
        );
        assert!(
            swept.points[0].depth > 1.0,
            "projected tunneling depth must reflect full end-of-tick overshoot: {}",
            swept.points[0].depth
        );
    }

    #[test]
    fn high_speed_swept_overlap_reports_end_of_tick_depth() {
        let truck = box_hull(1.25, 3.0, 1.2, VEHICLE_CORNER_BEVEL_XY);
        // Fast closing step (1.2 m/frame > 0.5 * min_extent) that still cleanly overlaps at t = 1.0.
        let prev_a = Mat3x4::translation(Vec3::new(0.0, -6.3, 1.2));
        let curr_a = Mat3x4::translation(Vec3::new(0.0, -5.1, 1.2));
        let fixed_b = Mat3x4::translation(Vec3::new(0.0, 0.0, 1.2));

        let m = collide_shapes_swept(
            &ColliderShape::Convex(&truck),
            &prev_a,
            &curr_a,
            &ColliderShape::Convex(&truck),
            &fixed_b,
            &fixed_b,
            true,
        )
        .expect("fast non-tunneled overlap must collide");
        // True end-of-tick overlap is (3.0 + 3.0) - 5.1 = 0.9 m (not ~0.05 m TOI boundary depth).
        let max_depth = m.points.iter().map(|p| p.depth).fold(0.0_f64, f64::max);
        assert!(
            max_depth > 0.8 && max_depth < 1.0,
            "expected ~0.9 m end-of-tick penetration depth, got {max_depth}"
        );
    }

    #[test]
    fn extreme_impact_velocity_stays_below_cab_fatal_speed_limit() {
        let truck = box_hull(1.25, 3.0, 1.2, VEHICLE_CORNER_BEVEL_XY);
        let car = box_hull(0.95, 2.0, 0.75, VEHICLE_CORNER_BEVEL_XY);
        let pose_a = Mat3x4::translation(Vec3::new(0.0, 0.0, 1.2));
        let pose_b = Mat3x4::translation(Vec3::new(0.0, 4.9, 0.75));
        let m = collide_convex_convex(&truck, &pose_a, &car, &pose_b, true).unwrap();

        let mut bodies = vec![
            SolverBody::from_mover(
                &pose_a,
                [0.0, 95.0, 0.0],
                [0.0; 3],
                20_000.0,
                [20_000.0, 40_000.0, 45_000.0],
                true,
                true,
            ),
            SolverBody::from_mover(
                &pose_b,
                [0.0, -40.0, 0.0],
                [0.0; 3],
                1_000.0,
                [800.0, 2_000.0, 2_200.0],
                true,
                true,
            ),
        ];
        let pairs = vec![ContactPairInput {
            body_a: 0,
            body_b: 1,
            manifold: m,
            restitution: VEHICLE_VEHICLE_RESTITUTION,
            friction: VEHICLE_VEHICLE_FRICTION,
        }];
        let _ = solve_contact_island(&mut bodies, &pairs, &[], 1.0 / 60.0);
        for b in &bodies {
            assert!(
                b.vel.length() <= MAX_SOLVER_SPEED + 1e-6,
                "solved speed {} exceeds CabFleet Body_SetPosition limit",
                b.vel.length()
            );
        }
    }

    #[test]
    fn truck_ramming_low_sloped_parked_car_pushes_horizontally_without_hopping_or_flipping() {
        // Tall 10.8 t truck with retail inertia hitting a low 1.5 t sedan whose hull has
        // sloped hood and windshield planes (airport parking lot scenario).
        let truck = ConvexHull::from_box_bounds(
            [-1.3, 1.3, -2.2, 4.0, -0.86, 3.30],
            VEHICLE_CORNER_BEVEL_XY,
        );
        let sedan_planes = [
            ([1.0, 0.0, 0.0], -0.9),
            ([-1.0, 0.0, 0.0], -0.9),
            ([0.0, 1.0, 0.0], -2.2),
            ([0.0, -1.0, 0.0], -2.5),
            ([0.0, 0.0, 1.0], -0.96),
            ([0.0, 0.0, -1.0], -0.52),
            // Sloped hood and windshield planes that previously acted as a vertical launch ramp.
            ([0.0, 0.45, 0.893], -0.95),
            ([0.0, 0.707, 0.707], -1.25),
            ([0.0, -0.707, 0.707], -1.35),
        ];
        let sedan = ConvexHull::from_planes_and_bounds(
            &sedan_planes,
            [-0.9, 0.9, -2.5, 2.2, -0.52, 0.96],
            VEHICLE_CORNER_BEVEL_XY,
        );

        let pose_truck = Mat3x4::translation(Vec3::new(0.0, 0.0, 1.1));
        // Truck nose (+4.0) overlaps parked sedan's rear/sloped glass (-2.5) at y = 6.15.
        let pose_sedan = Mat3x4::translation(Vec3::new(0.15, 6.15, 0.6));

        let m = collide_convex_convex(&truck, &pose_truck, &sedan, &pose_sedan, true)
            .expect("truck ramming parked sedan must collide");
        assert!(
            m.normal.z.abs() < 0.05,
            "ground-level truck vs sloped sedan normal must stay horizontal, got {:?}",
            m.normal
        );

        let mut bodies = vec![
            SolverBody::from_mover(
                &pose_truck,
                [0.0, 22.0, 0.0],
                [0.0; 3],
                10_836.0,
                [9_637.0, 7_007.0, 14_839.0],
                true,
                true,
            ),
            SolverBody::from_mover(
                &pose_sedan,
                [0.0; 3],
                [0.0; 3],
                1_500.0,
                [1_200.0, 2_200.0, 2_500.0],
                true,
                true,
            ),
        ];
        let pairs = vec![ContactPairInput {
            body_a: 0,
            body_b: 1,
            manifold: m,
            restitution: VEHICLE_VEHICLE_RESTITUTION,
            friction: VEHICLE_VEHICLE_FRICTION,
        }];
        let _ = solve_contact_island(&mut bodies, &pairs, &[], 1.0 / 60.0);

        // Truck must stay planted (no vertical hop, no pitch/roll flip) while shoving sedan forward.
        assert!(
            bodies[0].vel.z.abs() < 0.25,
            "truck must not hop vertically on sedan hit: vel={:?}",
            bodies[0].vel
        );
        assert!(
            bodies[0].omega.x.abs() < 0.45 && bodies[0].omega.y.abs() < 0.25,
            "truck must not pitch/roll flip on sedan hit: omega={:?}",
            bodies[0].omega
        );
        assert!(
            bodies[1].vel.y > 14.0 && bodies[1].vel.z > -0.5 && bodies[1].vel.z < 1.5,
            "sedan must be pushed horizontally instead of slammed into asphalt: vel={:?}",
            bodies[1].vel
        );
    }

    #[test]
    fn vertically_stacked_car_on_truck_roof_retains_vertical_support_normal() {
        let truck = box_hull(1.3, 3.1, 1.5, VEHICLE_CORNER_BEVEL_XY);
        let car = box_hull(0.9, 2.2, 0.75, VEHICLE_CORNER_BEVEL_XY);
        let pose_truck = Mat3x4::translation(Vec3::new(0.0, 0.0, 1.5));
        // Car dropped onto truck roof (`min_car_z = 2.95 > mid_truck_z + 0.15 = 1.65`).
        let pose_car = Mat3x4::translation(Vec3::new(0.0, 0.0, 3.70));

        let m = collide_convex_convex(&truck, &pose_truck, &car, &pose_car, true)
            .expect("car on truck roof must collide");
        assert!(
            m.normal.z > 0.9,
            "vertically stacked car must retain upward support normal, got {:?}",
            m.normal
        );
    }
}
