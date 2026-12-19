//! Pure-Rust spotlight shadow atlas math, uniform square-tile layout, priority scheduling with
//! hysteresis and smooth fade-in/fade-out, and static spotlight cone caching.
//!
//! Coordinate conventions:
//! - Uses the exact same left-handed [`light_view_basis`] (`det = -1`) as CSM so front/back
//!   triangle winding matches main and CSM shadow passes identically.
//! - Column-major perspective `light_view_proj` maps world points into clip `x ∈ [-1, 1]`,
//!   `y ∈ [-1, 1]`, `z ∈ [0, 1]` (`0.0` at `near`, `1.0` at `far`), enabling reuse of
//!   [`extract_ortho_frustum_planes`] (Gribb-Hartmann) for 6-plane inward-normal frustum culling.

use std::collections::{BTreeMap, BTreeSet};

use openkor_math::{Plane, Vec3};

use crate::shadows::{extract_ortho_frustum_planes, light_view_basis};
use crate::types::{LightDesc, ShadowQuality};

/// Maximum number of spotlight shadow slots in [`SpotShadowUniforms`].
pub const MAX_SPOT_SHADOWS: usize = 16;

/// Base square tile resolution in pixels when `max_texture_dimension_2d >= 2048`.
pub const SPOT_BASE_TILE_RES: u32 = 512;

/// Duration (seconds) for smooth non-player spotlight shadow fade-in and eviction fade-out.
pub const SPOT_SHADOW_FADE_SECS: f32 = 0.15;

/// Hysteresis bonus (`+25%`) granted to currently-resident non-player keys to prevent thrashing.
pub const SPOT_HYSTERESIS_MULTIPLIER: f32 = 1.25;

/// Default receiver depth bias in NDC `[0..1]` for perspective spotlight shadow sampling.
pub const SPOT_RECEIVER_DEPTH_BIAS_NDC: f32 = 0.00015;

/// Padding added to dynamic mover bounding spheres (meters) when testing static spotlight cones.
pub const SPOT_MOVER_SPHERE_PADDING: f32 = 0.5;

/// Uniform square-tile atlas layout derived from [`ShadowQuality`] and `max_texture_dimension_2d`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SpotAtlasLayout {
    pub width: u32,
    pub height: u32,
    pub tile_size: u32,
    pub grid_cols: u32,
    pub grid_rows: u32,
    pub max_slots: usize,
}

impl SpotAtlasLayout {
    /// Returns `true` when at least one spotlight shadow tile is allocated.
    #[inline]
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        self.max_slots > 0 && self.width > 0 && self.height > 0 && self.tile_size > 0
    }

    /// Returns the pixel viewport `[x, y, w, h]` for `slot` (`0..self.max_slots`).
    #[inline]
    #[must_use]
    pub const fn tile_viewport(self, slot: u32) -> [u32; 4] {
        if self.grid_cols == 0 {
            return [0, 0, 0, 0];
        }
        let col = slot % self.grid_cols;
        let row = slot / self.grid_cols;
        [
            col * self.tile_size,
            row * self.tile_size,
            self.tile_size,
            self.tile_size,
        ]
    }

    /// Returns normalized atlas UV rect `[u_min, v_min, u_scale, v_scale]` in `[0..1]`.
    #[inline]
    #[must_use]
    pub fn tile_uv_rect(self, slot: u32) -> [f32; 4] {
        if !self.is_enabled() {
            return [0.0, 0.0, 1.0, 1.0];
        }
        let col = slot % self.grid_cols;
        let row = slot / self.grid_cols;
        let inv_cols = 1.0 / (self.grid_cols as f32);
        let inv_rows = 1.0 / (self.grid_rows as f32);
        [
            (col as f32) * inv_cols,
            (row as f32) * inv_rows,
            inv_cols,
            inv_rows,
        ]
    }
}

/// Computes the uniform square-tile spotlight shadow atlas dimensions for `quality`, clamped to
/// `max_texture_dimension_2d`.
#[must_use]
pub const fn compute_spot_atlas_layout(
    quality: ShadowQuality,
    max_texture_dimension_2d: u32,
) -> SpotAtlasLayout {
    let (grid_cols, grid_rows, max_slots) = match quality {
        ShadowQuality::Off => {
            return SpotAtlasLayout {
                width: 0,
                height: 0,
                tile_size: 0,
                grid_cols: 0,
                grid_rows: 0,
                max_slots: 0,
            };
        }
        ShadowQuality::Low => (1, 1, 1),
        ShadowQuality::Medium => (2, 2, 4),
        ShadowQuality::High => (4, 2, 8),
        ShadowQuality::Ultra => (4, 4, MAX_SPOT_SHADOWS),
    };
    let max_dim = if max_texture_dimension_2d < 64 {
        64
    } else {
        max_texture_dimension_2d
    };
    let max_tile_for_cols = max_dim / grid_cols;
    let max_tile_for_rows = max_dim / grid_rows;
    let capped_tile = if max_tile_for_cols < max_tile_for_rows {
        max_tile_for_cols
    } else {
        max_tile_for_rows
    };
    let tile_size = if SPOT_BASE_TILE_RES < capped_tile {
        SPOT_BASE_TILE_RES
    } else if capped_tile == 0 {
        1
    } else {
        capped_tile
    };
    SpotAtlasLayout {
        width: tile_size * grid_cols,
        height: tile_size * grid_rows,
        tile_size,
        grid_cols,
        grid_rows,
        max_slots,
    }
}

/// Per-slot GPU uniform payload (`96` bytes) inside [`SpotShadowUniforms`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpotShadowSlotUniform {
    /// Column-major world-to-light-clip matrix (`x, y ∈ [-1, 1]`, `z ∈ [0, 1]`).
    pub light_view_proj: [f32; 16],
    /// `[u_min, v_min, u_scale, v_scale]` in `[0..1]`.
    pub uv_rect: [f32; 4],
    /// `[texel_world_per_m, depth_bias_ndc, filter_radius_texels, inv_tile_res]`.
    pub bias_params: [f32; 4],
}

impl Default for SpotShadowSlotUniform {
    fn default() -> Self {
        Self {
            light_view_proj: [
                1.0, 0.0, 0.0, 0.0, //
                0.0, 1.0, 0.0, 0.0, //
                0.0, 0.0, 1.0, 0.0, //
                0.0, 0.0, 0.0, 1.0,
            ],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            bias_params: [0.002, SPOT_RECEIVER_DEPTH_BIAS_NDC, 1.0, 1.0 / 512.0],
        }
    }
}

/// GPU-ready `1552`-byte spotlight shadow atlas uniform payload (`@group(0) @binding(7)`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpotShadowUniforms {
    pub slots: [SpotShadowSlotUniform; MAX_SPOT_SHADOWS],
    /// `[active_slot_mask, filter_mode, atlas_enabled, grid_cols | (grid_rows << 8)]`.
    pub meta: [u32; 4],
}

impl Default for SpotShadowUniforms {
    fn default() -> Self {
        Self {
            slots: [SpotShadowSlotUniform::default(); MAX_SPOT_SHADOWS],
            meta: [0, 0, 0, 0],
        }
    }
}

/// Stable deterministic key identifying a spotlight shadow projector across frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SpotShadowKey {
    /// Player vehicle's merged forward headlight projector (always pinned to slot `0`).
    PlayerHeadlights,
    /// Non-player vehicle's merged forward headlight projector keyed by stable `owner_key`.
    VehicleHeadlights(u64),
    /// Static B3D world spotlight keyed by quantized position (`5 cm`) and direction (`1%`).
    StaticSpot([i32; 3], [i32; 3]),
}

impl SpotShadowKey {
    /// Builds a deterministic static spotlight key from world-space position and direction.
    #[must_use]
    pub fn static_spot(pos: [f32; 3], dir: [f32; 3]) -> Self {
        let q_pos = [
            quantize_i32(pos[0] * 20.0),
            quantize_i32(pos[1] * 20.0),
            quantize_i32(pos[2] * 20.0),
        ];
        let dir_v = Vec3::new(dir[0], dir[1], dir[2]);
        let d = if dir_v.length_sq() > 1e-6 {
            dir_v.normalized()
        } else {
            Vec3::new(0.0, 0.0, -1.0)
        };
        let q_dir = [
            quantize_i32(d.x * 100.0),
            quantize_i32(d.y * 100.0),
            quantize_i32(d.z * 100.0),
        ];
        Self::StaticSpot(q_pos, q_dir)
    }
}

/// One spotlight shadow projector candidate submitted to [`SpotShadowAtlasCache::plan_frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpotShadowCandidate {
    pub key: SpotShadowKey,
    pub origin: Vec3,
    pub direction: Vec3,
    pub near_plane: f32,
    pub far_plane: f32,
    pub fov_radians: f32,
    /// Luminance-weighted intensity used for priority scoring.
    pub diffuse_lum: f32,
    /// `true` for static world B3D spotlights eligible for cross-frame tile caching.
    pub is_static: bool,
    /// Owning vehicle `owner_key` excluded from self-shadowing on its own headlight tile
    /// (coupled trailers remain active casters).
    pub exclude_owner_key: Option<u64>,
}

/// Builds a merged virtual headlight shadow projector for one vehicle from its intact forward
/// headlight [`LightDesc`]s (`1` or `2` lamps).
///
/// - When **both** left and right lamps are intact, pulls the virtual projector `-0.65 m` behind
///   the midpoint inside the excluded tractor engine bay with `near = 0.90 m` (`0.25 m` ahead of
///   the lamps) and `fov = clamp(max(phi) * 1.18, 40°, 115°)` so both L/R beams are enclosed
///   starting at `~2.2–3.1 m`.
/// - When only **one** lamp survives (broken headlight), shifts `+0.15 m` ahead of that lamp with
///   `near = 0.45 m` and `fov = clamp(phi * 1.08, 35°, 110°)`.
#[must_use]
pub fn build_vehicle_headlight_shadow_candidate(
    owner_key: u64,
    is_player: bool,
    headlights: &[LightDesc],
) -> Option<SpotShadowCandidate> {
    if headlights.is_empty() {
        return None;
    }
    let first = &headlights[0];
    let dir_raw = Vec3::new(first.direction[0], first.direction[1], first.direction[2]);
    let dir = if dir_raw.length_sq() > 1e-6 {
        dir_raw.normalized()
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let mut max_range = first.range.max(4.0);
    let mut max_phi = first.phi;
    let mut lum = light_luminance(first.diffuse);

    let (origin, near_plane, fov_radians) = if headlights.len() >= 2 {
        let second = &headlights[1];
        max_range = max_range.max(second.range.max(4.0));
        max_phi = max_phi.max(second.phi);
        lum = lum.max(light_luminance(second.diffuse));
        let p0 = Vec3::new(first.position[0], first.position[1], first.position[2]);
        let p1 = Vec3::new(second.position[0], second.position[1], second.position[2]);
        let mid = (p0 + p1) * 0.5;
        let origin = mid - dir * 0.65;
        let fov = (max_phi * 1.18).clamp(40.0_f32.to_radians(), 115.0_f32.to_radians());
        (origin, 0.90, fov)
    } else {
        let p0 = Vec3::new(first.position[0], first.position[1], first.position[2]);
        let origin = p0 + dir * 0.15;
        let fov = (max_phi * 1.08).clamp(35.0_f32.to_radians(), 110.0_f32.to_radians());
        (origin, 0.45, fov)
    };

    Some(SpotShadowCandidate {
        key: if is_player {
            SpotShadowKey::PlayerHeadlights
        } else {
            SpotShadowKey::VehicleHeadlights(owner_key)
        },
        origin,
        direction: dir,
        near_plane,
        far_plane: max_range,
        fov_radians,
        diffuse_lum: lum,
        is_static: false,
        exclude_owner_key: Some(owner_key),
    })
}

/// Builds a static B3D street/building spotlight shadow candidate from a [`LightDesc`].
#[must_use]
pub fn build_static_spot_shadow_candidate(
    light: &LightDesc,
) -> Option<(SpotShadowKey, SpotShadowCandidate)> {
    if light.kind != crate::types::LightType::Spot || light.range < 1.0 {
        return None;
    }
    let dir_raw = Vec3::new(light.direction[0], light.direction[1], light.direction[2]);
    if dir_raw.length_sq() <= 1e-6 {
        return None;
    }
    let dir = dir_raw.normalized();
    let lum = light_luminance(light.diffuse);
    if lum <= 1e-4 {
        return None;
    }
    let key = SpotShadowKey::static_spot(light.position, light.direction);
    let phi = if light.phi.is_finite() && light.phi > 0.1 {
        light.phi
    } else {
        60.0_f32.to_radians()
    };
    let fov = (phi * 1.05).clamp(30.0_f32.to_radians(), 115.0_f32.to_radians());
    let cand = SpotShadowCandidate {
        key,
        origin: Vec3::new(light.position[0], light.position[1], light.position[2]),
        direction: dir,
        near_plane: 0.40,
        far_plane: light.range.max(4.0),
        fov_radians: fov,
        diffuse_lum: lum,
        is_static: true,
        exclude_owner_key: None,
    };
    Some((key, cand))
}

/// Dynamic world mover sphere tested against cached static spotlight frustums.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpotDynamicMover {
    pub center: Vec3,
    pub radius: f32,
}

/// Scheduled per-tile render job returned by [`SpotShadowAtlasCache::plan_frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpotShadowTileTask {
    pub slot: u32,
    pub key: SpotShadowKey,
    pub viewport: [u32; 4],
    pub light_view_proj: [f32; 16],
    pub frustum_planes: [Plane; 6],
    /// `true` if this tile must be cleared and rasterized this frame; `false` if cached intact.
    pub render_this_frame: bool,
    /// Owning vehicle tractor to skip during caster submission (trailers still cast shadows).
    pub exclude_owner_key: Option<u64>,
}

/// Complete per-frame spotlight shadow atlas schedule and GPU uniform buffer payload.
#[derive(Debug, Clone, PartialEq)]
pub struct SpotShadowFramePlan {
    pub layout: SpotAtlasLayout,
    pub tasks: Vec<SpotShadowTileTask>,
    /// Deterministic mapping `SpotShadowKey -> (slot_index, shadow_strength)` for stamping main
    /// and mirror local [`LightDesc`]s.
    pub assignments: BTreeMap<SpotShadowKey, (i32, f32)>,
    pub uniforms: SpotShadowUniforms,
}

impl SpotShadowFramePlan {
    /// Returns `true` when spotlight shadows are enabled and at least one slot is active.
    #[inline]
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.uniforms.meta[2] != 0 && self.uniforms.meta[0] != 0
    }
}

/// Builds a column-major left-handed `[0, 1]`-depth perspective `light_view_proj` matrix and 6
/// normalized inward-normal frustum planes for a spotlight.
#[must_use]
pub fn build_spot_shadow_matrix(
    origin: Vec3,
    direction: Vec3,
    near_plane: f32,
    far_plane: f32,
    fov_radians: f32,
) -> ([f32; 16], [Plane; 6]) {
    let (right, up, fwd) = light_view_basis(direction);
    let near = f64::from(near_plane.max(0.1));
    let far = f64::from(far_plane.max(near_plane + 1.0));
    let half_fov = f64::from(fov_radians.clamp(0.15, 2.6)) * 0.5;
    let scale = 1.0 / half_fov.tan().max(1e-4);
    let z_a = far / (far - near);
    let z_b = (far * near) / (far - near);

    let ox = f64::from(origin.x);
    let oy = f64::from(origin.y);
    let oz = f64::from(origin.z);
    let rx = f64::from(right.x);
    let ry = f64::from(right.y);
    let rz = f64::from(right.z);
    let ux = f64::from(up.x);
    let uy = f64::from(up.y);
    let uz = f64::from(up.z);
    let fx = f64::from(fwd.x);
    let fy = f64::from(fwd.y);
    let fz = f64::from(fwd.z);

    let dot_r = ox * rx + oy * ry + oz * rz;
    let dot_u = ox * ux + oy * uy + oz * uz;
    let dot_f = ox * fx + oy * fy + oz * fz;

    // Column-major 4x4: clip = P * V * [p, 1]^T
    // clip.x = scale * dot(p - o, right)
    // clip.y = scale * dot(p - o, up)
    // clip.z = z_a * dot(p - o, fwd) - z_b
    // clip.w = dot(p - o, fwd)
    let vp = [
        // col 0 (x)
        (scale * rx) as f32,
        (scale * ux) as f32,
        (z_a * fx) as f32,
        fx as f32,
        // col 1 (y)
        (scale * ry) as f32,
        (scale * uy) as f32,
        (z_a * fy) as f32,
        fy as f32,
        // col 2 (z)
        (scale * rz) as f32,
        (scale * uz) as f32,
        (z_a * fz) as f32,
        fz as f32,
        // col 3 (translation)
        (-scale * dot_r) as f32,
        (-scale * dot_u) as f32,
        (-z_a * dot_f - z_b) as f32,
        (-dot_f) as f32,
    ];
    let planes = extract_ortho_frustum_planes(&vp);
    (vp, planes)
}

/// Returns `true` when a bounding sphere intersects or lies inside all 6 inward-normal planes.
#[inline]
#[must_use]
pub fn frustum_intersects_sphere(planes: &[Plane; 6], center: Vec3, radius: f32) -> bool {
    let r = radius.max(0.0);
    for p in planes {
        let dist = p.normal.x * center.x + p.normal.y * center.y + p.normal.z * center.z + p.d;
        if dist < -r {
            return false;
        }
    }
    true
}

/// Returns `true` when an axis-aligned bounding box `[min, max]` intersects or lies inside all 6
/// inward-normal planes.
#[inline]
#[must_use]
pub fn frustum_intersects_aabb(planes: &[Plane; 6], min: Vec3, max: Vec3) -> bool {
    for p in planes {
        let px = if p.normal.x >= 0.0 { max.x } else { min.x };
        let py = if p.normal.y >= 0.0 { max.y } else { min.y };
        let pz = if p.normal.z >= 0.0 { max.z } else { min.z };
        if p.normal.x * px + p.normal.y * py + p.normal.z * pz + p.d < 0.0 {
            return false;
        }
    }
    true
}

#[derive(Debug, Clone, Copy)]
struct SlotRecord {
    key: SpotShadowKey,
    strength: f32,
    is_static: bool,
    tile_valid: bool,
    had_dynamic_occluder: bool,
    last_origin: Vec3,
    last_dir: Vec3,
    last_near: f32,
    last_far: f32,
    last_fov: f32,
    last_vp: [f32; 16],
    last_planes: [Plane; 6],
    last_bias_params: [f32; 4],
}

/// Stateful deterministic spotlight shadow atlas scheduler supporting player slot-0 pinning,
/// score hysteresis, smooth fade-in/eviction fade-out, and static spotlight tile caching.
#[derive(Debug, Clone)]
pub struct SpotShadowAtlasCache {
    slots: [Option<SlotRecord>; MAX_SPOT_SHADOWS],
    last_quality: ShadowQuality,
    last_max_tex_dim: u32,
    seed_full_strength: bool,
    frame_index: u64,
}

impl Default for SpotShadowAtlasCache {
    fn default() -> Self {
        Self::new()
    }
}

impl SpotShadowAtlasCache {
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: [None; MAX_SPOT_SHADOWS],
            last_quality: ShadowQuality::Off,
            last_max_tex_dim: 0,
            seed_full_strength: true,
            frame_index: 0,
        }
    }

    /// Marks all cached static tiles dirty without snapping mid-fade strengths to `1.0`
    /// (call when map rooms stream in/out during live driving).
    pub fn invalidate_tiles(&mut self) {
        for slot in &mut self.slots {
            if let Some(rec) = slot.as_mut() {
                rec.tile_valid = false;
                rec.had_dynamic_occluder = false;
            }
        }
    }

    /// Invalidates all cached tiles and seeds newly assigned slots at full strength (`1.0`) on
    /// the next active frame (call on world reset, load, teleport, or `ShadowQuality` change).
    pub fn invalidate(&mut self) {
        self.invalidate_tiles();
        self.seed_full_strength = true;
        self.frame_index = 0;
    }

    /// Schedules spotlight shadow tiles for the current frame.
    ///
    /// - `dt_secs` is real frame delta time (internally clamped to `0.0..=0.1`).
    /// - Returns deterministic `tasks`, `assignments`, and `1552`-byte [`SpotShadowUniforms`].
    #[must_use]
    pub fn plan_frame(
        &mut self,
        quality: ShadowQuality,
        max_texture_dimension_2d: u32,
        cam_world_pos: Vec3,
        dt_secs: f32,
        candidates: &[SpotShadowCandidate],
        dynamic_movers: &[SpotDynamicMover],
    ) -> SpotShadowFramePlan {
        let layout = compute_spot_atlas_layout(quality, max_texture_dimension_2d);
        if quality != self.last_quality || max_texture_dimension_2d != self.last_max_tex_dim {
            self.slots = [None; MAX_SPOT_SHADOWS];
            self.last_quality = quality;
            self.last_max_tex_dim = max_texture_dimension_2d;
            self.seed_full_strength = true;
        }

        if !layout.is_enabled() {
            self.slots = [None; MAX_SPOT_SHADOWS];
            return SpotShadowFramePlan {
                layout,
                tasks: Vec::new(),
                assignments: BTreeMap::new(),
                uniforms: SpotShadowUniforms::default(),
            };
        }

        let dt = if dt_secs.is_finite() {
            dt_secs.clamp(0.0, 0.1)
        } else {
            0.0
        };
        let fade_step = dt / SPOT_SHADOW_FADE_SECS;
        let max_slots = layout.max_slots.min(MAX_SPOT_SHADOWS);

        // Deduplicate candidates deterministically by SpotShadowKey.
        let mut cand_map: BTreeMap<SpotShadowKey, SpotShadowCandidate> = BTreeMap::new();
        for &c in candidates {
            cand_map.entry(c.key).or_insert(c);
        }

        // 1. Drop slots outside max_slots or whose light turned off / left candidate set.
        for (slot_idx, slot) in self.slots.iter_mut().enumerate() {
            if slot_idx >= max_slots {
                *slot = None;
                continue;
            }
            if let Some(rec) = *slot
                && !cand_map.contains_key(&rec.key)
            {
                *slot = None;
            }
        }

        // 2. Pin PlayerHeadlights strictly to slot 0 whenever active (immediate strength 1.0).
        let player_active = cand_map.contains_key(&SpotShadowKey::PlayerHeadlights);
        if player_active {
            let need_reset = self.slots[0]
                .map(|r| r.key != SpotShadowKey::PlayerHeadlights)
                .unwrap_or(true);
            if need_reset {
                self.slots[0] = None;
            }
            if self.slots[0].is_none()
                && let Some(&pc) = cand_map.get(&SpotShadowKey::PlayerHeadlights)
            {
                self.slots[0] = Some(new_slot_record(pc, 1.0));
            } else if let Some(rec) = self.slots[0].as_mut() {
                rec.strength = 1.0;
            }
            // Ensure PlayerHeadlights never occupies any other slot.
            for slot in &mut self.slots[1..max_slots] {
                if slot.is_some_and(|r| r.key == SpotShadowKey::PlayerHeadlights) {
                    *slot = None;
                }
            }
        } else if self.slots[0].is_some_and(|r| r.key == SpotShadowKey::PlayerHeadlights) {
            self.slots[0] = None;
        }

        // 3. Score and rank non-player candidates for remaining slots (`1..max_slots` when
        //    player headlights are active, or `0..max_slots` if player headlights are off and
        //    `max_slots > 1`; on `Low` (1 slot) slot 0 is reserved strictly for the player).
        let non_player_start = if max_slots == 1 || player_active {
            1
        } else {
            0
        };
        let non_player_budget = max_slots.saturating_sub(non_player_start);

        if non_player_budget > 0 {
            let mut resident_keys: BTreeSet<SpotShadowKey> = BTreeSet::new();
            for rec in self.slots[non_player_start..max_slots].iter().flatten() {
                resident_keys.insert(rec.key);
            }

            let mut scored: Vec<(f32, SpotShadowKey)> = cand_map
                .iter()
                .filter(|&(&k, _)| k != SpotShadowKey::PlayerHeadlights)
                .map(|(&k, c)| {
                    let dist = (c.origin - cam_world_pos).length() as f32;
                    let base = (c.diffuse_lum.max(0.05) * c.far_plane.max(1.0)) / (dist + 8.0);
                    let score = if resident_keys.contains(&k) {
                        base * SPOT_HYSTERESIS_MULTIPLIER
                    } else {
                        base
                    };
                    (score, k)
                })
                .collect();
            scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

            let desired_set: BTreeSet<SpotShadowKey> = scored
                .iter()
                .take(non_player_budget)
                .map(|&(_, k)| k)
                .collect();

            // Update existing non-player slots: ramp up desired ones, ramp down displaced ones.
            for slot in &mut self.slots[non_player_start..max_slots] {
                let Some(rec) = slot.as_mut() else {
                    continue;
                };
                if desired_set.contains(&rec.key) {
                    if self.seed_full_strength {
                        rec.strength = 1.0;
                    } else {
                        rec.strength = (rec.strength + fade_step).min(1.0);
                    }
                } else {
                    rec.strength = (rec.strength - fade_step).max(0.0);
                    if rec.strength <= 0.001 {
                        *slot = None;
                    }
                }
            }

            // Fill empty non-player slots from the back (`max_slots - 1` down to `non_player_start`)
            // so `slots[1..max_slots]` fill before `slots[0]`; turning on player headlights then
            // never displaces the #1 highest-priority non-player spotlight when spare slots exist.
            let mut active_resident: BTreeSet<SpotShadowKey> = BTreeSet::new();
            for rec in self.slots[non_player_start..max_slots].iter().flatten() {
                active_resident.insert(rec.key);
            }
            for &(_, key) in scored.iter().take(non_player_budget) {
                if active_resident.contains(&key) {
                    continue;
                }
                let Some(free_slot) = self.slots[non_player_start..max_slots]
                    .iter_mut()
                    .rev()
                    .find(|s| s.is_none())
                else {
                    break;
                };
                if let Some(&cand) = cand_map.get(&key) {
                    let init_strength = if self.seed_full_strength {
                        1.0
                    } else {
                        fade_step.clamp(0.05, 1.0)
                    };
                    *free_slot = Some(new_slot_record(cand, init_strength));
                    active_resident.insert(key);
                }
            }
        } else {
            for slot in &mut self.slots[non_player_start..max_slots] {
                *slot = None;
            }
        }

        // Only clear seed_full_strength once at least one slot has been populated so a daytime
        // frame with zero headlights doesn't consume the initial seed before dusk/night.
        if self.slots[..max_slots].iter().any(Option::is_some) {
            self.seed_full_strength = false;
        }

        // 4. Build per-slot matrices, static caching decisions, tasks, assignments, and uniforms.
        let spot_filter_mode: u32 = match quality {
            ShadowQuality::Off | ShadowQuality::Low | ShadowQuality::Medium => 0,
            ShadowQuality::High | ShadowQuality::Ultra => 1,
        };
        let filter_radius_texels: f32 = if spot_filter_mode == 0 { 1.0 } else { 1.5 };
        let inv_tile_res = 1.0 / (layout.tile_size.max(1) as f32);

        let mut tasks = Vec::with_capacity(max_slots);
        let mut assignments = BTreeMap::new();
        let mut uniforms = SpotShadowUniforms::default();
        let mut active_slot_mask: u32 = 0;
        let frame_idx = self.frame_index;
        self.frame_index = self.frame_index.wrapping_add(1);

        for slot_idx in 0..max_slots {
            let Some(rec) = self.slots[slot_idx].as_mut() else {
                continue;
            };
            let Some(&cand) = cand_map.get(&rec.key) else {
                continue;
            };
            let slot_u32 = slot_idx as u32;
            active_slot_mask |= 1u32 << slot_u32;

            let pose_changed = !rec.tile_valid
                || (cand.origin - rec.last_origin).length_sq() > 1e-6
                || (cand.direction - rec.last_dir).length_sq() > 1e-6
                || (cand.near_plane - rec.last_near).abs() > 1e-4
                || (cand.far_plane - rec.last_far).abs() > 1e-3
                || (cand.fov_radians - rec.last_fov).abs() > 1e-4;

            // Player headlights and nearby AI headlights (<= 45 m) update every frame; distant AI
            // headlights (> 45 m) stagger every 2nd frame while holding their last rasterized
            // `light_view_proj` locked to the cached atlas tile so shadows never swim.
            let dist_sq_cam = (cand.origin - cam_world_pos).length_sq();
            let allow_dynamic_update = rec.is_static
                || rec.key == SpotShadowKey::PlayerHeadlights
                || !rec.tile_valid
                || dist_sq_cam <= (45.0 * 45.0)
                || ((slot_idx as u64 + frame_idx) & 1) == 0;

            if allow_dynamic_update && pose_changed {
                let (vp, planes) = build_spot_shadow_matrix(
                    cand.origin,
                    cand.direction,
                    cand.near_plane,
                    cand.far_plane,
                    cand.fov_radians,
                );
                let texel_world_per_m =
                    2.0 * (cand.fov_radians.clamp(0.15, 2.6) * 0.5).tan() * inv_tile_res;
                rec.last_origin = cand.origin;
                rec.last_dir = cand.direction;
                rec.last_near = cand.near_plane;
                rec.last_far = cand.far_plane;
                rec.last_fov = cand.fov_radians;
                rec.last_vp = vp;
                rec.last_planes = planes;
                rec.last_bias_params = [
                    texel_world_per_m,
                    SPOT_RECEIVER_DEPTH_BIAS_NDC,
                    filter_radius_texels,
                    inv_tile_res,
                ];
            } else {
                rec.last_bias_params[2] = filter_radius_texels;
                rec.last_bias_params[3] = inv_tile_res;
            }

            let render_this_frame = if rec.is_static {
                let has_dynamic_occluder = dynamic_movers.iter().any(|m| {
                    frustum_intersects_sphere(
                        &rec.last_planes,
                        m.center,
                        m.radius + SPOT_MOVER_SPHERE_PADDING,
                    )
                });
                let dirty = !rec.tile_valid
                    || pose_changed
                    || has_dynamic_occluder
                    || rec.had_dynamic_occluder;
                rec.had_dynamic_occluder = has_dynamic_occluder;
                dirty
            } else {
                allow_dynamic_update
            };
            rec.tile_valid = true;

            uniforms.slots[slot_idx] = SpotShadowSlotUniform {
                light_view_proj: rec.last_vp,
                uv_rect: layout.tile_uv_rect(slot_u32),
                bias_params: rec.last_bias_params,
            };
            assignments.insert(rec.key, (slot_idx as i32, rec.strength));
            tasks.push(SpotShadowTileTask {
                slot: slot_u32,
                key: rec.key,
                viewport: layout.tile_viewport(slot_u32),
                light_view_proj: rec.last_vp,
                frustum_planes: rec.last_planes,
                render_this_frame,
                exclude_owner_key: cand.exclude_owner_key,
            });
        }

        let grid_packed = (layout.grid_cols & 0xFF) | ((layout.grid_rows & 0xFF) << 8);
        uniforms.meta = [
            active_slot_mask,
            spot_filter_mode,
            u32::from(active_slot_mask != 0),
            grid_packed,
        ];

        SpotShadowFramePlan {
            layout,
            tasks,
            assignments,
            uniforms,
        }
    }
}

fn new_slot_record(cand: SpotShadowCandidate, strength: f32) -> SlotRecord {
    SlotRecord {
        key: cand.key,
        strength,
        is_static: cand.is_static,
        tile_valid: false,
        had_dynamic_occluder: false,
        last_origin: Vec3::ZERO,
        last_dir: Vec3::ZERO,
        last_near: 0.0,
        last_far: 0.0,
        last_fov: 0.0,
        last_vp: SpotShadowSlotUniform::default().light_view_proj,
        last_planes: [Plane::new(Vec3::new(0.0, 0.0, 1.0), 0.0); 6],
        last_bias_params: SpotShadowSlotUniform::default().bias_params,
    }
}

#[inline]
fn light_luminance(rgb: [f32; 4]) -> f32 {
    0.2126 * rgb[0].max(0.0) + 0.7152 * rgb[1].max(0.0) + 0.0722 * rgb[2].max(0.0)
}

#[inline]
fn quantize_i32(v: f32) -> i32 {
    if v.is_finite() {
        v.round().clamp(-1e8, 1e8) as i32
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::LightType;

    fn mk_headlight_cand(
        key: SpotShadowKey,
        pos: Vec3,
        dir: Vec3,
        range: f32,
        lum: f32,
    ) -> SpotShadowCandidate {
        SpotShadowCandidate {
            key,
            origin: pos,
            direction: dir.normalized(),
            near_plane: 0.9,
            far_plane: range,
            fov_radians: 70.0_f32.to_radians(),
            diffuse_lum: lum,
            is_static: false,
            exclude_owner_key: match key {
                SpotShadowKey::VehicleHeadlights(k) => Some(k),
                SpotShadowKey::PlayerHeadlights => Some(1),
                SpotShadowKey::StaticSpot(_, _) => None,
            },
        }
    }

    fn mk_static_cand(pos: Vec3, dir: Vec3, range: f32, lum: f32) -> SpotShadowCandidate {
        SpotShadowCandidate {
            key: SpotShadowKey::static_spot([pos.x, pos.y, pos.z], [dir.x, dir.y, dir.z]),
            origin: pos,
            direction: dir.normalized(),
            near_plane: 0.4,
            far_plane: range,
            fov_radians: 65.0_f32.to_radians(),
            diffuse_lum: lum,
            is_static: true,
            exclude_owner_key: None,
        }
    }

    #[test]
    fn atlas_layout_scales_by_quality_and_clamps_max_texture_dim() {
        assert!(!compute_spot_atlas_layout(ShadowQuality::Off, 4096).is_enabled());

        let low = compute_spot_atlas_layout(ShadowQuality::Low, 4096);
        assert_eq!(
            (low.width, low.height, low.tile_size, low.max_slots),
            (512, 512, 512, 1)
        );

        let med = compute_spot_atlas_layout(ShadowQuality::Medium, 4096);
        assert_eq!(
            (med.width, med.height, med.tile_size, med.max_slots),
            (1024, 1024, 512, 4)
        );

        let high = compute_spot_atlas_layout(ShadowQuality::High, 4096);
        assert_eq!(
            (high.width, high.height, high.tile_size, high.max_slots),
            (2048, 1024, 512, 8)
        );
        assert_eq!(high.tile_viewport(5), [512, 512, 512, 512]);
        assert_eq!(high.tile_uv_rect(5), [0.25, 0.5, 0.25, 0.5]);

        let ultra = compute_spot_atlas_layout(ShadowQuality::Ultra, 4096);
        assert_eq!(
            (ultra.width, ultra.height, ultra.tile_size, ultra.max_slots),
            (2048, 2048, 512, 16)
        );

        // Clamped mobile adapter with max_texture_dimension_2d = 1024 halves Ultra tiles to 256².
        let ultra_clamped = compute_spot_atlas_layout(ShadowQuality::Ultra, 1024);
        assert_eq!(
            (
                ultra_clamped.width,
                ultra_clamped.height,
                ultra_clamped.tile_size,
                ultra_clamped.max_slots
            ),
            (1024, 1024, 256, 16)
        );
    }

    #[test]
    fn perspective_spot_matrix_and_frustum_planes_are_consistent() {
        let origin = Vec3::new(10.0, 20.0, 5.0);
        let dir = Vec3::new(0.0, 1.0, 0.0);
        let near = 1.0;
        let far = 50.0;
        let fov = 60.0_f32.to_radians();
        let (vp, planes) = build_spot_shadow_matrix(origin, dir, near, far, fov);

        let proj = |p: Vec3| -> [f32; 4] {
            [
                vp[0] * p.x + vp[4] * p.y + vp[8] * p.z + vp[12],
                vp[1] * p.x + vp[5] * p.y + vp[9] * p.z + vp[13],
                vp[2] * p.x + vp[6] * p.y + vp[10] * p.z + vp[14],
                vp[3] * p.x + vp[7] * p.y + vp[11] * p.z + vp[15],
            ]
        };

        // Point on near plane center maps to ndc = (0, 0, 0)
        let c_near = proj(origin + dir * near);
        assert!((c_near[0] / c_near[3]).abs() < 1e-5);
        assert!((c_near[1] / c_near[3]).abs() < 1e-5);
        assert!((c_near[2] / c_near[3]).abs() < 1e-5);

        // Point on far plane center maps to ndc = (0, 0, 1)
        let c_far = proj(origin + dir * far);
        assert!((c_far[2] / c_far[3] - 1.0).abs() < 1e-5);

        // Inside point passes frustum sphere & AABB tests; behind-origin point fails.
        let inside = origin + dir * 20.0;
        assert!(frustum_intersects_sphere(&planes, inside, 0.5));
        assert!(frustum_intersects_aabb(
            &planes,
            inside - Vec3::new(1.0, 1.0, 1.0),
            inside + Vec3::new(1.0, 1.0, 1.0)
        ));
        let behind = origin - dir * 5.0;
        assert!(!frustum_intersects_sphere(&planes, behind, 0.5));
        assert!(!frustum_intersects_aabb(
            &planes,
            behind - Vec3::new(1.0, 1.0, 1.0),
            behind + Vec3::new(1.0, 1.0, 1.0)
        ));
    }

    #[test]
    fn merged_headlight_projector_handles_paired_and_broken_lamps() {
        let left = LightDesc {
            kind: LightType::Spot,
            position: [-0.9, 10.0, 1.0],
            direction: [0.0, 1.0, 0.0],
            diffuse: [1.4, 1.3, 1.1, 1.0],
            range: 75.0,
            phi: 64.0_f32.to_radians(),
            ..LightDesc::default()
        };
        let right = LightDesc {
            position: [0.9, 10.0, 1.0],
            ..left
        };
        let paired = build_vehicle_headlight_shadow_candidate(42, true, &[left, right]).unwrap();
        assert_eq!(paired.key, SpotShadowKey::PlayerHeadlights);
        assert!((paired.origin.x - 0.0).abs() < 1e-5);
        assert!(
            (paired.origin.y - 9.35).abs() < 1e-4,
            "pulled -0.65 m behind lamps"
        );
        assert!((paired.near_plane - 0.90).abs() < 1e-5);
        assert!((paired.fov_radians - (64.0_f32 * 1.18).to_radians()).abs() < 1e-4);

        let single = build_vehicle_headlight_shadow_candidate(99, false, &[left]).unwrap();
        assert_eq!(single.key, SpotShadowKey::VehicleHeadlights(99));
        assert!((single.origin.x - (-0.9)).abs() < 1e-5);
        assert!(
            (single.origin.y - 10.15).abs() < 1e-4,
            "nudged +0.15 m ahead"
        );
        assert!((single.near_plane - 0.45).abs() < 1e-5);
    }

    #[test]
    fn scheduler_pins_player_applies_hysteresis_smooth_fade_and_static_caching() {
        let mut cache = SpotShadowAtlasCache::new();
        let cam = Vec3::ZERO;
        let player = mk_headlight_cand(
            SpotShadowKey::PlayerHeadlights,
            Vec3::new(0.0, 2.0, 1.0),
            Vec3::new(0.0, 1.0, 0.0),
            75.0,
            1.4,
        );
        let static_lamp = mk_static_cand(
            Vec3::new(0.0, 30.0, 8.0),
            Vec3::new(0.0, 0.0, -1.0),
            40.0,
            1.2,
        );
        let ai_a = mk_headlight_cand(
            SpotShadowKey::VehicleHeadlights(10),
            Vec3::new(0.0, 20.0, 1.0),
            Vec3::new(0.0, 1.0, 0.0),
            75.0,
            1.3,
        );
        let ai_b = mk_headlight_cand(
            SpotShadowKey::VehicleHeadlights(20),
            Vec3::new(0.0, 25.0, 1.0),
            Vec3::new(0.0, 1.0, 0.0),
            75.0,
            1.3,
        );

        // Medium = 4 slots: player -> slot 0, ai_a + ai_b + static_lamp -> slots 1..3, seeded at 1.0.
        let p1 = cache.plan_frame(
            ShadowQuality::Medium,
            2048,
            cam,
            1.0 / 60.0,
            &[player, ai_a, ai_b, static_lamp],
            &[],
        );
        assert_eq!(
            p1.assignments.get(&SpotShadowKey::PlayerHeadlights),
            Some(&(0, 1.0))
        );
        assert_eq!(p1.uniforms.meta[0], 0b1111);
        let static_t1 = p1.tasks.iter().find(|t| t.key == static_lamp.key).unwrap();
        assert!(
            static_t1.render_this_frame,
            "initial static assignment must render"
        );

        // Frame 2: undisturbed static spotlight MUST skip re-rendering.
        let p2 = cache.plan_frame(
            ShadowQuality::Medium,
            2048,
            cam,
            1.0 / 60.0,
            &[player, ai_a, ai_b, static_lamp],
            &[],
        );
        let static_t2 = p2.tasks.iter().find(|t| t.key == static_lamp.key).unwrap();
        assert!(
            !static_t2.render_this_frame,
            "undisturbed static tile must cache"
        );

        // Frame 3: truck enters static spotlight cone -> MUST re-render.
        let mover_in = SpotDynamicMover {
            center: Vec3::new(0.0, 30.0, 1.0),
            radius: 2.5,
        };
        let p3 = cache.plan_frame(
            ShadowQuality::Medium,
            2048,
            cam,
            1.0 / 60.0,
            &[player, ai_a, ai_b, static_lamp],
            &[mover_in],
        );
        let static_t3 = p3.tasks.iter().find(|t| t.key == static_lamp.key).unwrap();
        assert!(
            static_t3.render_this_frame,
            "mover inside cone must dirty static tile"
        );

        // Frame 4: truck leaves cone -> MUST re-render ONCE to clear old silhouette.
        let p4 = cache.plan_frame(
            ShadowQuality::Medium,
            2048,
            cam,
            1.0 / 60.0,
            &[player, ai_a, ai_b, static_lamp],
            &[],
        );
        let static_t4 = p4.tasks.iter().find(|t| t.key == static_lamp.key).unwrap();
        assert!(
            static_t4.render_this_frame,
            "one clean re-render after mover exits"
        );

        // Frame 5: undisturbed again -> skips rendering cleanly.
        let p5 = cache.plan_frame(
            ShadowQuality::Medium,
            2048,
            cam,
            1.0 / 60.0,
            &[player, ai_a, ai_b, static_lamp],
            &[],
        );
        let static_t5 = p5.tasks.iter().find(|t| t.key == static_lamp.key).unwrap();
        assert!(
            !static_t5.render_this_frame,
            "resumes caching after exit clean frame"
        );

        // Hysteresis: a challenger slightly closer than static_lamp (within +25% margin) does NOT evict.
        let mild_challenger = mk_headlight_cand(
            SpotShadowKey::VehicleHeadlights(30),
            Vec3::new(0.0, 28.0, 1.0),
            Vec3::new(0.0, 1.0, 0.0),
            40.0,
            1.25,
        );
        let p6 = cache.plan_frame(
            ShadowQuality::Medium,
            2048,
            cam,
            0.05,
            &[player, ai_a, ai_b, static_lamp, mild_challenger],
            &[],
        );
        assert!(p6.assignments.contains_key(&static_lamp.key));
        assert!(!p6.assignments.contains_key(&mild_challenger.key));

        // Strong challenger clearly beats static_lamp -> static_lamp fades out smoothly before release,
        // then challenger fades in smoothly from < 1.0 up to 1.0!
        let strong_challenger = mk_headlight_cand(
            SpotShadowKey::VehicleHeadlights(40),
            Vec3::new(0.0, 3.0, 1.0),
            Vec3::new(0.0, 1.0, 0.0),
            145.0,
            1.65,
        );
        let p7 = cache.plan_frame(
            ShadowQuality::Medium,
            2048,
            cam,
            0.05,
            &[player, ai_a, ai_b, static_lamp, strong_challenger],
            &[],
        );
        let fade_out_strength = p7.assignments.get(&static_lamp.key).unwrap().1;
        assert!(
            fade_out_strength > 0.1 && fade_out_strength < 0.99,
            "evicted slot should fade out smoothly, got {fade_out_strength}"
        );

        // Advance 2 more 0.06s frames -> old slot finishes fading out, strong_challenger enters & fades in.
        let _ = cache.plan_frame(
            ShadowQuality::Medium,
            2048,
            cam,
            0.06,
            &[player, ai_a, ai_b, static_lamp, strong_challenger],
            &[],
        );
        let p9 = cache.plan_frame(
            ShadowQuality::Medium,
            2048,
            cam,
            0.06,
            &[player, ai_a, ai_b, static_lamp, strong_challenger],
            &[],
        );
        assert!(!p9.assignments.contains_key(&static_lamp.key));
        let (_, ch_s1) = p9.assignments[&strong_challenger.key];
        assert!(
            ch_s1 > 0.0 && ch_s1 < 1.0,
            "new slot fades in smoothly: {ch_s1}"
        );

        // After 0.15 s total, challenger reaches full strength 1.0; player remains at slot 0.
        let p10 = cache.plan_frame(
            ShadowQuality::Medium,
            2048,
            cam,
            0.10,
            &[player, ai_a, ai_b, static_lamp, strong_challenger],
            &[],
        );
        let p11 = cache.plan_frame(
            ShadowQuality::Medium,
            2048,
            cam,
            0.10,
            &[player, ai_a, ai_b, static_lamp, strong_challenger],
            &[],
        );
        assert_eq!(p10.assignments[&SpotShadowKey::PlayerHeadlights], (0, 1.0));
        assert_eq!(p11.assignments[&strong_challenger.key].1, 1.0);

        // Low quality reserves slot 0 strictly for player; AI lights get 0 slots.
        let p_low = cache.plan_frame(
            ShadowQuality::Low,
            2048,
            cam,
            0.016,
            &[ai_a, static_lamp],
            &[],
        );
        assert!(p_low.assignments.is_empty());
        assert_eq!(p_low.uniforms.meta[0], 0);

        // Invalidate forces cached static tile to re-render and seeds strength = 1.0.
        let _ = cache.plan_frame(
            ShadowQuality::Medium,
            2048,
            cam,
            0.016,
            &[player, static_lamp],
            &[],
        );
        cache.invalidate();
        let p_inv = cache.plan_frame(
            ShadowQuality::Medium,
            2048,
            cam,
            0.016,
            &[player, static_lamp],
            &[],
        );
        let st_inv = p_inv
            .tasks
            .iter()
            .find(|t| t.key == static_lamp.key)
            .unwrap();
        assert!(st_inv.render_this_frame);
        assert_eq!(p_inv.assignments[&static_lamp.key].1, 1.0);
    }

    #[test]
    fn player_toggle_preserves_non_player_slots_and_tile_invalidation_preserves_fades() {
        let mut cache = SpotShadowAtlasCache::new();
        let cam = Vec3::ZERO;
        let player = mk_headlight_cand(
            SpotShadowKey::PlayerHeadlights,
            Vec3::new(0.0, 2.0, 1.0),
            Vec3::new(0.0, 1.0, 0.0),
            75.0,
            1.4,
        );
        let static_lamp = mk_static_cand(
            Vec3::new(0.0, 18.0, 8.0),
            Vec3::new(0.0, 0.0, -1.0),
            40.0,
            1.3,
        );
        let ai_a = mk_headlight_cand(
            SpotShadowKey::VehicleHeadlights(10),
            Vec3::new(0.0, 24.0, 1.0),
            Vec3::new(0.0, 1.0, 0.0),
            75.0,
            1.2,
        );

        // Start with player headlights OFF on Medium (4 slots): non-player lights must fill
        // slots[1..4] before slot 0 so turning player headlights ON does not evict the #1 light.
        let p1 = cache.plan_frame(
            ShadowQuality::Medium,
            2048,
            cam,
            1.0 / 60.0,
            &[static_lamp, ai_a],
            &[],
        );
        let (st_slot_before, _) = p1.assignments[&static_lamp.key];
        let (ai_slot_before, _) = p1.assignments[&ai_a.key];
        assert_ne!(st_slot_before, 0, "top non-player light must avoid slot 0");
        assert_ne!(
            ai_slot_before, 0,
            "second non-player light must avoid slot 0"
        );

        // Frame 2: player toggles headlights ON and a new non-player `ai_b` enters a spare slot.
        // Player claims slot 0 cleanly at 1.0 while existing non-player lights keep their exact
        // slots & full strength (and static tile stays cached), and `ai_b` begins fading in.
        let ai_b = mk_headlight_cand(
            SpotShadowKey::VehicleHeadlights(20),
            Vec3::new(0.0, 28.0, 1.0),
            Vec3::new(0.0, 1.0, 0.0),
            75.0,
            1.1,
        );
        let p2 = cache.plan_frame(
            ShadowQuality::Medium,
            2048,
            cam,
            0.05,
            &[player, static_lamp, ai_a, ai_b],
            &[],
        );
        assert_eq!(p2.assignments[&SpotShadowKey::PlayerHeadlights], (0, 1.0));
        assert_eq!(p2.assignments[&static_lamp.key], (st_slot_before, 1.0));
        assert_eq!(p2.assignments[&ai_a.key], (ai_slot_before, 1.0));
        let st_t2 = p2.tasks.iter().find(|t| t.key == static_lamp.key).unwrap();
        assert!(!st_t2.render_this_frame, "static tile stays cached");

        // Room-stream `invalidate_tiles()` marks cached static tiles dirty WITHOUT snapping
        // a newly fading-in non-player spotlight (`ai_b`) to 1.0.
        let ai_b_before = p2.assignments[&ai_b.key].1;
        assert!(ai_b_before > 0.0 && ai_b_before < 1.0);
        cache.invalidate_tiles();
        let p3 = cache.plan_frame(
            ShadowQuality::Medium,
            2048,
            cam,
            0.02,
            &[player, static_lamp, ai_a, ai_b],
            &[],
        );
        let st_t3 = p3.tasks.iter().find(|t| t.key == static_lamp.key).unwrap();
        assert!(
            st_t3.render_this_frame,
            "invalidate_tiles dirties static tiles"
        );
        let ai_b_after = p3.assignments[&ai_b.key].1;
        assert!(
            ai_b_after > ai_b_before && ai_b_after < 1.0,
            "invalidate_tiles must preserve smooth fade progress ({ai_b_before} -> {ai_b_after})"
        );
    }

    #[test]
    fn distant_ai_headlight_staggers_every_other_frame_with_locked_vp() {
        let mut cache = SpotShadowAtlasCache::new();
        let cam = Vec3::ZERO;
        let far_key = SpotShadowKey::VehicleHeadlights(77);
        let mk_far = |y: f32| {
            mk_headlight_cand(
                far_key,
                Vec3::new(0.0, y, 1.0),
                Vec3::new(0.0, -1.0, -0.1).normalized(),
                75.0,
                1.1,
            )
        };

        // Frame 1: initial render always populates the tile (`!tile_valid`).
        let p0 = cache.plan_frame(ShadowQuality::High, 2048, cam, 0.016, &[mk_far(60.0)], &[]);
        let t0 = p0.tasks.iter().find(|t| t.key == far_key).unwrap();
        assert!(t0.render_this_frame, "initial tile must always render");
        let vp0 = t0.light_view_proj;

        // Next 4 moving frames beyond 45 m must alternate `render_this_frame` and hold
        // `light_view_proj` strictly locked to the cached tile on skipped frames.
        let mut prev_vp = vp0;
        let mut rendered_count = 0usize;
        let mut skipped_count = 0usize;
        for step in 1..=4 {
            let p = cache.plan_frame(
                ShadowQuality::High,
                2048,
                cam,
                0.016,
                &[mk_far(60.0 + step as f32 * 0.5)],
                &[],
            );
            let t = p.tasks.iter().find(|t| t.key == far_key).unwrap();
            if t.render_this_frame {
                rendered_count += 1;
                assert_ne!(
                    t.light_view_proj, prev_vp,
                    "updated frame {step} must refresh light_view_proj"
                );
                prev_vp = t.light_view_proj;
            } else {
                skipped_count += 1;
                assert_eq!(
                    t.light_view_proj, prev_vp,
                    "skipped frame {step} must keep light_view_proj locked to cached atlas tile"
                );
            }
        }
        assert_eq!(rendered_count, 2);
        assert_eq!(skipped_count, 2);
    }
}
