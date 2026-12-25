//! GPU-resident modular 3D `.glb` exterior vehicle loader and renderer (`Vehicle3dBank`).
//!
//! Renders `vehicles/<id>/exterior.glb` across every pass of OpenKOR's unified Clustered Forward+
//! `FramePipeline`:
//! - CSM & Spot Shadows (`render_shadows` via `draw_shadow_3d_static`)
//! - Pass 3 `Prepass` & Pass 5 `MainOpaque` (`render_opaque` with `CompareFunc::LessEqual`)
//! - Pass 7 `PostSsr1x` / post-opaque (`render_translucent` for `Glass_Ext` after `ExteriorInterior`)
//! - Side/Rearview Mirrors (`mirror_parity` cull flip) & `EnvProbe` cubemap faces
//!
//! Supports hub-normalized `Wheel0..5` animation (preserving retail override hub deltas so
//! `GraphicsPreset::Classic` remains 100% unmodified), optional `Cab` suspension rock
//! (`rock_x` / `rock_y`), `CabPaint` tinting, emissive `Light_*` lenses, optional `Damage*`
//! meshes, and leak-free `reload_all` / `unload_all`.

use std::collections::{BTreeMap, BTreeSet};

use openkor_formats::gltf::{GltfAlphaMode, GltfScene, mat4_mul_col, parse_glb_vfs};
use openkor_formats::vehicle_mod::{is_exterior_interior_node_name, parse_vehicle_wheel_slot};
use openkor_vfs::Vfs;

use crate::engine::RenderEngine;
use crate::gltf_upload::{
    GltfTexCache, GpuGltfMaterial, apply_gltf_alpha_mode, bake_vertex_color_with_base_factor,
    mat3_cofactor_from_col4, normalize3, transform_point_col4, transform_vec3_col3,
    upload_gltf_material, upload_white_fallback_tex,
};
use crate::pixels::linear_to_srgb_f32;
use crate::semantic_material::{SemanticMaterial, SurfaceClass, SurfaceFlags};
use crate::types::{
    CompareFunc, CullMode, Draw3DState, FilterMode, LightDesc, LogicalViewport, MaterialDesc,
    PBR_MAP_EMISSIVE, PbrTextureMaps, PixelViewport, PrimitiveType, ShadowDrawDesc, StageState,
    StaticBufferId, TexAddress, TextureId, Vertex3D,
};

/// Descriptor passed when lazily loading a modular vehicle into [`Vehicle3dBank`].
#[derive(Debug, Clone, PartialEq)]
pub struct Vehicle3dLoadSpec {
    pub id: String,
    pub model_path: String,
    pub scale: f32,
    pub offset: [f32; 3],
    pub paint_material: String,
}

/// Per-instance per-frame draw parameters for [`Vehicle3dBank`].
#[derive(Debug, Clone)]
pub struct Vehicle3dDrawState {
    pub truck_world_col: [f32; 16],
    pub wheel_local_mats: [[f32; 16]; 6],
    /// Present for retail overrides (`< retail_count`) so wheel transforms preserve `.glb` arch
    /// alignment while keeping retail `CarModelRuntime` hubs untouched for `Classic` mode.
    pub retail_wheel_rest_hubs: Option<[[f32; 3]; 6]>,
    pub wheel_count: usize,
    pub rock_x: f32,
    pub rock_y: f32,
    pub paint_rgb: [f32; 3],
    pub headlights_on: bool,
    pub taillights_on: bool,
    pub brakelights_on: bool,
    pub reverselights_on: bool,
    pub damage_front: i32,
    pub damage_rear: i32,
    pub damage_left: i32,
    pub damage_right: i32,
    pub view_matrix: [f32; 16],
    pub proj_matrix: [f32; 16],
    pub pixel_viewport: PixelViewport,
    pub logical_viewport: LogicalViewport,
    pub fog_enable: bool,
    pub fog_start: f32,
    pub fog_end: f32,
    pub fog_color: [f32; 4],
    pub mirror_parity: bool,
    pub classic_shading: bool,
    pub include_exterior_interior: bool,
    /// Per-draw Classic / non-clustered lighting state (prevents black silhouettes in Classic mode).
    pub global_ambient: [f32; 4],
    pub lights: [LightDesc; 8],
    pub light_count: usize,
}

impl Default for Vehicle3dDrawState {
    fn default() -> Self {
        Self {
            truck_world_col: StageState::identity_matrix(),
            wheel_local_mats: [StageState::identity_matrix(); 6],
            retail_wheel_rest_hubs: None,
            wheel_count: 4,
            rock_x: 0.0,
            rock_y: 0.0,
            paint_rgb: [1.0, 1.0, 1.0],
            headlights_on: false,
            taillights_on: false,
            brakelights_on: false,
            reverselights_on: false,
            damage_front: 0,
            damage_rear: 0,
            damage_left: 0,
            damage_right: 0,
            view_matrix: StageState::identity_matrix(),
            proj_matrix: StageState::identity_matrix(),
            pixel_viewport: PixelViewport::full(1280, 720),
            logical_viewport: LogicalViewport::new(0.0, 0.0, 1280.0, 720.0),
            fog_enable: false,
            fog_start: 100.0,
            fog_end: 800.0,
            fog_color: [0.5, 0.5, 0.5, 1.0],
            mirror_parity: false,
            classic_shading: false,
            include_exterior_interior: true,
            global_ambient: [0.45, 0.45, 0.45, 1.0],
            lights: [LightDesc::default(); 8],
            light_count: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DamageRegion {
    Front,
    Rear,
    Left,
    Right,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum VehicleNodeRole {
    Static,
    Wheel(u8),
    Cab,
    GlassExt,
    ExteriorInterior,
    LightHead,
    LightTail,
    LightBrake,
    LightReverse,
    Damage { region: DamageRegion, level: u8 },
}

impl VehicleNodeRole {
    fn classify(name: &str) -> Self {
        if let Ok(Some(slot)) = parse_vehicle_wheel_slot(name) {
            return Self::Wheel(slot);
        }
        if is_exterior_interior_node_name(name) {
            return Self::ExteriorInterior;
        }
        let lower = name.trim().to_ascii_lowercase();
        let base = lower.split('.').next().unwrap_or(&lower);

        if matches!(
            base,
            "cab" | "cabbody" | "cab_body" | "booth" | "boothspace"
        ) {
            return Self::Cab;
        }
        if matches!(
            base,
            "glass_ext" | "glassext" | "windshield_ext" | "windows_ext" | "exteriorglass"
        ) || base.starts_with("glass_ext_")
        {
            return Self::GlassExt;
        }
        if base.starts_with("light_head") || base.starts_with("headlight") {
            return Self::LightHead;
        }
        if base.starts_with("light_brake")
            || base.starts_with("brakelight")
            || base.starts_with("stoplight")
        {
            return Self::LightBrake;
        }
        if base.starts_with("light_reverse") || base.starts_with("reverselight") {
            return Self::LightReverse;
        }
        if base.starts_with("light_tail") || base.starts_with("taillight") {
            return Self::LightTail;
        }

        if let Some(dmg) = parse_damage_role(base) {
            return dmg;
        }
        Self::Static
    }
}

fn parse_damage_role(base: &str) -> Option<VehicleNodeRole> {
    let level = if base.ends_with("_dmg0") || base.ends_with("dmg0") {
        0u8
    } else if base.ends_with("_dmg1") || base.ends_with("dmg1") {
        1u8
    } else if base.ends_with("_dmg2") || base.ends_with("dmg2") {
        2u8
    } else {
        return None;
    };
    let region = if base.contains("rear") || base.contains("back") || base.contains("tail") {
        DamageRegion::Rear
    } else if base.contains("doorl") || base.contains("left") || base.contains("_l_") {
        DamageRegion::Left
    } else if base.contains("doorr") || base.contains("right") || base.contains("_r_") {
        DamageRegion::Right
    } else {
        DamageRegion::Front
    };
    Some(VehicleNodeRole::Damage { region, level })
}

struct GpuVehicleBatch {
    first_index: u32,
    index_count: u32,
    material_idx: Option<usize>,
    role: VehicleNodeRole,
    in_cab: bool,
    in_exterior_interior: bool,
    is_translucent: bool,
    cast_shadow: bool,
    det_negative: bool,
}

struct LoadedVehicle3d {
    static_buffer: Option<StaticBufferId>,
    owned_textures: Vec<TextureId>,
    white_tex: TextureId,
    materials: Vec<GpuGltfMaterial>,
    batches: Vec<GpuVehicleBatch>,
    glb_wheel_hubs: [[f32; 3]; 6],
    cab_pivot: [f32; 3],
    has_exterior_interior: bool,
}

/// GPU-resident modular 3D exterior vehicle bank keyed by lowercase vehicle ID.
#[derive(Default)]
pub struct Vehicle3dBank {
    loaded: BTreeMap<String, LoadedVehicle3d>,
    failed: BTreeSet<String>,
}

impl Vehicle3dBank {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the total number of GPU textures currently owned across all loaded vehicles.
    #[must_use]
    pub fn total_texture_count(&self) -> usize {
        self.loaded.values().map(|v| v.owned_textures.len()).sum()
    }

    /// Returns the number of currently loaded vehicles.
    #[must_use]
    pub fn loaded_count(&self) -> usize {
        self.loaded.len()
    }

    fn lookup_loaded(&self, id: &str) -> Option<&LoadedVehicle3d> {
        let trimmed = id.trim();
        if let Some(v) = self.loaded.get(trimmed) {
            return Some(v);
        }
        self.loaded
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(trimmed))
            .map(|(_, v)| v)
    }

    /// Returns `true` when `id` is successfully resident in GPU memory.
    #[must_use]
    pub fn is_loaded(&self, id: &str) -> bool {
        self.lookup_loaded(id).is_some()
    }

    /// Returns `true` when `id` is either already resident or previously failed to load
    /// (avoids rebuilding [`Vehicle3dLoadSpec`] strings every frame).
    #[must_use]
    pub fn is_known(&self, id: &str) -> bool {
        let trimmed = id.trim();
        self.is_loaded(trimmed) || self.failed.iter().any(|k| k.eq_ignore_ascii_case(trimmed))
    }

    /// Returns `true` if `id` is loaded and owns its own `ExteriorInterior` meshes inside
    /// `exterior.glb` (so `Cabin3dBank` does not double-draw its interior LOD).
    #[must_use]
    pub fn has_exterior_interior(&self, id: &str) -> bool {
        self.lookup_loaded(id)
            .is_some_and(|v| v.has_exterior_interior)
    }

    /// Lazily loads and uploads `spec.model_path` into GPU memory on first visibility.
    /// Returns `true` when the vehicle is resident and ready to render.
    pub fn ensure_loaded(
        &mut self,
        engine: &mut RenderEngine,
        vfs: &dyn Vfs,
        spec: &Vehicle3dLoadSpec,
    ) -> bool {
        let key = spec.id.trim().to_ascii_lowercase();
        if key.is_empty() {
            return false;
        }
        if self.loaded.contains_key(&key) {
            return true;
        }
        if self.failed.contains(&key) {
            return false;
        }
        match load_vehicle_3d(engine, vfs, spec) {
            Ok(loaded) => {
                self.loaded.insert(key, loaded);
                true
            }
            Err(err) => {
                log::warn!(
                    "Vehicle3dBank: failed to load '{}' from '{}': {err}",
                    spec.id,
                    spec.model_path
                );
                self.failed.insert(key);
                false
            }
        }
    }

    /// Destroys all owned GPU buffers and textures and clears both loaded and failed caches
    /// so subsequent visible draws hot-reload cleanly from `Vfs` (used on `Ctrl+F5` and surface
    /// suspend/recreate).
    pub fn unload_all(&mut self, engine: &mut RenderEngine) {
        for (_, veh) in std::mem::take(&mut self.loaded) {
            if let Some(sb) = veh.static_buffer {
                engine.destroy_static_buffer(sb);
            }
            for tex in veh.owned_textures {
                engine.destroy_texture(tex);
            }
        }
        self.failed.clear();
    }

    /// Alias for [`Self::unload_all`]: releases all cached `.glb` vehicles and negative-lookup
    /// entries so every visible modular vehicle re-parses and re-uploads cleanly on the next frame.
    pub fn reload_all(&mut self, engine: &mut RenderEngine) {
        self.unload_all(engine);
    }

    /// Submits opaque/cutout exterior hull and wheels into the currently open CSM or spotlight
    /// shadow pass (`draw_shadow_3d_static`), skipping `Glass_Ext`, `BLEND`, and `ExteriorInterior`.
    pub fn render_shadows(
        &self,
        engine: &mut RenderEngine,
        id: &str,
        state: &Vehicle3dDrawState,
    ) -> Result<usize, crate::RenderError> {
        let Some(veh) = self.lookup_loaded(id) else {
            return Ok(0);
        };
        let Some(sb) = veh.static_buffer else {
            return Ok(0);
        };

        let cab_world = compute_cab_world_mat(
            &state.truck_world_col,
            veh.cab_pivot,
            state.rock_x,
            state.rock_y,
        );
        let mut draws = 0usize;
        for batch in &veh.batches {
            if !batch.cast_shadow || !is_batch_visible(batch, state) {
                continue;
            }
            let mat = batch.material_idx.and_then(|mi| veh.materials.get(mi));
            let world_matrix = batch_world_matrix(batch, veh, state, &cab_world);
            let double_sided = mat.is_some_and(|m| m.double_sided);
            let cull_mode = if double_sided {
                CullMode::None
            } else if batch.det_negative {
                CullMode::Ccw
            } else {
                CullMode::Cw
            };
            let cutout_texture = mat.and_then(|m| {
                matches!(m.alpha_mode, GltfAlphaMode::Mask { .. }).then_some(m.base_color_tex)
            });
            let desc = ShadowDrawDesc {
                world_matrix,
                primitive: PrimitiveType::TriangleList,
                cull_mode,
                cutout_texture,
                address_u: TexAddress::Wrap,
                address_v: TexAddress::Wrap,
            };
            engine.draw_shadow_3d_static(&desc, sb, batch.first_index, batch.index_count)?;
            draws += 1;
        }
        Ok(draws)
    }

    /// Submits opaque and `MASK` exterior meshes (hull, wheels, emissive lenses, and optionally
    /// opaque `ExteriorInterior`) with `z_func = CompareFunc::LessEqual, z_write_enable = true`.
    /// Safe for Pass 3 `Prepass`, Pass 5 `MainOpaque`, Mirrors, and `EnvProbe`.
    pub fn render_opaque(
        &self,
        engine: &mut RenderEngine,
        id: &str,
        state: &Vehicle3dDrawState,
    ) -> Result<usize, crate::RenderError> {
        self.render_subset(engine, id, state, false)
    }

    /// Submits translucent (`BLEND` / `Glass_Ext`) meshes with `z_enable = true,
    /// z_write_enable = false, z_func = CompareFunc::LessEqual` (Pass 7 `PostSsr1x`, Mirrors,
    /// and `EnvProbe`). Must be invoked strictly AFTER opaque `ExteriorInterior`.
    pub fn render_translucent(
        &self,
        engine: &mut RenderEngine,
        id: &str,
        state: &Vehicle3dDrawState,
    ) -> Result<usize, crate::RenderError> {
        self.render_subset(engine, id, state, true)
    }

    fn render_subset(
        &self,
        engine: &mut RenderEngine,
        id: &str,
        state: &Vehicle3dDrawState,
        translucent_pass: bool,
    ) -> Result<usize, crate::RenderError> {
        let Some(veh) = self.lookup_loaded(id) else {
            return Ok(0);
        };
        let Some(sb) = veh.static_buffer else {
            return Ok(0);
        };

        let cab_world = compute_cab_world_mat(
            &state.truck_world_col,
            veh.cab_pivot,
            state.rock_x,
            state.rock_y,
        );
        let mut draws = 0usize;
        for batch in &veh.batches {
            if batch.is_translucent != translucent_pass || !is_batch_visible(batch, state) {
                continue;
            }
            let mat = batch.material_idx.and_then(|mi| veh.materials.get(mi));
            let world_matrix = batch_world_matrix(batch, veh, state, &cab_world);
            let double_sided = mat.is_some_and(|m| m.double_sided);
            let flip = batch.det_negative ^ state.mirror_parity;
            let cull_mode = if double_sided {
                CullMode::None
            } else if flip {
                CullMode::Ccw
            } else {
                CullMode::Cw
            };

            let mut st = Draw3DState {
                primitive: PrimitiveType::TriangleList,
                world_matrix,
                view_matrix: state.view_matrix,
                proj_matrix: state.proj_matrix,
                pixel_viewport: state.pixel_viewport,
                logical_viewport: state.logical_viewport,
                z_enable: true,
                z_write_enable: !translucent_pass,
                z_func: CompareFunc::LessEqual,
                cull_mode,
                lighting_enable: true,
                has_normal: true,
                has_diffuse: true,
                global_ambient: state.global_ambient,
                lights: state.lights,
                light_count: state.light_count.min(8),
                fog_enable: state.fog_enable,
                fog_start: state.fog_start,
                fog_end: state.fog_end,
                fog_color: state.fog_color,
                ..Default::default()
            };

            let (tex, bc, pbr_maps, alpha_mode, is_paint) = if let Some(m) = mat {
                (
                    m.base_color_tex,
                    m.base_color_factor,
                    m.pbr_maps,
                    m.alpha_mode,
                    m.is_paint_target,
                )
            } else {
                (
                    veh.white_tex,
                    [1.0, 1.0, 1.0, 1.0],
                    PbrTextureMaps::default(),
                    GltfAlphaMode::Opaque,
                    false,
                )
            };

            let lamp_active = match batch.role {
                VehicleNodeRole::LightHead => Some((state.headlights_on, [1.0, 0.96, 0.86])),
                VehicleNodeRole::LightTail => Some((state.taillights_on, [0.95, 0.08, 0.05])),
                VehicleNodeRole::LightBrake => Some((state.brakelights_on, [1.0, 0.06, 0.04])),
                VehicleNodeRole::LightReverse => Some((state.reverselights_on, [1.0, 0.98, 0.92])),
                _ => None,
            };

            if let Some((is_lit, default_rgb)) = lamp_active
                && is_lit
            {
                st.lighting_enable = false;
                st.has_normal = false;
                st.has_diffuse = false;
                let rgb = if let Some(m) = mat
                    && (m.emissive_factor[0] > 1e-4
                        || m.emissive_factor[1] > 1e-4
                        || m.emissive_factor[2] > 1e-4)
                {
                    m.emissive_factor
                } else {
                    default_rgb
                };
                st.unlit_tint_rgba = [rgb[0] * 1.4, rgb[1] * 1.4, rgb[2] * 1.4, bc[3]];
                apply_gltf_alpha_mode(&mut st, alpha_mode);
                st.stages[0] = StageState {
                    texture: tex,
                    color_op: 4,
                    color_arg1: 2,
                    color_arg2: 0,
                    alpha_op: 4,
                    alpha_arg1: 2,
                    alpha_arg2: 0,
                    tex_coord_index: 0,
                    address_u: TexAddress::Wrap,
                    address_v: TexAddress::Wrap,
                    mag_filter: FilterMode::Linear,
                    min_filter: FilterMode::Linear,
                    mip_enabled: matches!(alpha_mode, GltfAlphaMode::Opaque),
                    ..StageState::default_stage(0)
                };
                let mut sem = SemanticMaterial::from_class(SurfaceClass::Emissive, 0);
                sem.emissive_gain = 3.0;
                st.semantic_material = sem;
            } else {
                if is_paint {
                    let bc_srgb = [
                        linear_to_srgb_f32(bc[0].clamp(0.0, 1.0)),
                        linear_to_srgb_f32(bc[1].clamp(0.0, 1.0)),
                        linear_to_srgb_f32(bc[2].clamp(0.0, 1.0)),
                    ];
                    let diff = [
                        bc_srgb[0] * state.paint_rgb[0],
                        bc_srgb[1] * state.paint_rgb[1],
                        bc_srgb[2] * state.paint_rgb[2],
                        bc[3],
                    ];
                    st.color_vertex = false;
                    st.diff_mat_src = 0;
                    st.amb_mat_src = 0;
                    st.material = MaterialDesc {
                        diffuse: diff,
                        ambient: diff,
                        emissive: [0.0; 4],
                    };
                } else {
                    st.color_vertex = true;
                    st.diff_mat_src = 1;
                    st.amb_mat_src = 1;
                    st.material = MaterialDesc {
                        diffuse: [1.0, 1.0, 1.0, 1.0],
                        ambient: [1.0, 1.0, 1.0, 1.0],
                        emissive: [0.0; 4],
                    };
                }
                apply_gltf_alpha_mode(&mut st, alpha_mode);
                if batch.role == VehicleNodeRole::GlassExt {
                    st.alpha_blend_enable = true;
                    st.z_write_enable = false;
                }
                st.stages[0] = StageState {
                    texture: tex,
                    color_op: 4,
                    color_arg1: 2,
                    color_arg2: 0,
                    alpha_op: 4,
                    alpha_arg1: 2,
                    alpha_arg2: 0,
                    tex_coord_index: 0,
                    address_u: TexAddress::Wrap,
                    address_v: TexAddress::Wrap,
                    mag_filter: FilterMode::Linear,
                    min_filter: FilterMode::Linear,
                    mip_enabled: matches!(alpha_mode, GltfAlphaMode::Opaque),
                    ..StageState::default_stage(0)
                };
                if !state.classic_shading {
                    let mut eff_pbr = pbr_maps;
                    if lamp_active.is_some() {
                        // Lamp is OFF -> clear emissive mask so lens doesn't glow.
                        eff_pbr.mask &= !PBR_MAP_EMISSIVE;
                    }
                    st.pbr_maps = eff_pbr;
                    st.semantic_material = semantic_material_for_vehicle_batch(
                        batch.role,
                        batch.in_exterior_interior,
                        is_paint,
                    );
                }
            }

            engine.draw_3d_static(&st, sb, batch.first_index, batch.index_count)?;
            draws += 1;
        }
        Ok(draws)
    }
}

fn semantic_material_for_vehicle_batch(
    role: VehicleNodeRole,
    in_exterior_interior: bool,
    is_paint: bool,
) -> SemanticMaterial {
    let opaque_shadow_flags = SurfaceFlags::RECEIVES_SHADOW | SurfaceFlags::CASTS_SHADOW;
    if role == VehicleNodeRole::GlassExt {
        SemanticMaterial::from_class(
            SurfaceClass::Glass,
            SurfaceFlags::REFRACTIVE_GLASS | SurfaceFlags::RECEIVES_SHADOW,
        )
    } else if in_exterior_interior {
        SemanticMaterial::from_class(SurfaceClass::CabInterior, SurfaceFlags::RECEIVES_SHADOW)
    } else if is_paint {
        SemanticMaterial::from_class(SurfaceClass::CarPaint, opaque_shadow_flags)
    } else {
        SemanticMaterial::from_class(SurfaceClass::Default, opaque_shadow_flags)
    }
}

fn is_batch_visible(batch: &GpuVehicleBatch, state: &Vehicle3dDrawState) -> bool {
    if batch.in_exterior_interior && !state.include_exterior_interior {
        return false;
    }
    match batch.role {
        VehicleNodeRole::Wheel(slot) => (slot as usize) < state.wheel_count,
        VehicleNodeRole::Damage { region, level } => {
            let active_level = match region {
                DamageRegion::Front => state.damage_front,
                DamageRegion::Rear => state.damage_rear,
                DamageRegion::Left => state.damage_left,
                DamageRegion::Right => state.damage_right,
            }
            .clamp(0, 2) as u8;
            active_level == level
        }
        _ => true,
    }
}

/// Computes the local wheel transform for `slot`, applying retail-override hub delta cleanly so
/// wheels sit inside `.glb` wheel arches even when retail `CarModelRuntime` hubs are preserved.
#[must_use]
pub fn compute_wheel_local_mat(
    wheel_local_mat: &[f32; 16],
    glb_rest_hub: [f32; 3],
    retail_rest_hub: Option<[f32; 3]>,
) -> [f32; 16] {
    let mut out = *wheel_local_mat;
    if let Some(ret) = retail_rest_hub {
        out[12] = glb_rest_hub[0] + (wheel_local_mat[12] - ret[0]);
        out[13] = glb_rest_hub[1] + (wheel_local_mat[13] - ret[1]);
        out[14] = glb_rest_hub[2] + (wheel_local_mat[14] - ret[2]);
    }
    out
}

fn compute_cab_world_mat(
    truck_world_col: &[f32; 16],
    pivot: [f32; 3],
    rock_x: f32,
    rock_y: f32,
) -> [f32; 16] {
    if rock_x.abs() < 1e-5 && rock_y.abs() < 1e-5 {
        return *truck_world_col;
    }
    let (sx, cx) = rock_x.sin_cos();
    let (sy, cy) = rock_y.sin_cos();
    let rx = [
        1.0, 0.0, 0.0, 0.0, 0.0, cx, sx, 0.0, 0.0, -sx, cx, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let ry = [
        cy, 0.0, -sy, 0.0, 0.0, 1.0, 0.0, 0.0, sy, 0.0, cy, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    let t_neg = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, -pivot[0], -pivot[1],
        -pivot[2], 1.0,
    ];
    let t_pos = [
        1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, pivot[0], pivot[1], pivot[2],
        1.0,
    ];
    let rot = mat4_mul_col(&rx, &ry);
    let local = mat4_mul_col(&t_pos, &mat4_mul_col(&rot, &t_neg));
    mat4_mul_col(truck_world_col, &local)
}

fn batch_world_matrix(
    batch: &GpuVehicleBatch,
    veh: &LoadedVehicle3d,
    state: &Vehicle3dDrawState,
    cab_world: &[f32; 16],
) -> [f32; 16] {
    match batch.role {
        VehicleNodeRole::Wheel(slot) => {
            let idx = (slot as usize).min(5);
            let retail_rest = state.retail_wheel_rest_hubs.map(|h| h[idx]);
            let local = compute_wheel_local_mat(
                &state.wheel_local_mats[idx],
                veh.glb_wheel_hubs[idx],
                retail_rest,
            );
            mat4_mul_col(&state.truck_world_col, &local)
        }
        _ if batch.in_cab => *cab_world,
        _ => state.truck_world_col,
    }
}

fn load_vehicle_3d(
    engine: &mut RenderEngine,
    vfs: &dyn Vfs,
    spec: &Vehicle3dLoadSpec,
) -> Result<LoadedVehicle3d, String> {
    let scene = parse_glb_vfs(vfs, &spec.model_path)
        .map_err(|e| format!("failed to parse '{}': {e}", spec.model_path))?;
    upload_gltf_vehicle(engine, &scene, spec)
}

fn upload_gltf_vehicle(
    engine: &mut RenderEngine,
    scene: &GltfScene,
    spec: &Vehicle3dLoadSpec,
) -> Result<LoadedVehicle3d, String> {
    let mut owned_textures = Vec::new();
    let white_tex = upload_white_fallback_tex(engine)?;
    owned_textures.push(white_tex);

    let mut tex_cache = GltfTexCache::default();
    let mut gpu_materials = Vec::with_capacity(scene.materials.len());
    let upload_res: Result<(), String> = (|| {
        for mat in &scene.materials {
            let gm = upload_gltf_material(
                engine,
                scene,
                mat,
                white_tex,
                None,
                &spec.paint_material,
                &mut tex_cache,
                &mut owned_textures,
            )?;
            gpu_materials.push(gm);
        }
        Ok(())
    })();
    if let Err(err) = upload_res {
        for tex in owned_textures {
            engine.destroy_texture(tex);
        }
        return Err(err);
    }

    let s = spec.scale;
    let root_mat = [
        s,
        0.0,
        0.0,
        0.0,
        0.0,
        s,
        0.0,
        0.0,
        0.0,
        0.0,
        s,
        0.0,
        spec.offset[0],
        spec.offset[1],
        spec.offset[2],
        1.0,
    ];

    let node_count = scene.nodes.len();
    let mut roles: Vec<VehicleNodeRole> = scene
        .nodes
        .iter()
        .map(|n| VehicleNodeRole::classify(&n.name))
        .collect();
    let mut rest_world = vec![StageState::identity_matrix(); node_count];
    let mut rest_det_neg = vec![false; node_count];
    let mut in_cab = vec![false; node_count];
    let mut in_ext_int = vec![false; node_count];
    let mut visited = vec![false; node_count];
    let mut cab_pivot = [0.0_f32; 3];
    let mut has_cab_pivot = false;

    struct PrepItem {
        idx: usize,
        parent_world: [f32; 16],
        parent_det_neg: bool,
        parent_in_cab: bool,
        parent_in_ext: bool,
        inherited_role: Option<VehicleNodeRole>,
    }
    let mut stack = Vec::with_capacity(node_count);
    for &r in scene.roots.iter().rev() {
        stack.push(PrepItem {
            idx: r,
            parent_world: root_mat,
            parent_det_neg: false,
            parent_in_cab: false,
            parent_in_ext: false,
            inherited_role: None,
        });
    }
    while let Some(it) = stack.pop() {
        if visited[it.idx] {
            continue;
        }
        visited[it.idx] = true;
        if roles[it.idx] == VehicleNodeRole::Static
            && let Some(inh) = it.inherited_role
        {
            roles[it.idx] = inh;
        }
        let role = roles[it.idx];
        let node = &scene.nodes[it.idx];
        let world = mat4_mul_col(&it.parent_world, &node.local_matrix);
        let det_neg = it.parent_det_neg ^ node.local_det_negative;
        let is_cab = role == VehicleNodeRole::Cab;
        if is_cab && !has_cab_pivot {
            cab_pivot = [world[12], world[13], world[14]];
            has_cab_pivot = true;
        }
        let next_in_cab =
            (it.parent_in_cab || is_cab) && !matches!(role, VehicleNodeRole::Wheel(_));
        let next_in_ext = it.parent_in_ext || role == VehicleNodeRole::ExteriorInterior;
        let next_inh = match role {
            VehicleNodeRole::Wheel(_)
            | VehicleNodeRole::GlassExt
            | VehicleNodeRole::LightHead
            | VehicleNodeRole::LightTail
            | VehicleNodeRole::LightBrake
            | VehicleNodeRole::LightReverse
            | VehicleNodeRole::Damage { .. } => Some(role),
            _ => it.inherited_role,
        };

        rest_world[it.idx] = world;
        rest_det_neg[it.idx] = det_neg;
        in_cab[it.idx] = next_in_cab;
        in_ext_int[it.idx] = next_in_ext;
        for &ch in node.children.iter().rev() {
            stack.push(PrepItem {
                idx: ch,
                parent_world: world,
                parent_det_neg: det_neg,
                parent_in_cab: next_in_cab,
                parent_in_ext: next_in_ext,
                inherited_role: next_inh,
            });
        }
    }

    // First pass: compute exact world AABB centers for each wheel slot so Wheel0..5 meshes are
    // hub-normalized to `(0, 0, 0)` on upload (zero double-translation during spin/steer).
    let mut wheel_bounds: [Option<([f32; 3], [f32; 3])>; 6] = [None; 6];
    for (idx, node) in scene.nodes.iter().enumerate() {
        let VehicleNodeRole::Wheel(slot) = roles[idx] else {
            continue;
        };
        let slot_i = (slot as usize).min(5);
        if let Some(mesh_idx) = node.mesh
            && let Some(mesh) = scene.meshes.get(mesh_idx)
        {
            for prim in &mesh.primitives {
                for gv in &prim.vertices {
                    let wp = transform_point_col4(&rest_world[idx], gv.pos);
                    match &mut wheel_bounds[slot_i] {
                        Some((lo, hi)) => {
                            for c in 0..3 {
                                lo[c] = lo[c].min(wp[c]);
                                hi[c] = hi[c].max(wp[c]);
                            }
                        }
                        None => wheel_bounds[slot_i] = Some((wp, wp)),
                    }
                }
            }
        }
    }
    let mut glb_wheel_hubs = [[0.0_f32; 3]; 6];
    for i in 0..6 {
        if let Some((lo, hi)) = wheel_bounds[i] {
            glb_wheel_hubs[i] = [
                0.5 * (lo[0] + hi[0]),
                0.5 * (lo[1] + hi[1]),
                0.5 * (lo[2] + hi[2]),
            ];
        }
    }

    // Second pass: bake all vertices into vehicle-local space (or hub-centered space for wheels)
    // and pack into one StaticBufferId slab.
    let mut all_verts = Vec::<Vertex3D>::new();
    let mut all_indices = Vec::<u32>::new();
    let mut batches = Vec::<GpuVehicleBatch>::new();
    let mut has_exterior_interior = false;

    for (idx, node) in scene.nodes.iter().enumerate() {
        let Some(mesh_idx) = node.mesh else {
            continue;
        };
        let Some(mesh) = scene.meshes.get(mesh_idx) else {
            continue;
        };
        let role = roles[idx];
        let wheel_hub_shift = match role {
            VehicleNodeRole::Wheel(slot) => glb_wheel_hubs[(slot as usize).min(5)],
            _ => [0.0; 3],
        };
        let normal_mat = mat3_cofactor_from_col4(&rest_world[idx]);
        let flip_winding = rest_det_neg[idx];

        for prim in &mesh.primitives {
            if prim.vertices.is_empty() || prim.indices.len() < 3 {
                continue;
            }
            let base_vertex = all_verts.len() as u32;
            let mat = prim.material.and_then(|mi| gpu_materials.get(mi));
            for gv in &prim.vertices {
                let mut pos = transform_point_col4(&rest_world[idx], gv.pos);
                pos[0] -= wheel_hub_shift[0];
                pos[1] -= wheel_hub_shift[1];
                pos[2] -= wheel_hub_shift[2];
                let normal = normalize3(transform_vec3_col3(&normal_mat, gv.normal));
                let color = if let Some(m) = mat {
                    bake_vertex_color_with_base_factor(gv.color, m.base_color_factor)
                } else {
                    gv.color
                };
                all_verts.push(Vertex3D {
                    pos,
                    normal,
                    color,
                    uv0: gv.uv0,
                    uv1: gv.uv1,
                });
            }

            let first_index = all_indices.len() as u32;
            let tri_count = prim.indices.len() / 3;
            all_indices.reserve(tri_count * 3);
            for tri in prim.indices.as_chunks::<3>().0 {
                if flip_winding {
                    all_indices.push(base_vertex + tri[0]);
                    all_indices.push(base_vertex + tri[2]);
                    all_indices.push(base_vertex + tri[1]);
                } else {
                    all_indices.push(base_vertex + tri[0]);
                    all_indices.push(base_vertex + tri[1]);
                    all_indices.push(base_vertex + tri[2]);
                }
            }
            let index_count = (tri_count * 3) as u32;
            let is_translucent = role == VehicleNodeRole::GlassExt
                || mat.is_some_and(|m| matches!(m.alpha_mode, GltfAlphaMode::Blend));
            let cast_shadow = !is_translucent && !in_ext_int[idx];
            if in_ext_int[idx] {
                has_exterior_interior = true;
            }
            batches.push(GpuVehicleBatch {
                first_index,
                index_count,
                material_idx: prim.material,
                role,
                in_cab: in_cab[idx],
                in_exterior_interior: in_ext_int[idx],
                is_translucent,
                cast_shadow,
                // Winding was already flipped during bake, so runtime det_negative is false.
                det_negative: false,
            });
        }
    }

    let static_buffer = if !all_verts.is_empty() && !all_indices.is_empty() {
        match engine.upload_static_buffer(&all_verts, &all_indices) {
            Ok(sb) => Some(sb),
            Err(err) => {
                for tex in owned_textures {
                    engine.destroy_texture(tex);
                }
                return Err(format!("vehicle static buffer upload failed: {err}"));
            }
        }
    } else {
        None
    };

    Ok(LoadedVehicle3d {
        static_buffer,
        owned_textures,
        white_tex,
        materials: gpu_materials,
        batches,
        glb_wheel_hubs,
        cab_pivot,
        has_exterior_interior,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use openkor_vfs::MemoryVfs;

    #[test]
    fn vehicle_3d_role_classification_and_hub_delta_math() {
        assert_eq!(
            VehicleNodeRole::classify("Wheel0"),
            VehicleNodeRole::Wheel(0)
        );
        assert_eq!(
            VehicleNodeRole::classify("Wheel_RR2.001"),
            VehicleNodeRole::Wheel(5)
        );
        assert_eq!(VehicleNodeRole::classify("CabBody"), VehicleNodeRole::Cab);
        assert_eq!(
            VehicleNodeRole::classify("Glass_Ext"),
            VehicleNodeRole::GlassExt
        );
        assert_eq!(
            VehicleNodeRole::classify("ExteriorInterior"),
            VehicleNodeRole::ExteriorInterior
        );
        assert_eq!(
            VehicleNodeRole::classify("Light_BrakeL"),
            VehicleNodeRole::LightBrake
        );
        assert_eq!(
            VehicleNodeRole::classify("Light_ReverseR"),
            VehicleNodeRole::LightReverse
        );
        assert_eq!(
            VehicleNodeRole::classify("Hood_dmg2"),
            VehicleNodeRole::Damage {
                region: DamageRegion::Front,
                level: 2,
            }
        );

        // Retail override hub delta preserves glb arch alignment + suspension bounce.
        let mut wheel_mat = StageState::identity_matrix();
        wheel_mat[12] = -1.0;
        wheel_mat[13] = 2.0;
        wheel_mat[14] = 0.65; // +0.15m suspension bounce above retail rest z=0.50
        let adj = compute_wheel_local_mat(&wheel_mat, [-1.15, 2.30, 0.55], Some([-1.0, 2.0, 0.50]));
        assert!((adj[12] - (-1.15)).abs() < 1e-5);
        assert!((adj[13] - 2.30).abs() < 1e-5);
        assert!((adj[14] - 0.70).abs() < 1e-5);
        // Verify shadow-receiving surface flags and non-chrome default surface class.
        let hull_sem = semantic_material_for_vehicle_batch(VehicleNodeRole::Static, false, false);
        assert_eq!(hull_sem.class, SurfaceClass::Default);
        assert_ne!(hull_sem.flags & SurfaceFlags::RECEIVES_SHADOW, 0);
        assert_ne!(hull_sem.flags & SurfaceFlags::CASTS_SHADOW, 0);
        let paint_sem = semantic_material_for_vehicle_batch(VehicleNodeRole::Static, false, true);
        assert_eq!(paint_sem.class, SurfaceClass::CarPaint);
        assert_ne!(paint_sem.flags & SurfaceFlags::RECEIVES_SHADOW, 0);
        let glass_sem =
            semantic_material_for_vehicle_batch(VehicleNodeRole::GlassExt, false, false);
        assert_ne!(glass_sem.flags & SurfaceFlags::RECEIVES_SHADOW, 0);
        assert_ne!(glass_sem.flags & SurfaceFlags::REFRACTIVE_GLASS, 0);
    }

    #[test]
    fn vehicle_3d_bank_gpu_load_render_and_leak_free_unload() {
        let _lock = crate::LIB_GPU_TEST_LOCK.lock().unwrap();
        let Ok(mut engine) = RenderEngine::new_offscreen(crate::types::RenderConfig {
            width: 64,
            height: 64,
            force_fallback_adapter: false,
            vsync: false,
            msaa_samples: 1,
            render_scale: 1.0,
            ..crate::types::RenderConfig::default()
        }) else {
            return; // Headless sandbox without GPU adapter skips GPU draw assertions.
        };

        // Build a minimal valid GLB with Hull + Wheel0 + Glass_Ext + ExteriorInterior.
        let mut bin = Vec::<u8>::new();
        let verts: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        for v in &verts {
            for f in v {
                bin.extend_from_slice(&f.to_le_bytes());
            }
        }
        let idx_off = bin.len();
        for i in [0u16, 1, 2] {
            bin.extend_from_slice(&i.to_le_bytes());
        }
        while !bin.len().is_multiple_of(4) {
            bin.push(0);
        }
        let json = format!(
            r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0,1,2,3]}}],"nodes":[{{"name":"Hull","mesh":0}},{{"name":"Wheel0","mesh":0,"translation":[-1.0,0.5,-2.0]}},{{"name":"Glass_Ext","mesh":0}},{{"name":"ExteriorInterior","mesh":0}}],"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1}}]}}],"accessors":[{{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},{{"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}}],"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":36}},{{"buffer":0,"byteOffset":{idx_off},"byteLength":6}}],"buffers":[{{"byteLength":{}}}]}}"#,
            bin.len()
        );
        let mut jb = json.into_bytes();
        while !jb.len().is_multiple_of(4) {
            jb.push(b' ');
        }
        let total = 12 + 8 + jb.len() + 8 + bin.len();
        let mut glb = Vec::with_capacity(total);
        glb.extend_from_slice(&0x4654_6C67_u32.to_le_bytes());
        glb.extend_from_slice(&2_u32.to_le_bytes());
        glb.extend_from_slice(&(total as u32).to_le_bytes());
        glb.extend_from_slice(&(jb.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x4E4F_534A_u32.to_le_bytes());
        glb.extend_from_slice(&jb);
        glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
        glb.extend_from_slice(&0x004E_4942_u32.to_le_bytes());
        glb.extend_from_slice(&bin);

        let vfs = MemoryVfs::new();
        vfs.create_dir_all("vehicles/test_truck").unwrap();
        vfs.write("vehicles/test_truck/exterior.glb", &glb).unwrap();

        let spec = Vehicle3dLoadSpec {
            id: "test_truck".to_owned(),
            model_path: "vehicles/test_truck/exterior.glb".to_owned(),
            scale: 1.0,
            offset: [0.0; 3],
            paint_material: "CabPaint".to_owned(),
        };
        let mut bank = Vehicle3dBank::new();
        assert!(bank.ensure_loaded(&mut engine, &vfs, &spec));
        assert!(bank.is_loaded("test_truck"));
        assert_eq!(bank.loaded_count(), 1);
        assert!(bank.has_exterior_interior("test_truck"));
        assert!(bank.total_texture_count() >= 1);

        // Partial multi-mod failure: a second missing mod must NOT report `is_loaded == true`.
        let bad_spec = Vehicle3dLoadSpec {
            id: "broken_truck".to_owned(),
            model_path: "vehicles/broken_truck/missing.glb".to_owned(),
            scale: 1.0,
            offset: [0.0; 3],
            paint_material: "CabPaint".to_owned(),
        };
        assert!(!bank.ensure_loaded(&mut engine, &vfs, &bad_spec));
        assert!(!bank.is_loaded("broken_truck"));
        assert!(bank.is_known("broken_truck"));
        assert!(bank.is_loaded("test_truck"));

        let state = Vehicle3dDrawState {
            pixel_viewport: PixelViewport::full(64, 64),
            logical_viewport: LogicalViewport::new(0.0, 0.0, 64.0, 64.0),
            classic_shading: true,
            global_ambient: [0.4, 0.4, 0.4, 1.0],
            light_count: 1,
            ..Vehicle3dDrawState::default()
        };
        engine.begin_shadow_cascade(0, &StageState::identity_matrix());
        let sh = bank
            .render_shadows(&mut engine, "test_truck", &state)
            .unwrap();
        engine.end_shadow_cascade();
        assert_eq!(sh, 2); // Hull + Wheel0 (skips Glass_Ext & ExteriorInterior!)

        let opq = bank
            .render_opaque(&mut engine, "test_truck", &state)
            .unwrap();
        let trn = bank
            .render_translucent(&mut engine, "test_truck", &state)
            .unwrap();
        assert_eq!(opq, 3); // Hull + Wheel0 + ExteriorInterior
        assert_eq!(trn, 1); // Glass_Ext
        engine.present().unwrap();

        bank.reload_all(&mut engine);
        assert!(!bank.is_loaded("test_truck"));
        assert_eq!(bank.loaded_count(), 0);
        assert_eq!(bank.total_texture_count(), 0);
    }
}
