use crate::engine::RenderEngine;
use crate::formats_upload::SceneAssetBank;
use crate::scene_submit::{
    FrameRenderParams, SceneSubmitStats, SceneSubmitter, map_scene_light,
    shadow_casters_to_visibility_frame,
};
use crate::types::{
    BlendFactor, CullMode, LightDesc, LightType, RenderError, TexAddress, Vertex3D,
};
use openkor_math::{Mat3x4, Plane, Vec3};
use openkor_scene::{
    BoundingSphere, ClusterId, DrawCompileOptions, GlareEmitterDesc, LayeredOverrides,
    MatrixApplyMode, NodeId, PortalViewState, SceneGraph, SceneLightDesc, SceneLightType,
    SceneOverrides, ScopedFogAmbient, ScopedLightInstance, VisibilityCamera,
    build_d3d_camera_matrices, collect_subtree_shadow_casters_with_overrides, collect_visible,
    collect_visible_interpolated_with_overrides, compile_fog_ambient,
    compile_scene_draws_with_lights, compile_scene_draws_with_overrides, compile_scene_light,
};
use openkor_vfs::Vfs;

use super::{build_named_material_draw_state, find_material_idx};

// ============================================================================
// VehicleVisuals
// ============================================================================

/// Semantic role of a vehicle-emitted Clustered Forward+ local light.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VehicleLightRole {
    /// Left forward headlight spotlight (`BeamShape`).
    HeadlightLeft,
    /// Right forward headlight spotlight (`BeamShape`).
    HeadlightRight,
    /// Rear brake light or night taillight spotlight.
    TailBrake,
    /// Rear reverse spotlight.
    Reverse,
    /// Police rotating roof beacon spotlight.
    Siren,
}

/// Clustered Forward+ vehicle local light paired with its semantic [`VehicleLightRole`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClusteredVehicleLight {
    pub role: VehicleLightRole,
    pub light: LightDesc,
}

/// Discovered `COMMON/TRUCKS.B3D` vehicle template (root + wheel/cab/light sub-nodes + local AABB).
#[derive(Debug, Clone)]
pub struct DiscoveredVehicleModel {
    pub name: String,
    pub root: NodeId,
    pub wheel_nodes: Vec<(NodeId, Mat3x4, bool)>,
    pub cab_node: Option<(NodeId, Mat3x4)>,
    pub headlight_switches: Vec<NodeId>,
    pub brake_switches: Vec<NodeId>,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
}

impl DiscoveredVehicleModel {
    /// Vertical lift (`-bounds_min.z`) needed so the lowest rendered tire/chassis vertex rests flush on `z = 0`.
    #[must_use]
    pub fn ground_clearance(&self) -> f32 {
        if self.bounds_min.z.is_finite() {
            -self.bounds_min.z
        } else {
            0.6
        }
    }
}

/// Per-instance vehicle pose & animation state (reusable for multi-truck Wave B `NativeWorldHost`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VehicleInstancePose {
    pub model_idx: usize,
    pub position: Vec3,
    pub yaw: f32,
    pub wheel_spin: f32,
    pub steer_angle: f32,
    pub cab_pitch: f32,
    pub cab_roll: f32,
    pub headlights_on: bool,
    pub brakes_on: bool,
}

impl Default for VehicleInstancePose {
    fn default() -> Self {
        Self {
            model_idx: 0,
            position: Vec3::ZERO,
            yaw: 0.0,
            wheel_spin: 0.0,
            steer_angle: 0.0,
            cab_pitch: 0.0,
            cab_roll: 0.0,
            headlights_on: true,
            brakes_on: false,
        }
    }
}

/// Exact retail local lamp geometry and damage state from `CarTypeRecord`
/// (`cam_lamp_vecs_1856[5..7]` and `tail_params_2404[0]`, `vehicle.cpp:1908-1959`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VehicleLampGeometry {
    pub headlight_left: Vec3,
    pub headlight_right: Vec3,
    pub headlight_size: f32,
    /// Retail `sync_flags_20920`: `0` = off, `1` = low beam, `2` = high beam.
    pub headlight_mode: i32,
    pub left_headlight_intact: bool,
    pub right_headlight_intact: bool,
    pub is_player: bool,
}

/// Resolved retail `COMMON/TRUCKS.B3D` per-car-type render nodes (`CarTypes_FindParts`,
/// `src/truck/vehicle.cpp:2704-2759`), cached once per `car_type` in `LiveWorldRenderer`.
#[derive(Debug, Clone, Default)]
pub struct VehicleCarParts {
    pub wheel_nodes: Vec<NodeId>,
    pub wheel_damage_switches: Vec<Option<NodeId>>,
    pub cab_node: Option<(NodeId, Mat3x4)>,
    /// Retail `headLight148` (`lamp`) & `headLight152` (`lamp1`) under `{prefix}FFaraL`.
    pub head_lights: [Option<NodeId>; 2],
    /// Retail `lampSwitch44`/`48` (`StopFaraKeyL`/`R`) and `lampSwitch60`/`64` (`BackFaraKeyL`/`R`).
    pub stop_l: Vec<NodeId>,
    pub stop_r: Vec<NodeId>,
    pub back_l: Vec<NodeId>,
    pub back_r: Vec<NodeId>,
    /// Retail `extraLamps156[0..4]` (`FGLKey`, `FGRKey`, `BGLKey`, `BGRKey`).
    pub extra_lamps: [Option<NodeId>; 4],
    /// Retail `HeadLightKey` / `SizeLightKey` master switches referenced by `refer_*` nodes.
    pub headlight_key: Option<NodeId>,
    pub sizelight_key: Option<NodeId>,
    /// Retail `switch252`/`256`/`260` (`GlowFLKey`, `GlowFRKey`, `TestKey`).
    pub glow_fl: Option<NodeId>,
    pub glow_fr: Option<NodeId>,
    pub test_key: Option<NodeId>,
    /// Retail `sirenSwitch1064` (`CopSirenKey`) & `sirenLamp1068` (`CopLightKey`).
    pub siren_switch: Option<NodeId>,
    pub siren_lamp: Option<NodeId>,
    /// Retail `beaconNodes1056[0..2]` (`{type_name}clRedSpace` / `{type_name}clBlueSpace`) + rest pos.
    pub beacon_nodes: [Option<(NodeId, Vec3)>; 2],
    /// Retail police rotating spotlight nodes (`cl1` red, `cl2` blue) inside `COMMON/TRUCKS.B3D`.
    pub beacon_lights: [Option<NodeId>; 2],
    /// Retail `g_cf6ef254`/`g_cf6ef258` (`CopGlowRed` / `CopGlowBlue`) pulsing beacon billboard nodes.
    pub cop_glow_red: Option<NodeId>,
    pub cop_glow_blue: Option<NodeId>,
    /// Retail `cm.pointPosA1076` (`{type_name}cgRedSpace1..3` & `{type_name}cgBlueSpace1..3`).
    pub cop_glow_red_pts: [Option<Vec3>; 3],
    pub cop_glow_blue_pts: [Option<Vec3>; 3],
    /// Retail `cargoSwitch1072` (`IconKey`), `switch264` (`SupportKey`), `extraSwitch1484` (`TextureMirrorKey`).
    pub cargo_switch: Option<NodeId>,
    pub support_switch: Option<NodeId>,
    pub extra_mirror_switch: Option<NodeId>,
}

/// Resolved 10 retail interior 3D cabin dashboard switches (`Dash_Setup`, `vehicle.cpp:528-543`).
#[derive(Debug, Clone, Copy, Default)]
pub struct CabDashboardParts {
    pub gear_key: Option<NodeId>,
    pub avto_key: Option<NodeId>,
    pub park_key: Option<NodeId>,
    pub fuel_lamp_key: Option<NodeId>,
    pub trailer_key: Option<NodeId>,
    pub kmeter_keys: [Option<NodeId>; 5],
}

/// Resolved retail chase-camera 3D mini-panel (`Cab_Setup`, `effects.cpp:5210-5235`).
#[derive(Debug, Clone, Copy)]
pub struct ChasePanelParts {
    pub panel_root: NodeId,
    pub panel_space: NodeId,
    pub tacho_space: Option<NodeId>,
    pub speed_space: Option<NodeId>,
    pub fuel_space: Option<NodeId>,
    pub switches: CabDashboardParts,
}

/// Resolves the 10 retail dashboard switch nodes (`GearKey`, `AvtoKey`, `ParkKey`, `FuelLampKey`,
/// `TrailerKey`, `KMeter0Key..KMeter4Key`) under `root`.
#[must_use]
pub fn resolve_cab_dashboard_parts(graph: &SceneGraph, root: NodeId) -> CabDashboardParts {
    CabDashboardParts {
        gear_key: graph.find_in_subtree(root, "GearKey"),
        avto_key: graph.find_in_subtree(root, "AvtoKey"),
        park_key: graph.find_in_subtree(root, "ParkKey"),
        fuel_lamp_key: graph.find_in_subtree(root, "FuelLampKey"),
        trailer_key: graph.find_in_subtree(root, "TrailerKey"),
        kmeter_keys: [
            graph.find_in_subtree(root, "KMeter0Key"),
            graph.find_in_subtree(root, "KMeter1Key"),
            graph.find_in_subtree(root, "KMeter2Key"),
            graph.find_in_subtree(root, "KMeter3Key"),
            graph.find_in_subtree(root, "KMeter4Key"),
        ],
    }
}

/// Resolves retail chase-view 3D mini-panel nodes (`Panel` / `PanelSpace`) from `CABINES.B3D`.
#[must_use]
pub fn resolve_chase_panel_parts(graph: &SceneGraph) -> Option<ChasePanelParts> {
    let panel_root = graph.find_by_name("Panel")?;
    let panel_space = graph.find_by_name("PanelSpace")?;
    Some(ChasePanelParts {
        panel_root,
        panel_space,
        tacho_space: graph.find_in_subtree(panel_root, "TachoSpace"),
        speed_space: graph.find_in_subtree(panel_root, "SpeedSpace"),
        fuel_space: graph.find_in_subtree(panel_root, "FuelArrowSpace"),
        switches: resolve_cab_dashboard_parts(graph, panel_root),
    })
}

/// Computes the 5 retail odometer drum digits (`Dash_Prepare`, `vehicle.cpp:1099-1107`):
/// `od[0]` = 100,000s down to `od[4]` = 10s (applied in reverse to `KMeter4Key..KMeter0Key`).
#[must_use]
pub fn compute_odometer_digits(odo_km: f32, metric_kmh: bool) -> [i32; 5] {
    let scale = if metric_kmh {
        1.0_f64
    } else {
        0.606_808_005_477_174_6_f64
    };
    let n = (f64::from(odo_km.max(0.0)) * scale) as i32;
    let d0 = (n / 100_000).clamp(0, 9);
    let r0 = n - d0 * 100_000;
    let d1 = (r0 / 10_000).clamp(0, 9);
    let r1 = r0 - d1 * 10_000;
    let d2 = (r1 / 1_000).clamp(0, 9);
    let r2 = r1 - d2 * 1_000;
    let d3 = (r2 / 100).clamp(0, 9);
    let r3 = r2 - d3 * 100;
    let d4 = (r3 / 10).clamp(0, 9);
    [d0, d1, d2, d3, d4]
}

/// Computes retail `PanelSpace` camera-space placement offset .
#[must_use]
pub fn compute_chase_panel_local_offset(vw: u32, vh: u32) -> Vec3 {
    let w = vw.max(1) as f64;
    let h = vh.max(1) as f64;
    let a = (h * 1.1 / w) as f32;
    let mut t = Vec3::new(-1.1, 0.0, -1.1 * a);
    if vw < 640 {
        let sc = ((w * 0.001_562_5) as f32).max(0.66);
        t *= sc;
        t.y = (sc - 1.0) * 1.5;
    }
    t
}

/// Live simulated world-vehicle render descriptor (`Car_Draw` parity for `NativeWorldHost`).
///
/// Unlike [`VehicleInstancePose`] (showcase viewer), `visual_world_mat` is the full 3D visual
/// model transform (`body.item.mat692.mul_mat(&body.item.mat500)`), and `wheel_mats` are complete
/// body-local matrices overwritten directly onto `wheel_nodes` (not multiplied by rest frames).
#[derive(Debug, Clone, Copy)]
pub struct WorldVehicleRenderDesc<'a> {
    pub body_node: NodeId,
    pub model_idx: Option<usize>,
    /// Retail `SceInstanceNode::v84` / `ds.sub_model` paint-variant step (`Material_Select` `par_idx`
    /// chain: e.g. ZIL `0`=black, `1`=blue, `2`=red, `3`=silver).
    pub sub_model: i32,
    pub visual_world_mat: Mat3x4,
    pub wheel_nodes: &'a [NodeId],
    pub wheel_mats: &'a [Mat3x4],
    pub wheel_count: usize,
    pub cab_node: Option<(NodeId, Mat3x4)>,
    pub rock_x: f32,
    pub rock_y: f32,
    pub headlights_on: bool,
    pub brakes_on: bool,
    pub is_copter: bool,
    pub draw_shadow: bool,
    /// Optional explicit local-space Z plane for the ground shadow quad (showcase fallback).
    pub shadow_z_local: Option<f32>,
    /// Optional world-space ground plane `(point, normal)` onto which the vehicle's horizontal
    /// footprint is projected (keeps shadows flat on asphalt even when rolled over or airborne).
    pub shadow_ground_plane: Option<(Vec3, Vec3)>,
    /// Per-draw switch overrides `(switch_node, target_slot)` for retail light & damage switches;
    /// every entry is unconditionally restored after submission.
    pub switch_overrides: &'a [(NodeId, i32)],
    /// Per-draw node hidden-flag overrides `(node, hidden)` (e.g. `lamp`/`lamp1` headlight nodes);
    /// every entry is unconditionally restored after submission.
    pub hidden_overrides: &'a [(NodeId, bool)],
    /// Per-draw local-matrix overrides `(node, mat)` (e.g. rotating police beacons);
    /// every entry is unconditionally restored after submission.
    pub matrix_overrides: &'a [(NodeId, Mat3x4)],
    /// Optional prebuilt conforming ground shadow triangles (`TriangleList`, `effect_Shadow`).
    pub shadow_mesh_verts: Option<&'a [Vertex3D]>,
}

/// Pre-compiled world vehicle frame (`VisibilityFrame` + `CompiledSceneFrame` + deferred
/// ground-shadow decal vertices) compiled once per frame for reuse across Pass 3 Prepass,
/// Pass 5 Opaque, and Pass 7 `PostSsr1x` translucent/shadow submission.
pub struct CompiledWorldVehicle {
    pub vis: openkor_scene::VisibilityFrame,
    pub frame: openkor_scene::CompiledSceneFrame,
    /// Optional prebuilt ground-shadow `TriangleList` (`effect_Shadow`, submitted in Pass 7).
    pub shadow_verts: Option<Vec<Vertex3D>>,
}

/// Pure-Rust `COMMON/TRUCKS.B3D` vehicle model catalog and per-instance presenter.
#[derive(Debug, Clone, Default)]
pub struct VehicleVisuals {
    pub trucks_cluster: Option<ClusterId>,
    pub models: Vec<DiscoveredVehicleModel>,
}

impl VehicleVisuals {
    /// Scans `graph` for retail `*BoothSpace` nodes in `trucks_cluster` and resolves each
    /// vehicle's `<Prefix>` root, wheel spaces, cab space, and headlight/brake switches.
    #[must_use]
    pub fn discover(graph: &SceneGraph, trucks_cluster: ClusterId) -> Self {
        let mut prefixes: Vec<String> = Vec::new();
        for node in graph.nodes() {
            if !node.alive || node.cluster != trucks_cluster {
                continue;
            }
            if let Some(prefix) = node.name.strip_suffix("BoothSpace")
                && !prefix.is_empty()
                && !prefixes.iter().any(|p| p == prefix)
            {
                prefixes.push(prefix.to_string());
            }
        }
        prefixes.sort();

        let mut models = Vec::new();
        for prefix in prefixes {
            let Some(root) = graph.find_by_name(&prefix) else {
                continue;
            };
            let mut wheel_nodes = Vec::new();
            for i in 0..8usize {
                for pat in [
                    format!("{prefix}Wheel{i}Space"),
                    format!("{prefix}AddWheel{i}Space"),
                ] {
                    if let Some(wid) = graph.find_by_name(&pat)
                        && let Some(rest) = graph.node_local_matrix(wid)
                    {
                        let is_front = i < 2;
                        wheel_nodes.push((wid, rest, is_front));
                    }
                }
            }
            let cab_node = graph
                .find_by_name(&format!("{prefix}BoothSpace"))
                .and_then(|cid| graph.node_local_matrix(cid).map(|rest| (cid, rest)));

            let mut headlight_switches = Vec::new();
            if let Some(id) = graph.find_by_name("HeadLightKey") {
                headlight_switches.push(id);
            }
            if let Some(id) = graph.find_by_name("SizeLightKey") {
                headlight_switches.push(id);
            }
            let mut brake_switches = Vec::new();
            for group_pat in [
                format!("{prefix}BFaraL"),
                format!("{prefix}BFaraR"),
                format!("{prefix}BackLights"),
            ] {
                if let Some(gid) = graph.find_by_name(&group_pat) {
                    for sw_name in [
                        "StopFaraKeyL",
                        "StopFaraKeyR",
                        "BackFaraKeyL",
                        "BackFaraKeyR",
                    ] {
                        if let Some(sid) = graph.find_in_subtree(gid, sw_name)
                            && !brake_switches.contains(&sid)
                        {
                            brake_switches.push(sid);
                        }
                    }
                }
            }

            let (bounds_min, bounds_max) = compute_subtree_local_aabb(graph, root);
            models.push(DiscoveredVehicleModel {
                name: prefix,
                root,
                wheel_nodes,
                cab_node,
                headlight_switches,
                brake_switches,
                bounds_min,
                bounds_max,
            });
        }

        Self {
            trucks_cluster: Some(trucks_cluster),
            models,
        }
    }

    /// Returns the ground-clearance height (`-bounds_min.z`) for `model_idx`.
    #[must_use]
    pub fn ground_clearance(&self, model_idx: usize) -> f32 {
        self.models
            .get(model_idx)
            .map_or(0.6, DiscoveredVehicleModel::ground_clearance)
    }

    /// Resolves a discovered model index by its `TRUCKS.B3D` root [`NodeId`].
    #[must_use]
    pub fn find_model_index_by_root(&self, root: NodeId) -> Option<usize> {
        self.models.iter().position(|m| m.root == root)
    }

    /// Resolves a discovered model index by case-insensitive `TRUCKS.B3D` root name.
    #[must_use]
    pub fn find_model_index_by_name(&self, name: &str) -> Option<usize> {
        self.models
            .iter()
            .position(|m| m.name.eq_ignore_ascii_case(name))
    }

    /// Resolves sequential wheel-space nodes (`{prefix}Wheel{j}Space` followed by
    /// `{prefix}AddWheel{j}Space`) matching `NativeWorldHost::load_car_models_from_scene`
    /// (`vehicle.cpp:2558-2593`) so `wheel_mats_9652[j]` maps 1-to-1 even when `name_698166 != type_name`.
    #[must_use]
    pub fn resolve_wheel_nodes(graph: &SceneGraph, wheel_prefix: &str) -> Vec<NodeId> {
        let mut out = Vec::new();
        let mut wheel_count = 0usize;
        let mut total_wheels = 0usize;
        for j in 0..8usize {
            let primary = format!("{wheel_prefix}Wheel{j}Space");
            if total_wheels == wheel_count
                && let Some(wnid) = graph.find_by_name(&primary)
                && graph.node_local_matrix(wnid).is_some()
            {
                out.push(wnid);
                wheel_count += 1;
                total_wheels += 1;
                continue;
            }
            let spare = format!("{wheel_prefix}AddWheel{j}Space");
            let Some(snid) = graph.find_by_name(&spare) else {
                break;
            };
            if graph.node_local_matrix(snid).is_none() {
                break;
            }
            out.push(snid);
            total_wheels += 1;
        }
        out
    }

    /// Resolves all retail `CarTypes_FindParts` (`src/truck/vehicle.cpp:2704-2759`) render nodes
    /// (wheel spaces, wheel damage switches, cab space, headlight lamps, brake/reverse switches,
    /// marker/extra lamps, and test/glow switches) for one car type.
    #[must_use]
    pub fn resolve_car_parts(
        graph: &SceneGraph,
        type_name: &str,
        wheel_prefix: &str,
        body_node: NodeId,
    ) -> VehicleCarParts {
        let wheel_nodes = Self::resolve_wheel_nodes(graph, wheel_prefix);
        let wheel_damage_switches = (0..8usize)
            .map(|j| graph.find_by_name(&format!("DamageWheel{j}Key")))
            .collect();
        let cab_node = graph
            .find_by_name(&format!("{type_name}BoothSpace"))
            .or_else(|| graph.find_by_name(&format!("{wheel_prefix}BoothSpace")))
            .and_then(|cid| graph.node_local_matrix(cid).map(|rest| (cid, rest)));

        let ffara_l = graph.find_by_name(&format!("{wheel_prefix}FFaraL"));
        let head_lights = [
            ffara_l.and_then(|p| graph.find_in_subtree(p, "lamp")),
            ffara_l.and_then(|p| graph.find_in_subtree(p, "lamp1")),
        ];

        let mut stop_l = Vec::new();
        let mut stop_r = Vec::new();
        let mut back_l = Vec::new();
        let mut back_r = Vec::new();
        let push_unique = |dst: &mut Vec<NodeId>, id: Option<NodeId>| {
            if let Some(nid) = id
                && !dst.contains(&nid)
            {
                dst.push(nid);
            }
        };
        if let Some(bl) = graph.find_by_name(&format!("{wheel_prefix}BFaraL")) {
            push_unique(&mut stop_l, graph.find_in_subtree(bl, "StopFaraKeyL"));
            push_unique(&mut back_l, graph.find_in_subtree(bl, "BackFaraKeyL"));
        }
        if let Some(br) = graph.find_by_name(&format!("{wheel_prefix}BFaraR")) {
            push_unique(&mut stop_r, graph.find_in_subtree(br, "StopFaraKeyR"));
            push_unique(&mut back_r, graph.find_in_subtree(br, "BackFaraKeyR"));
        }
        for fallback_root in [
            graph.find_by_name(&format!("{wheel_prefix}BackLights")),
            graph.find_by_name(&format!("{type_name}BackLights")),
            Some(body_node),
        ]
        .into_iter()
        .flatten()
        {
            if stop_l.is_empty() {
                push_unique(
                    &mut stop_l,
                    graph.find_in_subtree(fallback_root, "StopFaraKeyL"),
                );
            }
            if stop_r.is_empty() {
                push_unique(
                    &mut stop_r,
                    graph.find_in_subtree(fallback_root, "StopFaraKeyR"),
                );
            }
            if back_l.is_empty() {
                push_unique(
                    &mut back_l,
                    graph.find_in_subtree(fallback_root, "BackFaraKeyL"),
                );
            }
            if back_r.is_empty() {
                push_unique(
                    &mut back_r,
                    graph.find_in_subtree(fallback_root, "BackFaraKeyR"),
                );
            }
        }
        // Global master fallbacks for models referencing `refer_StopFaraKeyL/R` or `refer_BackFaraKeyL/R`.
        if stop_l.is_empty() {
            push_unique(&mut stop_l, graph.find_by_name("StopFaraKeyL"));
        }
        if stop_r.is_empty() {
            push_unique(&mut stop_r, graph.find_by_name("StopFaraKeyR"));
        }
        if back_l.is_empty() {
            push_unique(&mut back_l, graph.find_by_name("BackFaraKeyL"));
        }
        if back_r.is_empty() {
            push_unique(&mut back_r, graph.find_by_name("BackFaraKeyR"));
        }

        let extra_lamps = [
            graph.find_by_name("FGLKey"),
            graph.find_by_name("FGRKey"),
            graph.find_by_name("BGLKey"),
            graph.find_by_name("BGRKey"),
        ];

        let find_beacon = |suffix: &str| -> Option<(NodeId, Vec3)> {
            let nid = graph
                .find_by_name(&format!("{type_name}{suffix}"))
                .or_else(|| graph.find_by_name(&format!("{wheel_prefix}{suffix}")))
                .or_else(|| graph.find_in_subtree(body_node, suffix))?;
            let m = graph.node_local_matrix(nid)?;
            Some((nid, Vec3::new(m.m[9], m.m[10], m.m[11])))
        };
        let find_space_pos = |suffix: &str| -> Option<Vec3> {
            let nid = graph
                .find_by_name(&format!("{type_name}{suffix}"))
                .or_else(|| graph.find_by_name(&format!("{wheel_prefix}{suffix}")))
                .or_else(|| graph.find_in_subtree(body_node, suffix))?;
            let m = graph.node_local_matrix(nid)?;
            Some(Vec3::new(m.m[9], m.m[10], m.m[11]))
        };
        let siren_switch = graph.find_in_subtree(body_node, "CopSirenKey");
        let beacon_lights = if siren_switch.is_some() {
            [graph.find_by_name("cl1"), graph.find_by_name("cl2")]
        } else {
            [None, None]
        };

        VehicleCarParts {
            wheel_nodes,
            wheel_damage_switches,
            cab_node,
            head_lights,
            stop_l,
            stop_r,
            back_l,
            back_r,
            extra_lamps,
            headlight_key: graph.find_by_name("HeadLightKey"),
            sizelight_key: graph.find_by_name("SizeLightKey"),
            glow_fl: graph.find_in_subtree(body_node, "GlowFLKey"),
            glow_fr: graph.find_in_subtree(body_node, "GlowFRKey"),
            test_key: graph.find_in_subtree(body_node, "TestKey"),
            siren_switch,
            siren_lamp: graph.find_in_subtree(body_node, "CopLightKey"),
            beacon_nodes: [find_beacon("clRedSpace"), find_beacon("clBlueSpace")],
            beacon_lights,
            cop_glow_red: siren_switch.and_then(|_| graph.find_by_name("CopGlowRed")),
            cop_glow_blue: siren_switch.and_then(|_| graph.find_by_name("CopGlowBlue")),
            cop_glow_red_pts: [
                find_space_pos("cgRedSpace1"),
                find_space_pos("cgRedSpace2"),
                find_space_pos("cgRedSpace3"),
            ],
            cop_glow_blue_pts: [
                find_space_pos("cgBlueSpace1"),
                find_space_pos("cgBlueSpace2"),
                find_space_pos("cgBlueSpace3"),
            ],
            cargo_switch: graph
                .find_in_subtree(body_node, "IconKey")
                .or_else(|| graph.find_by_name("IconKey")),
            support_switch: graph.find_in_subtree(body_node, "SupportKey"),
            extra_mirror_switch: graph.find_in_subtree(body_node, "TextureMirrorKey"),
        }
    }

    /// Synthesizes retail `Fx_CarShadows` (`src/truck/effects.cpp:6915-7059`) overhead downward
    /// headlight road spotlights from a full 3D visual world `Mat3x4`:
    /// - Mode `1` (low beam): `1` spotlight `20 m` ahead (`a = 22.5`), `30 m` above the road
    ///   pointing straight down (`-nrm`) so flat asphalt receives full `dot(N, L) ≈ 1.0` pooling.
    /// - Mode `2` (high beam): `2` spotlights (`a = 30.0`) at `20 m` and `20 + 45 = 65 m` ahead.
    ///
    /// Returns empty when headlights are off or both lenses are broken; dims by `0.65×` if one
    /// lens is broken.
    #[must_use]
    pub fn build_world_headlights(
        &self,
        visual_world_mat: &Mat3x4,
        headlights_on: bool,
        lamps: Option<VehicleLampGeometry>,
        ground_plane: Option<(Vec3, Vec3)>,
    ) -> Vec<SceneLightDesc> {
        let mode = lamps.map_or(i32::from(headlights_on), |l| l.headlight_mode);
        if !headlights_on || mode <= 0 {
            return Vec::new();
        }
        let intact_scale = match lamps {
            Some(l) if !l.left_headlight_intact && !l.right_headlight_intact => return Vec::new(),
            Some(l) if l.left_headlight_intact != l.right_headlight_intact => 0.65_f32,
            _ => 1.0_f32,
        };
        let is_high = mode >= 2;
        let is_player = lamps.is_some_and(|l| l.is_player);
        let car_pos = Vec3::new(
            visual_world_mat.m[9],
            visual_world_mat.m[10],
            visual_world_mat.m[11],
        );
        let world_fwd = Vec3::new(
            visual_world_mat.m[3],
            visual_world_mat.m[4],
            visual_world_mat.m[5],
        );
        let fwd = if world_fwd.length_sq() > 1e-4 {
            world_fwd.normalized()
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let (gp, gn) = match ground_plane {
            Some((p, n)) if n.length_sq() > 1e-4 && n.z > 0.25 => (p, n.normalized()),
            _ => (car_pos, Vec3::new(0.0, 0.0, 1.0)),
        };
        let inv_nz = 1.0 / gn.z.max(0.25);

        // Retail `Fx_CarShadows` (`effects.cpp:6962-7004`):
        // `a = 22.5` (low) / `30.0` (high), `ang = 2 * atan(a / 60)`, `phi = 2 * atan(a * 0.05)`,
        // `radius = 30 * tan(phi / 2)`, height `30 m` above `hit`, `atten = [1, 0, 1/900]`.
        let a = if is_high { 30.0_f32 } else { 22.5_f32 };
        let theta = 2.0 * (a / 60.0_f32).atan();
        let phi = 2.0 * (a * 0.05_f32).atan();
        let radius = 30.0 * (phi * 0.5_f32).tan();
        let count = if is_high { 2usize } else { 1usize };
        let base_priority = if is_player { 150 } else { 140 };
        let range = if is_high { 120.0 } else { 95.0 };
        let diffuse = [
            1.85 * intact_scale,
            1.78 * intact_scale,
            1.58 * intact_scale,
            1.0,
        ];

        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let dist_ahead = 20.0 + (i as f32) * radius;
            let probe = car_pos + fwd * dist_ahead;
            let raw_z = gp.z - (gn.x * (probe.x - gp.x) + gn.y * (probe.y - gp.y)) * inv_nz;
            let hit_z = raw_z.clamp(probe.z - 8.0, probe.z + 8.0);
            let hit = Vec3::new(probe.x, probe.y, hit_z);
            out.push(SceneLightDesc {
                light_type: SceneLightType::Spot,
                diffuse,
                specular: diffuse,
                ambient: [0.0, 0.0, 0.0, 1.0],
                position: hit + gn * 30.0,
                direction: -gn,
                range,
                falloff: 1.0,
                attenuation: [1.0, 0.0, 1.0 / 900.0],
                theta,
                phi,
                fader_priority: base_priority - (i as i32) * 10,
            });
        }
        out
    }

    /// Synthesizes Phase 3 Clustered Forward+ vehicle local lights (`ClusteredVehicleLight`):
    /// - Dual socket-origin forward `BeamShape` headlights (`+0.15 m` forward offset,
    ///   `grazing_lift = 0.55`, low/high pitch & range, single-broken-lamp asymmetry).
    /// - Rear crimson brake lights (`10 m`), subtle night taillights (`4.5 m`), and cool-white
    ///   reverse lights (`14 m`) with `grazing_lift = 0.25`.
    /// - Rotating police roof beacon spotlights (`grazing_lift = 0.28`) when `siren_active`.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn build_world_vehicle_lights_clustered(
        &self,
        graph: &SceneGraph,
        parts: Option<&VehicleCarParts>,
        model_idx: Option<usize>,
        visual_world_mat: &Mat3x4,
        headlights_on: bool,
        lamps: Option<VehicleLampGeometry>,
        stop_lamp_locals: &[Vec3],
        rev_lamp_locals: &[Vec3],
        brakes_on: bool,
        taillights_on: bool,
        reversing: bool,
        siren_active: bool,
        beacon_angle: f32,
    ) -> Vec<ClusteredVehicleLight> {
        let mut out = Vec::with_capacity(8);
        let fwd_raw = Vec3::new(
            visual_world_mat.m[3],
            visual_world_mat.m[4],
            visual_world_mat.m[5],
        );
        let fwd = if fwd_raw.length_sq() > 1e-4 {
            fwd_raw.normalized()
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        };
        let up_raw = Vec3::new(
            visual_world_mat.m[6],
            visual_world_mat.m[7],
            visual_world_mat.m[8],
        );
        let up = if up_raw.length_sq() > 1e-4 {
            up_raw.normalized()
        } else {
            Vec3::new(0.0, 0.0, 1.0)
        };

        // 1. Forward dual socket-origin headlights (`BeamShape` grazing_lift = 0.55).
        let mode = lamps.map_or(i32::from(headlights_on), |l| l.headlight_mode);
        if headlights_on && mode > 0 {
            let mut origins: [(VehicleLightRole, Vec3); 2] = [
                (VehicleLightRole::HeadlightLeft, Vec3::ZERO),
                (VehicleLightRole::HeadlightRight, Vec3::ZERO),
            ];
            let mut origin_count = 0usize;
            if let Some(l) = lamps {
                if l.left_headlight_intact && l.headlight_left.length_sq() > 1e-4 {
                    origins[origin_count] = (
                        VehicleLightRole::HeadlightLeft,
                        l.headlight_left.transform_point(visual_world_mat),
                    );
                    origin_count += 1;
                }
                if l.right_headlight_intact && l.headlight_right.length_sq() > 1e-4 {
                    origins[origin_count] = (
                        VehicleLightRole::HeadlightRight,
                        l.headlight_right.transform_point(visual_world_mat),
                    );
                    origin_count += 1;
                }
            } else {
                let (fwd_y, half_x, lamp_z) = model_idx
                    .map(|i| self.headlight_local_offsets(i))
                    .unwrap_or((3.15, 0.9, 0.8));
                origins[0] = (
                    VehicleLightRole::HeadlightLeft,
                    Vec3::new(-half_x, fwd_y, lamp_z).transform_point(visual_world_mat),
                );
                origins[1] = (
                    VehicleLightRole::HeadlightRight,
                    Vec3::new(half_x, fwd_y, lamp_z).transform_point(visual_world_mat),
                );
                origin_count = 2;
            }

            let is_high = mode >= 2;
            let pitch_drop = if is_high { 0.025_f32 } else { 0.06_f32 };
            let beam_dir = (fwd - up * pitch_drop).normalized();
            let (range, theta, phi, falloff, atten, diffuse) = if is_high {
                (
                    145.0_f32,
                    14.0_f32.to_radians(),
                    76.0_f32.to_radians(),
                    2.4_f32,
                    [1.0_f32, 0.018, 0.0004],
                    [1.75_f32, 1.68, 1.50, 1.0],
                )
            } else {
                (
                    75.0_f32,
                    16.0_f32.to_radians(),
                    86.0_f32.to_radians(),
                    2.2_f32,
                    [1.0_f32, 0.032, 0.0010],
                    [1.45_f32, 1.38, 1.22, 1.0],
                )
            };
            for &(role, origin) in &origins[..origin_count] {
                let p = origin + fwd * 0.15;
                out.push(ClusteredVehicleLight {
                    role,
                    light: LightDesc {
                        kind: LightType::Spot,
                        position: [p.x, p.y, p.z],
                        direction: [beam_dir.x, beam_dir.y, beam_dir.z],
                        diffuse,
                        ambient: [0.0, 0.0, 0.0, 1.0],
                        attenuation: atten,
                        range,
                        falloff,
                        theta,
                        phi,
                        grazing_lift: 0.55,
                        shadow_slot: -1,
                        shadow_strength: 0.0,
                    },
                });
            }
        }

        // 2. Rear brake lights (10 m) or subtle night taillights (4.5 m).
        let back_dir = (-fwd - up * 0.12).normalized();
        if (brakes_on || taillights_on) && !stop_lamp_locals.is_empty() {
            let (range, atten, diffuse) = if brakes_on {
                (10.0_f32, [1.0_f32, 0.25, 0.06], [1.25_f32, 0.14, 0.08, 1.0])
            } else {
                (4.5_f32, [1.0_f32, 0.55, 0.22], [0.65_f32, 0.06, 0.04, 1.0])
            };
            for &local_pos in stop_lamp_locals {
                let p = local_pos.transform_point(visual_world_mat) - fwd * 0.10;
                out.push(ClusteredVehicleLight {
                    role: VehicleLightRole::TailBrake,
                    light: LightDesc {
                        kind: LightType::Spot,
                        position: [p.x, p.y, p.z],
                        direction: [back_dir.x, back_dir.y, back_dir.z],
                        diffuse,
                        ambient: [0.0, 0.0, 0.0, 1.0],
                        attenuation: atten,
                        range,
                        falloff: 1.0,
                        theta: 70.0_f32.to_radians(),
                        phi: 130.0_f32.to_radians(),
                        grazing_lift: 0.25,
                        shadow_slot: -1,
                        shadow_strength: 0.0,
                    },
                });
            }
        }

        // 3. Rear reverse lights (14 m cool-white).
        if reversing && !rev_lamp_locals.is_empty() {
            for &local_pos in rev_lamp_locals {
                let p = local_pos.transform_point(visual_world_mat) - fwd * 0.10;
                out.push(ClusteredVehicleLight {
                    role: VehicleLightRole::Reverse,
                    light: LightDesc {
                        kind: LightType::Spot,
                        position: [p.x, p.y, p.z],
                        direction: [back_dir.x, back_dir.y, back_dir.z],
                        diffuse: [1.15, 1.15, 1.08, 1.0],
                        ambient: [0.0, 0.0, 0.0, 1.0],
                        attenuation: [1.0, 0.18, 0.03],
                        range: 14.0,
                        falloff: 1.0,
                        theta: 55.0_f32.to_radians(),
                        phi: 115.0_f32.to_radians(),
                        grazing_lift: 0.25,
                        shadow_slot: -1,
                        shadow_strength: 0.0,
                    },
                });
            }
        }

        // 4. Police rotating roof beacon spotlights tagged with `grazing_lift = 0.28`.
        if siren_active && let Some(car_parts) = parts {
            for s in
                self.build_police_siren_spotlights(graph, car_parts, visual_world_mat, beacon_angle)
            {
                let mut l = map_scene_light(&s);
                l.grazing_lift = 0.28;
                if l.range <= 0.0 {
                    l.range = 32.0;
                }
                out.push(ClusteredVehicleLight {
                    role: VehicleLightRole::Siren,
                    light: l,
                });
            }
        }

        out
    }

    /// Synthesizes left & right headlight [`GlareEmitterDesc`] flares from a full 3D visual world
    /// `Mat3x4`, using exact retail `CarTypeRecord` lamp positions and flare sizes when available.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn build_world_headlight_glares(
        &self,
        graph: &SceneGraph,
        fallback_cluster: ClusterId,
        model_idx: Option<usize>,
        visual_world_mat: &Mat3x4,
        headlights_on: bool,
        lamps: Option<VehicleLampGeometry>,
        camera_world_pos: Option<Vec3>,
        frame_time: f64,
    ) -> Vec<GlareEmitterDesc> {
        let mode = lamps.map_or(i32::from(headlights_on), |l| l.headlight_mode);
        if !headlights_on || mode <= 0 {
            return Vec::new();
        }
        let pos = Vec3::new(
            visual_world_mat.m[9],
            visual_world_mat.m[10],
            visual_world_mat.m[11],
        );
        let fwd = Vec3::new(
            visual_world_mat.m[3],
            visual_world_mat.m[4],
            visual_world_mat.m[5],
        )
        .normalized();
        if let Some(cam_pos) = camera_world_pos {
            let to_cam = (cam_pos - pos).normalized();
            if f64::from(to_cam.x) * f64::from(fwd.x)
                + f64::from(to_cam.y) * f64::from(fwd.y)
                + f64::from(to_cam.z) * f64::from(fwd.z)
                < 0.15
            {
                return Vec::new();
            }
        }
        let resolved = self
            .trucks_cluster
            .and_then(|tc| {
                find_material_idx(graph, tc, "mat_lg_head")
                    .or_else(|| find_material_idx(graph, tc, "common_SizeLight"))
                    .map(|idx| (tc, idx))
            })
            .or_else(|| {
                find_material_idx(graph, fallback_cluster, "glare")
                    .or_else(|| find_material_idx(graph, fallback_cluster, "flare"))
                    .map(|idx| (fallback_cluster, idx))
            });
        let Some((mat_cluster, mat_idx)) = resolved else {
            return Vec::new();
        };

        let mut origins: Vec<Vec3> = Vec::with_capacity(2);
        let base_size = if let Some(l) = lamps {
            if l.left_headlight_intact {
                origins.push(l.headlight_left.transform_point(visual_world_mat));
            }
            if l.right_headlight_intact {
                origins.push(l.headlight_right.transform_point(visual_world_mat));
            }
            if l.headlight_size.is_finite() && l.headlight_size > 0.05 {
                l.headlight_size.clamp(0.12, 0.55)
            } else {
                0.28
            }
        } else {
            let (fwd_y, half_x, lamp_z) = model_idx
                .map(|i| self.headlight_local_offsets(i))
                .unwrap_or((3.15, 0.9, 0.8));
            for side in [-half_x, half_x] {
                origins.push(Vec3::new(side, fwd_y, lamp_z).transform_point(visual_world_mat));
            }
            0.30
        };
        let high_boost = if mode >= 2 { 1.25 } else { 1.0 };
        let size_near = base_size * high_boost;
        let size_far = (base_size * 2.1 * high_boost).clamp(0.45, 0.95);
        let beam_size_near = base_size * 0.85 * high_boost;
        let beam_size_far = (base_size * 1.65 * high_boost).clamp(0.35, 0.85);

        let mut out = Vec::with_capacity(origins.len() * 2);
        for origin in origins {
            // Layer 2a (`Fx_GlareDraw` `kind = 0`): swirling headlight star flare.
            out.push(GlareEmitterDesc {
                kind: 0,
                cluster: mat_cluster,
                material_idx: mat_idx,
                view_idx: 0,
                fog_idx: 0,
                mirror_parity: false,
                eval_pos: origin,
                anchor_pos: origin,
                sphere: BoundingSphere::new(origin, size_far.max(0.8)),
                spin_phase: (frame_time * 0.5) as f32,
                spin_rate: 0.5,
                dist_sq_far: 9000.0,
                dist_sq_near: 16.0,
                size_far,
                size_near,
                offset_near: 0.14,
                offset_far: 0.24,
            });
            // Layer 2b (`Fx_GlareDraw` `kind = 1`): camera-angle skewed vertical glare beam.
            out.push(GlareEmitterDesc {
                kind: 1,
                cluster: mat_cluster,
                material_idx: mat_idx,
                view_idx: 0,
                fog_idx: 0,
                mirror_parity: false,
                eval_pos: origin,
                anchor_pos: origin,
                sphere: BoundingSphere::new(origin, beam_size_far.max(0.8)),
                spin_phase: (frame_time * 0.5) as f32,
                spin_rate: 0.5,
                dist_sq_far: 9000.0,
                dist_sq_near: 16.0,
                size_far: beam_size_far,
                size_near: beam_size_near,
                offset_near: 0.14,
                offset_far: 0.24,
            });
        }
        out
    }

    /// Synthesizes retail rear brake/tail/reverse, police siren, and helicopter spotlight glares
    /// (`Car_LampShadows`, `vehicle.cpp:1853-1985`) into [`GlareEmitterDesc`] items for
    /// `compile_scene_draws_with_lights`.
    #[must_use]
    pub fn build_world_rear_and_siren_glares(
        &self,
        graph: &SceneGraph,
        fallback_cluster: ClusterId,
        visual_world_mat: &Mat3x4,
        lamp_positions: &[(Vec3, Vec3, f32, bool)],
        camera_world_pos: Option<Vec3>,
        frame_time: f64,
    ) -> Vec<GlareEmitterDesc> {
        if lamp_positions.is_empty() {
            return Vec::new();
        }
        let red_mat = self
            .trucks_cluster
            .and_then(|tc| {
                find_material_idx(graph, tc, "mat_lg_stop")
                    .or_else(|| find_material_idx(graph, tc, "common_SizeLight"))
                    .or_else(|| find_material_idx(graph, tc, "mat_lg_head"))
                    .map(|idx| (tc, idx))
            })
            .or_else(|| {
                find_material_idx(graph, fallback_cluster, "glare")
                    .or_else(|| find_material_idx(graph, fallback_cluster, "flare"))
                    .map(|idx| (fallback_cluster, idx))
            });
        let white_mat = self
            .trucks_cluster
            .and_then(|tc| {
                find_material_idx(graph, tc, "mat_lg_rvrs")
                    .or_else(|| find_material_idx(graph, tc, "mat_lg_head"))
                    .or_else(|| find_material_idx(graph, tc, "common_SizeLight"))
                    .map(|idx| (tc, idx))
            })
            .or(red_mat);
        let mut out = Vec::with_capacity(lamp_positions.len());
        for &(local_pos, local_dir, base_size, is_white) in lamp_positions {
            let Some((mat_cluster, mat_idx)) = (if is_white { white_mat } else { red_mat }) else {
                continue;
            };
            let origin = local_pos.transform_point(visual_world_mat);
            let dir = local_dir.transform_dir(visual_world_mat);
            if let Some(cam_pos) = camera_world_pos
                && dir.length_sq() > 1e-4
            {
                let to_cam = (cam_pos - origin).normalized();
                if to_cam.dot(dir.normalized()) < 0.05 {
                    continue;
                }
            }
            let sz = base_size.clamp(0.10, 0.70);
            out.push(GlareEmitterDesc {
                kind: 0,
                cluster: mat_cluster,
                material_idx: mat_idx,
                view_idx: 0,
                fog_idx: 0,
                mirror_parity: false,
                eval_pos: origin,
                anchor_pos: origin,
                sphere: BoundingSphere::new(origin, (sz * 2.2).max(0.6)),
                spin_phase: (frame_time * 0.7) as f32,
                spin_rate: 0.5,
                dist_sq_far: 6400.0,
                dist_sq_near: 12.0,
                size_far: (sz * 2.0).clamp(0.30, 0.90),
                size_near: sz,
                offset_near: 0.12,
                offset_far: 0.22,
            });
        }
        out
    }

    /// Compiles the two rotating police roof beacon spotlights (`cl1` red, `cl2` blue) into
    /// world-space [`SceneLightDesc`] entries so roads, terrain, buildings, and nearby trucks
    /// receive sweeping red/blue dynamic reflections (`Car_Draw` + `CopSirenKey` slot 1).
    #[must_use]
    pub fn build_police_siren_spotlights(
        &self,
        graph: &SceneGraph,
        parts: &VehicleCarParts,
        visual_world_mat: &Mat3x4,
        beacon_angle: f32,
    ) -> Vec<SceneLightDesc> {
        let mut out = Vec::with_capacity(2);
        let rot = Mat3x4::rotation_z(beacon_angle * 2.0);
        for bi in 0..2usize {
            let (Some((_, rest_pos)), Some(light_nid)) =
                (parts.beacon_nodes[bi], parts.beacon_lights[bi])
            else {
                continue;
            };
            let world_mat = rot
                .mul_mat(&Mat3x4::translation(rest_pos))
                .mul_mat(visual_world_mat);
            let cluster = graph.node(light_nid).map_or(ClusterId(0), |n| n.cluster);
            let inst = ScopedLightInstance {
                cluster,
                node: light_nid,
                world_mat,
            };
            if let Some(mut desc) = compile_scene_light(graph, &inst) {
                // Ensure police beacons win active 8-light slots alongside headlights and cast
                // crisp red/blue reflections onto surrounding asphalt and nearby vehicles.
                desc.fader_priority = 140;
                out.push(desc);
            }
        }
        out
    }

    /// Computes retail 6-bulb pulsing police beacon flare matrices (`Car_AfterPhysics`,
    /// original`): 3 red `CopGlowRed` + 3 blue
    /// `CopGlowBlue` with 3-phase `cos²` traveling wave and `Cf_LampView` front/rear cone.
    #[must_use]
    pub fn build_police_siren_glow_instances(
        parts: &VehicleCarParts,
        visual_world_mat: &Mat3x4,
        cam_pos: Vec3,
        siren_phase: f32,
    ) -> Vec<(NodeId, Mat3x4)> {
        const ANG_60: f64 = std::f64::consts::FRAC_PI_3; // g_cf64f788 (60 deg)
        const ANG_120: f64 = 2.0 * std::f64::consts::FRAC_PI_3; // g_cf64f780 (120 deg)
        const PHASE_STEP: f64 = 2.0 * std::f64::consts::FRAC_PI_3; // g_cf64f778 (120 deg)
        const WOBBLE_AMP: f64 = 0.03; // g_cf64d668

        let k1 = ANG_60.cos();
        let k2 = ANG_120.cos();
        let kn = 1.0 / (1.0 - k1);

        let a = f64::from(siren_phase);
        let am = a - PHASE_STEP;
        let ap = a + PHASE_STEP;
        let cm2 = am.cos().powi(2);
        let c02 = a.cos().powi(2);
        let cp2 = ap.cos().powi(2);

        let w = visual_world_mat;
        let wi = w.inverse();
        let mut out = Vec::with_capacity(6);

        let lamp_view = |h: f64| -> Option<(f64, f64)> {
            let ah = h.abs();
            if (ANG_60..=ANG_120).contains(&ah) {
                return None;
            }
            let sn = h.sin().abs();
            let v0 = if ah < ANG_60 {
                h.cos() - k1
            } else {
                k2 - h.cos()
            };
            Some(((v0 * kn).max(0.0), sn))
        };

        let lamp_mat = |p: Vec3, scale: f32| -> Mat3x4 {
            let st = Mat3x4 {
                m: [
                    scale, 0.0, 0.0, 0.0, scale, 0.0, 0.0, 0.0, scale, p.x, p.y, p.z,
                ],
            };
            st.mul_mat(w)
        };

        // Group 0: 3 red bulbs (`CopGlowRed`, `cgRedSpace1..3`); Group 1: 3 blue (`CopGlowBlue`).
        let groups: [(Option<NodeId>, [Option<Vec3>; 3], bool); 2] = [
            (parts.cop_glow_red, parts.cop_glow_red_pts, true),
            (parts.cop_glow_blue, parts.cop_glow_blue_pts, false),
        ];
        for (node_opt, pts_opt, is_red) in groups {
            let (Some(glow_nid), Some(p0), Some(p1), Some(p2)) =
                (node_opt, pts_opt[0], pts_opt[1], pts_opt[2])
            else {
                continue;
            };
            let world_mid = p1.transform_point(w);
            let d = cam_pos - world_mid;
            if d.length_sq() < 1e-6 {
                continue;
            }
            let dn = d.normalized();
            let v = dn.transform_dir(&wi);
            let h = -f64::from(v.x).atan2(f64::from(v.y));
            let Some((vis_k, sn)) = lamp_view(h) else {
                continue;
            };
            // Symmetric, tight z-bias anchored right on the lightbar lenses (`Y = ±0.237 m`):
            // avoids retail's asymmetric Red `(sn + 1.0) * 0.6` typo that pushed Red glow forward
            // over the roof/windshield while preserving clean depth clearance over the housing.
            let sg = if v.y > 0.0 { 0.08_f32 } else { -0.08_f32 };
            let wv = (0.14 + 0.14 * sn) as f32;
            let shift = Vec3::new(v.x * wv, v.y * wv + sg, v.z * wv);
            let sign_x = if is_red { -1.0_f32 } else { 1.0_f32 };

            let bulbs = [
                (p0, am, (vis_k * cm2) as f32),
                (p1, a, (vis_k * c02) as f32),
                (p2, ap, (vis_k * cp2) as f32),
            ];
            for (base_p, ph, bright) in bulbs {
                if bright <= 0.02 {
                    continue;
                }
                let rx = (ph.sin() * WOBBLE_AMP) as f32 * sign_x;
                let pos = Vec3::new(base_p.x + rx, base_p.y, base_p.z) + shift;
                out.push((glow_nid, lamp_mat(pos, bright)));
            }
        }
        out
    }

    /// Renders up to 6 pulsing `CopGlowRed` / `CopGlowBlue` retail police beacon flare instances
    /// for one active cruiser (used in both main pass and mirrors).
    #[allow(clippy::too_many_arguments)]
    pub fn render_police_siren_glows(
        &self,
        submitter: &mut SceneSubmitter,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        parts: &VehicleCarParts,
        visual_world_mat: &Mat3x4,
        cam_pos: Vec3,
        siren_phase: f32,
        camera: &VisibilityCamera,
        opts: &DrawCompileOptions,
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
    ) -> Result<usize, RenderError> {
        let instances =
            Self::build_police_siren_glow_instances(parts, visual_world_mat, cam_pos, siren_phase);
        if instances.is_empty() {
            return Ok(0);
        }
        let mut total = 0usize;
        for (glow_nid, world_mat) in instances {
            let mut local_cam = *camera;
            local_cam.view_mat = world_mat.mul_mat(&camera.view_mat);
            let mut vis = collect_visible(graph, glow_nid, &local_cam);
            if vis.packets.is_empty() {
                continue;
            }
            for v in &mut vis.views {
                v.cam_view_mat = camera.view_mat;
                // Evaluate sprite depth at the bulb's actual `world_mat` (not map origin `(0,0,0)`).
                v.mvp_mat = world_mat.mul_mat(&camera.view_mat).mul_mat(&v.proj_mat);
            }
            for pkt in &mut vis.packets {
                pkt.world_mat = pkt.world_mat.mul_mat(&world_mat);
            }
            // `CopGlowRed`/`CopGlowBlue` are unlit `FlatFaceChain` sprites, so no lights needed.
            let compiled = compile_scene_draws_with_lights(
                graph,
                &vis,
                None,
                &[],
                &[],
                &[],
                opts,
                |cid| assets.palette_for_cluster(cid),
                |cid, idx| assets.tex_meta(cid, idx),
                |cid, idx| assets.mask_dims(cid, idx),
            );
            let stats = submitter
                .submit_compiled_frame(engine, assets, graph, &vis, &compiled, params, vfs)?;
            total += stats.batches_submitted;
        }
        Ok(total)
    }

    /// Appends 3D volumetric headlight mist puffs (`Car_ScrapeSparks` / `mat_l_noiseHEAD`,
    /// `src/truck/effects.cpp:8578-8650`) suspended in 3D space ahead of each intact non-zero
    /// headlight lens (`d = 0.25..5.2 m`) into `out`.
    pub fn append_headlight_beam_quads(
        visual_world_mat: &Mat3x4,
        lamps: Option<VehicleLampGeometry>,
        cam_right: Vec3,
        cam_up: Vec3,
        high_beam: bool,
        intensity: f32,
        out: &mut Vec<Vertex3D>,
    ) {
        let intensity = intensity.clamp(0.0, 1.0);
        if intensity <= 0.01 {
            return;
        }
        let pitch_drop = if high_beam { 0.025 } else { 0.065 };
        let fwd_raw = Vec3::new(
            visual_world_mat.m[3],
            visual_world_mat.m[4],
            visual_world_mat.m[5] - pitch_drop,
        );
        if fwd_raw.length_sq() < 1e-4 {
            return;
        }
        let fwd = fwd_raw.normalized();

        let mut lamp_origins = [Vec3::ZERO; 2];
        let mut lamp_count = 0usize;
        if let Some(l) = lamps {
            if l.left_headlight_intact && l.headlight_left.length_sq() > 1e-4 {
                lamp_origins[lamp_count] = l.headlight_left.transform_point(visual_world_mat);
                lamp_count += 1;
            }
            if l.right_headlight_intact && l.headlight_right.length_sq() > 1e-4 {
                lamp_origins[lamp_count] = l.headlight_right.transform_point(visual_world_mat);
                lamp_count += 1;
            }
        } else {
            lamp_origins[0] = Vec3::new(-0.9, 3.0, 0.8).transform_point(visual_world_mat);
            lamp_origins[1] = Vec3::new(0.9, 3.0, 0.8).transform_point(visual_world_mat);
            lamp_count = 2;
        }
        if lamp_count == 0 {
            return;
        }

        // `(distance_along_ray_m, half_size_m, alpha_weight)`
        let low_slices: &[(f32, f32, f32)] = &[
            (0.28, 0.34, 0.85),
            (0.75, 0.54, 0.72),
            (1.38, 0.78, 0.54),
            (2.15, 1.04, 0.36),
            (3.05, 1.32, 0.20),
        ];
        let high_slices: &[(f32, f32, f32)] = &[
            (0.30, 0.38, 0.95),
            (0.88, 0.62, 0.82),
            (1.68, 0.90, 0.65),
            (2.68, 1.22, 0.48),
            (3.85, 1.54, 0.32),
            (5.15, 1.88, 0.18),
        ];
        let slices = if high_beam { high_slices } else { low_slices };

        out.reserve(lamp_count * slices.len() * 6);
        for &origin in &lamp_origins[..lamp_count] {
            for &(dist, half, alpha_w) in slices {
                let center = origin + fwd * dist;
                let r = cam_right * half;
                let u = cam_up * half;
                let p00 = center - r - u;
                let p10 = center + r - u;
                let p11 = center + r + u;
                let p01 = center - r + u;
                let col = [1.0, 0.97, 0.88, (alpha_w * intensity).clamp(0.0, 1.0)];
                for (pt, uv) in [
                    (p00, [0.0, 1.0]),
                    (p10, [1.0, 1.0]),
                    (p11, [1.0, 0.0]),
                    (p00, [0.0, 1.0]),
                    (p11, [1.0, 0.0]),
                    (p01, [0.0, 0.0]),
                ] {
                    out.push(Vertex3D::from_f32_color(
                        [pt.x, pt.y, pt.z],
                        [0.0, 0.0, 1.0],
                        col,
                        uv,
                        uv,
                    ));
                }
            }
        }
    }

    /// Appends retail Layer 3 frustum-clipped volumetric mist puffs driven by [`openkor_scene::VehGlowTable`]
    /// (`VehGlowCone::from_ray` + `clip_and_ratio_active`) for headlights (`mat_l_noiseHEAD`),
    /// brake lamps (`mat_l_noiseSTOP`), and reverse lamps (`mat_l_noiseRVRS`).
    #[allow(clippy::too_many_arguments)]
    pub fn append_veh_glow_cone_quads(
        table: &mut openkor_scene::VehGlowTable,
        owner: u64,
        key: i32,
        origin: Vec3,
        dir: Vec3,
        mode: openkor_scene::GlowConeMode,
        cam_right: Vec3,
        cam_up: Vec3,
        cam_pos: Option<Vec3>,
        tint: [f32; 3],
        intensity: f32,
        max_len: Option<f32>,
        out: &mut Vec<Vertex3D>,
    ) -> bool {
        let intensity = intensity.clamp(0.0, 1.0);
        if intensity <= 0.01 || dir.length_sq() < 1e-4 {
            return false;
        }
        let dir_n = dir.normalized();
        let cone = openkor_scene::VehGlowCone::from_ray(owner, key, origin, dir_n, mode);
        let Some(_) = table.upsert(cone) else {
            return false;
        };
        let span_near = cone.spread_near + 0.18;
        let raw_far = cone.spread_far - 0.08;
        let span_far = max_len.map_or(raw_far, |m| raw_far.min(m)).max(span_near);
        if span_far <= span_near + 0.05 {
            return false;
        }
        let slice_count: usize = match mode {
            openkor_scene::GlowConeMode::NarrowLong => 8,
            openkor_scene::GlowConeMode::Wide | openkor_scene::GlowConeMode::WideAlt => 4,
        };
        let mut emitted = false;
        out.reserve(slice_count * 6);
        for i in 0..slice_count {
            let frac = (i as f32 + 0.5) / slice_count as f32;
            let dist = span_near + (span_far - span_near) * frac;
            let center = origin + dir_n * dist;
            let cam_fade = cam_pos.map_or(1.0_f32, |cp| {
                let d = (center - cp).length() as f32;
                ((d - 1.5) / 2.0).clamp(0.0, 1.0)
            });
            if cam_fade <= 0.01 {
                continue;
            }
            let half = match mode {
                openkor_scene::GlowConeMode::NarrowLong => 0.18 + frac * 0.68,
                openkor_scene::GlowConeMode::Wide | openkor_scene::GlowConeMode::WideAlt => {
                    0.22 + frac * 0.52
                }
            };
            let r = cam_right * half;
            let u = cam_up * half;
            let raw_pts = [
                center - r - u,
                center + r - u,
                center + r + u,
                center - r + u,
            ];
            let Some((clip_t, dist_ratio)) =
                table.clip_and_ratio_active(owner, key, center, raw_pts)
            else {
                continue;
            };
            let pts = [
                center + (raw_pts[0] - center) * clip_t[0],
                center + (raw_pts[1] - center) * clip_t[1],
                center + (raw_pts[2] - center) * clip_t[2],
                center + (raw_pts[3] - center) * clip_t[3],
            ];
            let near_fade = (frac * 3.5).clamp(0.35, 1.0);
            let peak_gain = match mode {
                openkor_scene::GlowConeMode::NarrowLong => 0.24_f32,
                openkor_scene::GlowConeMode::Wide | openkor_scene::GlowConeMode::WideAlt => {
                    0.22_f32
                }
            };
            let alpha_w = ((1.0 - dist_ratio as f32).clamp(0.08, 1.0) * near_fade * peak_gain)
                .clamp(0.02, 0.35);
            let col = [
                tint[0],
                tint[1],
                tint[2],
                (alpha_w * intensity * cam_fade).clamp(0.0, 1.0),
            ];
            for (pt, uv) in [
                (pts[0], [0.0, 1.0]),
                (pts[1], [1.0, 1.0]),
                (pts[2], [1.0, 0.0]),
                (pts[0], [0.0, 1.0]),
                (pts[2], [1.0, 0.0]),
                (pts[3], [0.0, 0.0]),
            ] {
                out.push(Vertex3D::from_f32_color(
                    [pt.x, pt.y, pt.z],
                    [0.0, 0.0, 1.0],
                    col,
                    uv,
                    uv,
                ));
            }
            emitted = true;
        }
        emitted
    }

    /// Appends bounded, camera-aligned additive volumetric mist cones (`mat_l_noiseHEAD`,
    /// `SrcAlpha / One`) for the nearest `<= 16` eligible downward outdoor streetlamps within
    /// `85 m` during rainy/foggy nights (Deviation DEV-040).
    ///
    /// Returns the number of streetlamps that emitted cone geometry.
    #[allow(clippy::too_many_arguments)]
    pub fn append_streetlamp_glow_cone_quads(
        lamps: &[LightDesc],
        cam_pos: Vec3,
        cam_right: Vec3,
        cam_up: Vec3,
        intensity: f32,
        out: &mut Vec<Vertex3D>,
    ) -> usize {
        const MAX_LAMPS: usize = 16;
        const MAX_DIST_M: f32 = 85.0;
        const FADE_START_M: f32 = 60.0;
        const SLICE_COUNT: usize = 4;

        let intensity = intensity.clamp(0.0, 1.0);
        if intensity <= 0.05 || lamps.is_empty() {
            return 0;
        }
        let max_dist_sq = f64::from(MAX_DIST_M * MAX_DIST_M);

        let mut candidates: Vec<(f64, usize, Vec3, Vec3, [f32; 3])> = Vec::new();
        for (idx, l) in lamps.iter().enumerate() {
            if l.range < 8.0 {
                continue;
            }
            let lum = l.diffuse[0].max(l.diffuse[1]).max(l.diffuse[2]);
            if !lum.is_finite() || lum <= 0.05 {
                continue;
            }
            let axis = match l.kind {
                LightType::Spot => {
                    let d = Vec3::new(l.direction[0], l.direction[1], l.direction[2]);
                    if d.length_sq() <= 1e-4 {
                        continue;
                    }
                    let dn = d.normalized();
                    // Strictly exclude upward-facing spotlights (e.g. building uplights).
                    if dn.z >= -0.25 {
                        continue;
                    }
                    dn
                }
                LightType::Point => Vec3::new(0.0, 0.0, -1.0),
                LightType::Directional => continue,
            };
            let pos = Vec3::new(l.position[0], l.position[1], l.position[2]);
            let dist_sq = (pos - cam_pos).length_sq();
            if !dist_sq.is_finite() || dist_sq > max_dist_sq {
                continue;
            }
            let inv_lum = 1.0 / lum;
            let tint = [
                (l.diffuse[0] * inv_lum).clamp(0.0, 1.0),
                (l.diffuse[1] * inv_lum).clamp(0.0, 1.0),
                (l.diffuse[2] * inv_lum).clamp(0.0, 1.0),
            ];
            candidates.push((dist_sq, idx, pos, axis, tint));
        }
        if candidates.is_empty() {
            return 0;
        }
        candidates.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let count = candidates.len().min(MAX_LAMPS);
        out.reserve(count * SLICE_COUNT * 6);

        let mut emitted_lamps = 0usize;
        for &(dist_sq, _, origin, axis, tint) in &candidates[..count] {
            let lamp_dist = dist_sq.sqrt() as f32;
            let far_fade =
                1.0 - ((lamp_dist - FADE_START_M) / (MAX_DIST_M - FADE_START_M)).clamp(0.0, 1.0);
            if far_fade <= 0.01 {
                continue;
            }
            let mut lamp_emitted = false;
            for s in 0..SLICE_COUNT {
                let frac = (s as f32 + 0.5) / SLICE_COUNT as f32;
                let step_d = 0.4 + frac * 4.4;
                let center = origin + axis * step_d;
                let cam_d = (center - cam_pos).length() as f32;
                let near_cam_fade = ((cam_d - 1.5) / 2.5).clamp(0.0, 1.0);
                if near_cam_fade <= 0.01 {
                    continue;
                }
                let half = 0.55 + frac * 1.65;
                let r = cam_right * half;
                let u = cam_up * half;
                let pts = [
                    center - r - u,
                    center + r - u,
                    center + r + u,
                    center - r + u,
                ];
                let env_fade = (1.0 - frac * 0.72) * (frac * 3.0).clamp(0.45, 1.0);
                let alpha =
                    (0.14 * env_fade * far_fade * near_cam_fade * intensity).clamp(0.0, 0.14);
                if alpha <= 0.004 {
                    continue;
                }
                let col = [tint[0], tint[1], tint[2], alpha];
                for (pt, uv) in [
                    (pts[0], [0.0, 1.0]),
                    (pts[1], [1.0, 1.0]),
                    (pts[2], [1.0, 0.0]),
                    (pts[0], [0.0, 1.0]),
                    (pts[2], [1.0, 0.0]),
                    (pts[3], [0.0, 0.0]),
                ] {
                    out.push(Vertex3D::from_f32_color(
                        [pt.x, pt.y, pt.z],
                        [0.0, 0.0, 1.0],
                        col,
                        uv,
                        uv,
                    ));
                }
                lamp_emitted = true;
            }
            if lamp_emitted {
                emitted_lamps += 1;
            }
        }
        emitted_lamps
    }

    /// Appends retail Layer 1 road-projected headlight light cones (`Fx_Beam` / `Car_LampShadows`,
    /// ) onto the ground ahead of intact headlights (`z = ground_z + 0.09`),
    /// active at night and on daytime wet roads (`stillness > 0.20`), including in interior cab view.
    pub fn append_road_headlight_cone_quads(
        visual_world_mat: &Mat3x4,
        lamps: Option<VehicleLampGeometry>,
        ground_z: f32,
        high_beam: bool,
        intensity: f32,
        out: &mut Vec<Vertex3D>,
    ) {
        Self::append_road_headlight_cone_quads_clipped(
            visual_world_mat,
            lamps,
            ground_z,
            high_beam,
            intensity,
            None,
            out,
        );
    }

    /// Like [`Self::append_road_headlight_cone_quads`], clipping beam reach to `max_len` meters
    /// along the vehicle's forward axis when a wall/building obstacle ray hits ahead of the car.
    pub fn append_road_headlight_cone_quads_clipped(
        visual_world_mat: &Mat3x4,
        lamps: Option<VehicleLampGeometry>,
        ground_z: f32,
        high_beam: bool,
        intensity: f32,
        max_len: Option<f32>,
        out: &mut Vec<Vertex3D>,
    ) {
        let intensity = intensity.clamp(0.0, 1.0);
        if intensity <= 0.01 {
            return;
        }
        let fwd_xy = Vec3::new(visual_world_mat.m[3], visual_world_mat.m[4], 0.0);
        if fwd_xy.length_sq() < 1e-4 {
            return;
        }
        let fwd = fwd_xy.normalized();
        let right = Vec3::new(fwd.y, -fwd.x, 0.0);

        let mut origins = [Vec3::ZERO; 2];
        let mut count = 0usize;
        if let Some(l) = lamps {
            if l.left_headlight_intact && l.headlight_left.length_sq() > 1e-4 {
                origins[count] = l.headlight_left.transform_point(visual_world_mat);
                count += 1;
            }
            if l.right_headlight_intact && l.headlight_right.length_sq() > 1e-4 {
                origins[count] = l.headlight_right.transform_point(visual_world_mat);
                count += 1;
            }
        } else {
            origins[0] = Vec3::new(-0.9, 3.0, 0.8).transform_point(visual_world_mat);
            origins[1] = Vec3::new(0.9, 3.0, 0.8).transform_point(visual_world_mat);
            count = 2;
        }
        if count == 0 {
            return;
        }

        let near_d = 1.6_f32;
        let full_far_d = if high_beam { 26.0_f32 } else { 15.5_f32 };
        let far_d = max_len.map_or(full_far_d, |m| full_far_d.min(m));
        if far_d <= near_d + 0.25 {
            return;
        }
        let frac = ((far_d - near_d) / (full_far_d - near_d)).clamp(0.0, 1.0);
        let near_half = if high_beam { 0.85_f32 } else { 0.72_f32 };
        let full_far_half = if high_beam { 4.6_f32 } else { 3.3_f32 };
        let far_half = near_half + (full_far_half - near_half) * frac;
        let z = ground_z + 0.09;
        let near_a = (0.34 * intensity).clamp(0.0, 0.55);
        let col_near = [1.0, 0.96, 0.84, near_a];
        let col_far = [1.0, 0.96, 0.84, near_a * (1.0 - frac) * 0.5];

        out.reserve(count * 6);
        for &o in &origins[..count] {
            let p_near = Vec3::new(o.x + fwd.x * near_d, o.y + fwd.y * near_d, z);
            let p_far = Vec3::new(o.x + fwd.x * far_d, o.y + fwd.y * far_d, z);
            let nl = p_near - right * near_half;
            let nr = p_near + right * near_half;
            let fl = p_far - right * far_half;
            let fr = p_far + right * far_half;
            for (pt, col, uv) in [
                (nl, col_near, [0.15, 0.85]),
                (nr, col_near, [0.85, 0.85]),
                (fr, col_far, [1.0, 0.0]),
                (nl, col_near, [0.15, 0.85]),
                (fr, col_far, [1.0, 0.0]),
                (fl, col_far, [0.0, 0.0]),
            ] {
                out.push(Vertex3D::from_f32_color(
                    [pt.x, pt.y, pt.z],
                    [0.0, 0.0, 1.0],
                    col,
                    uv,
                    uv,
                ));
            }
        }
    }

    /// Renders batched world-space ground shadow triangles (`effect_Shadow`, alpha-blended,
    /// z-write off) for parked vehicles and physical `TrashBox` bodies (`ParkedCar_DrawShadow`).
    /// Renders batched ground-shadow quads using `TRUCKS.RES`'s `"effect_Shadow"`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_shadow_quads(
        &self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        shadow_verts: &[Vertex3D],
        camera: &VisibilityCamera,
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
    ) -> Result<usize, RenderError> {
        let Some(trucks_clu) = self.trucks_cluster else {
            return Ok(0);
        };
        Self::render_named_shadow_quads(
            engine,
            assets,
            graph,
            trucks_clu,
            "effect_Shadow",
            shadow_verts,
            camera,
            params,
            vfs,
        )
    }

    /// Renders batched ground-shadow quads using `material_name` from `material_cluster`
    /// (e.g., `"effect_Shadow"` from `TRUCKS.RES` or `"shadtree0"`/`"shadtree1"` from `COMMON.RES`).
    #[allow(clippy::too_many_arguments)]
    pub fn render_named_shadow_quads(
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        material_cluster: ClusterId,
        material_name: &str,
        shadow_verts: &[Vertex3D],
        camera: &VisibilityCamera,
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
    ) -> Result<usize, RenderError> {
        if shadow_verts.len() < 3 {
            return Ok(0);
        }
        let root_view = PortalViewState::from_camera(camera);
        let dev_vp = root_view.to_device_viewport(&root_view, params.win_rect);
        let (view_4x4, _) = build_d3d_camera_matrices(
            &root_view.cam_view_mat,
            &root_view.proj_mat,
            root_view.near_z,
            None,
        );
        let pal = assets.palette_for_cluster(material_cluster);
        let fog_scope = ScopedFogAmbient {
            fog_start: camera.fog_start,
            fog_end: camera.fog_end,
            fog_palette_idx: camera.fog_palette_idx,
            ambient: camera.ambient,
        };
        let fog_amb = compile_fog_ambient(&fog_scope, &pal);
        let mut st = build_named_material_draw_state(
            engine,
            assets,
            graph,
            material_cluster,
            material_name,
            false,
            [0.0, 0.0, 0.0, 0.55],
            CullMode::None,
            &dev_vp,
            view_4x4,
            &fog_amb,
            &[],
            params,
            vfs,
        );
        st.alpha_blend_enable = true;
        st.z_write_enable = false;
        st.stages[0].address_u = TexAddress::Clamp;
        st.stages[0].address_v = TexAddress::Clamp;
        engine.draw_3d(&st, shadow_verts, None)?;
        Ok(1)
    }

    /// Renders batched 3D volumetric headlight mist puffs using `TRUCKS.RES`'s `"mat_l_noiseHEAD"`
    /// (`ARGB4444` soft radial glow) with retail `SrcAlpha/InvSrcAlpha` blending, clamped UVs, and fog disabled.
    #[allow(clippy::too_many_arguments)]
    pub fn render_headlight_beams(
        &self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        beam_verts: &[Vertex3D],
        camera: &VisibilityCamera,
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
    ) -> Result<usize, RenderError> {
        self.render_named_headlight_beams(
            engine,
            assets,
            graph,
            "mat_l_noiseHEAD",
            [1.0, 0.97, 0.88, 1.0],
            beam_verts,
            camera,
            params,
            vfs,
        )
    }

    /// Renders batched 3D volumetric lamp cones using a named `TRUCKS.RES` glow noise material
    /// (`"mat_l_noiseHEAD"`, `"mat_l_noiseSTOP"`, or `"mat_l_noiseRVRS"`).
    #[allow(clippy::too_many_arguments)]
    pub fn render_named_headlight_beams(
        &self,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        material_name: &str,
        fallback_color: [f32; 4],
        beam_verts: &[Vertex3D],
        camera: &VisibilityCamera,
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
    ) -> Result<usize, RenderError> {
        if beam_verts.len() < 3 {
            return Ok(0);
        }
        let Some(trucks_clu) = self.trucks_cluster else {
            return Ok(0);
        };
        let root_view = PortalViewState::from_camera(camera);
        let dev_vp = root_view.to_device_viewport(&root_view, params.win_rect);
        let (view_4x4, _) =
            build_d3d_camera_matrices(&camera.view_mat, &camera.proj_mat, camera.near_z, None);
        let pal = assets.palette_for_cluster(trucks_clu);
        let fog_scope = ScopedFogAmbient {
            fog_start: camera.fog_start,
            fog_end: camera.fog_end,
            fog_palette_idx: camera.fog_palette_idx,
            ambient: camera.ambient,
        };
        let fog_amb = compile_fog_ambient(&fog_scope, &pal);
        let mut st = build_named_material_draw_state(
            engine,
            assets,
            graph,
            trucks_clu,
            material_name,
            false,
            fallback_color,
            CullMode::None,
            &dev_vp,
            view_4x4,
            &fog_amb,
            &[],
            params,
            vfs,
        );
        st.fog_enable = false;
        st.alpha_blend_enable = true;
        // Additive light-scattering blend (`SrcAlpha / One`) so volumetric headlight/lamp mist
        // beams illuminate rain/fog air rather than darkening the road behind them like grey smoke.
        st.src_blend = BlendFactor::SrcAlpha;
        st.dst_blend = BlendFactor::One;
        st.z_enable = true;
        st.z_write_enable = false;
        st.stages[0].address_u = TexAddress::Clamp;
        st.stages[0].address_v = TexAddress::Clamp;
        st.stages[0].color_op = 4; // MODULATE (TEXTURE * DIFFUSE)
        st.stages[0].color_arg1 = 2; // TEXTURE
        st.stages[0].color_arg2 = 0; // DIFFUSE
        st.stages[0].alpha_op = 4; // MODULATE (TEXTURE * DIFFUSE)
        st.stages[0].alpha_arg1 = 2; // TEXTURE
        st.stages[0].alpha_arg2 = 0; // DIFFUSE
        st.stages[1].color_op = 1; // DISABLE
        st.stages[1].alpha_op = 1; // DISABLE
        engine.draw_3d(&st, beam_verts, None)?;
        Ok(1)
    }

    /// Synthesizes left & right headlight spotlights (`SceneLightType::Spot`) for `pose`.
    #[must_use]
    pub fn build_headlights(&self, pose: &VehicleInstancePose) -> Vec<SceneLightDesc> {
        let world_mat = Mat3x4::rotation_z(pose.yaw).mul_mat(&Mat3x4::translation(pose.position));
        self.build_world_headlights(&world_mat, pose.headlights_on, None, None)
    }

    /// Synthesizes left & right headlight [`GlareEmitterDesc`] flares using `TRUCKS.RES`'s
    /// radial `"mat_lg_head"` / `"common_SizeLight"` glow material (never falling back to
    /// `COMMON.RES`'s `"flash"` lightning texture). When `camera_world_pos` is `Some`, glares
    /// are emitted only when the camera is in the vehicle's forward hemisphere (`dot > 0.15`).
    #[must_use]
    pub fn build_headlight_glares(
        &self,
        graph: &SceneGraph,
        fallback_cluster: ClusterId,
        pose: &VehicleInstancePose,
        camera_world_pos: Option<Vec3>,
        frame_time: f64,
    ) -> Vec<GlareEmitterDesc> {
        let world_mat = Mat3x4::rotation_z(pose.yaw).mul_mat(&Mat3x4::translation(pose.position));
        self.build_world_headlight_glares(
            graph,
            fallback_cluster,
            Some(pose.model_idx),
            &world_mat,
            pose.headlights_on,
            None,
            camera_world_pos,
            frame_time,
        )
    }

    fn headlight_local_offsets(&self, model_idx: usize) -> (f32, f32, f32) {
        let Some(m) = self.models.get(model_idx) else {
            return (3.15, 0.9, 0.8);
        };
        let half_w = ((m.bounds_max.x - m.bounds_min.x) * 0.34).clamp(0.55, 1.15);
        let fwd_y = (m.bounds_max.y - 0.05).max(1.2);
        let lamp_z = m.bounds_min.z + ((m.bounds_max.z - m.bounds_min.z) * 0.32).clamp(0.55, 1.25);
        (fwd_y, half_w, lamp_z)
    }

    /// Applies wheel/cab/light-switch state to the shared truck template right before compiling
    /// and submitting `pose` at its world transform (restoring template transforms afterwards so
    /// multiple vehicles sharing one template never clobber each other).
    #[allow(clippy::too_many_arguments)]
    pub fn render_instance(
        &self,
        submitter: &mut SceneSubmitter,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &mut SceneGraph,
        pose: &VehicleInstancePose,
        camera: &VisibilityCamera,
        extra_lights: &[SceneLightDesc],
        glares: &[GlareEmitterDesc],
        opts: &DrawCompileOptions,
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
    ) -> Result<SceneSubmitStats, RenderError> {
        let Some(model) = self.models.get(pose.model_idx) else {
            return Ok(SceneSubmitStats::default());
        };

        // 1. Mutate shared template sub-nodes immediately before compiling this instance.
        for &(wid, rest, is_front) in &model.wheel_nodes {
            let spin = Mat3x4::rotation_x(pose.wheel_spin);
            let local = if is_front && pose.steer_angle.abs() > 1e-5 {
                spin.mul_mat(&Mat3x4::rotation_z(pose.steer_angle))
                    .mul_mat(&rest)
            } else {
                spin.mul_mat(&rest)
            };
            let _ = graph.apply_matrix(wid, local, MatrixApplyMode::Overwrite, true);
        }
        if let Some((cid, rest)) = model.cab_node {
            let rock = Mat3x4::rotation_x(pose.cab_pitch)
                .mul_mat(&Mat3x4::rotation_y(pose.cab_roll))
                .mul_mat(&rest);
            let _ = graph.apply_matrix(cid, rock, MatrixApplyMode::Overwrite, true);
        }
        let prev_hl: Vec<(NodeId, i32)> = model
            .headlight_switches
            .iter()
            .map(|&sid| (sid, graph.selected_switch(sid)))
            .collect();
        let prev_br: Vec<(NodeId, i32)> = model
            .brake_switches
            .iter()
            .map(|&sid| (sid, graph.selected_switch(sid)))
            .collect();
        for &sid in &model.headlight_switches {
            let _ = graph.select_switch(sid, i32::from(pose.headlights_on));
        }
        for &sid in &model.brake_switches {
            let _ = graph.select_switch(sid, i32::from(pose.brakes_on));
        }

        // 2. Compile and submit subtree in world space + ground-projected shadow quad.
        let instance_world =
            Mat3x4::rotation_z(pose.yaw).mul_mat(&Mat3x4::translation(pose.position));
        let result = self.submit_vehicle_subtree_and_shadow(
            submitter,
            engine,
            assets,
            graph,
            model.root,
            &instance_world,
            Some((model.bounds_min, model.bounds_max)),
            None,
            None,
            None,
            camera,
            extra_lights,
            glares,
            opts,
            params,
            vfs,
        );

        // 3. Always restore rest frames and switches (even if submission returned an error) so
        //    shared template poses never leak across instances.
        for &(wid, rest, _) in &model.wheel_nodes {
            let _ = graph.apply_matrix(wid, rest, MatrixApplyMode::Overwrite, true);
        }
        if let Some((cid, rest)) = model.cab_node {
            let _ = graph.apply_matrix(cid, rest, MatrixApplyMode::Overwrite, true);
        }
        for (sid, prev) in prev_hl {
            let _ = graph.restore_switch_slot(sid, prev);
        }
        for (sid, prev) in prev_br {
            let _ = graph.restore_switch_slot(sid, prev);
        }

        result
    }

    /// Renders a live simulated world vehicle (`TruckCarId` — player, AI traffic, trailer, police
    /// cruiser, or helicopter) at its exact visual world transform (`mat692 * mat500`), overwriting
    /// wheel spaces directly with body-local `wheel_mats`, composing cab rock over cab rest, and
    /// restoring every touched shared template node/switch immediately afterward.
    #[allow(clippy::too_many_arguments)]
    pub fn render_world_vehicle(
        &self,
        submitter: &mut SceneSubmitter,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &mut SceneGraph,
        desc: &WorldVehicleRenderDesc<'_>,
        camera: &VisibilityCamera,
        extra_lights: &[SceneLightDesc],
        glares: &[GlareEmitterDesc],
        opts: &DrawCompileOptions,
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
    ) -> Result<SceneSubmitStats, RenderError> {
        let model = desc.model_idx.and_then(|idx| self.models.get(idx));

        // 1. Apply per-vehicle wheel/cab/light/damage state (skipping wheels/cab on helicopters `i9548 == 5`).
        let mut saved_wheels: Vec<(NodeId, Mat3x4)> = Vec::new();
        let mut saved_cab: Option<(NodeId, Mat3x4)> = None;
        let mut saved_switches: Vec<(NodeId, i32)> = Vec::new();
        let mut saved_hidden: Vec<(NodeId, bool)> = Vec::new();
        let mut saved_matrices: Vec<(NodeId, Mat3x4)> = Vec::new();

        if !desc.is_copter {
            let n_wheels = desc
                .wheel_count
                .min(desc.wheel_nodes.len())
                .min(desc.wheel_mats.len());
            saved_wheels.reserve(n_wheels);
            for i in 0..n_wheels {
                let wid = desc.wheel_nodes[i];
                if let Some(prev) = graph.node_local_matrix(wid) {
                    saved_wheels.push((wid, prev));
                }
                let _ =
                    graph.apply_matrix(wid, desc.wheel_mats[i], MatrixApplyMode::Overwrite, true);
            }

            if let Some((cid, rest)) = desc.cab_node.or_else(|| model.and_then(|m| m.cab_node)) {
                if let Some(prev) = graph.node_local_matrix(cid) {
                    saved_cab = Some((cid, prev));
                }
                let rock = Mat3x4::rotation_x(desc.rock_x)
                    .mul_mat(&Mat3x4::rotation_y(desc.rock_y))
                    .mul_mat(&rest);
                let _ = graph.apply_matrix(cid, rock, MatrixApplyMode::Overwrite, true);
            }

            if desc.switch_overrides.is_empty()
                && let Some(m) = model
            {
                for &sid in &m.headlight_switches {
                    saved_switches.push((sid, graph.selected_switch(sid)));
                    let _ = graph.select_switch(sid, i32::from(desc.headlights_on));
                }
                for &sid in &m.brake_switches {
                    saved_switches.push((sid, graph.selected_switch(sid)));
                    let _ = graph.select_switch(sid, i32::from(desc.brakes_on));
                }
            }
        }

        // Apply explicit retail light + damage switch overrides (dereferencing `refer_*` switches
        // to their master target when present) and hidden overrides (`lamp`/`lamp1`).
        saved_switches.reserve(desc.switch_overrides.len());
        for &(raw_sid, slot) in desc.switch_overrides {
            let target_sid = match graph.node(raw_sid).map(|n| &n.kind) {
                Some(openkor_scene::SceneNodeKind::Switch {
                    refer_node: Some(master),
                    ..
                }) => *master,
                _ => raw_sid,
            };
            saved_switches.push((target_sid, graph.selected_switch(target_sid)));
            let _ = graph.select_switch(target_sid, slot);
        }
        saved_hidden.reserve(desc.hidden_overrides.len());
        for &(nid, hidden) in desc.hidden_overrides {
            saved_hidden.push((nid, graph.is_node_hidden(nid)));
            let _ = graph.set_node_hidden(nid, hidden);
        }
        saved_matrices.reserve(desc.matrix_overrides.len());
        for &(nid, mat) in desc.matrix_overrides {
            if let Some(prev) = graph.node_local_matrix(nid) {
                saved_matrices.push((nid, prev));
                let _ = graph.apply_matrix(nid, mat, MatrixApplyMode::Overwrite, true);
            }
        }

        // 2. Compile and submit the vehicle subtree in world space + optional ground shadow.
        let shadow_bounds = (desc.draw_shadow && !desc.is_copter)
            .then(|| model.map(|m| (m.bounds_min, m.bounds_max)))
            .flatten();
        // Forward retail `Car_Draw` `SceInstanceNode::v84 = ds.sub_model` paint-variant step
        // into `Material_Select`'s `par_idx` chain (`Zil_kabine1..4`, etc.).
        let mut veh_opts = *opts;
        veh_opts.material_caps.quality_level = usize::try_from(desc.sub_model).unwrap_or(0);
        let result = self.submit_vehicle_subtree_and_shadow(
            submitter,
            engine,
            assets,
            graph,
            desc.body_node,
            &desc.visual_world_mat,
            shadow_bounds,
            desc.shadow_z_local,
            desc.shadow_ground_plane,
            desc.shadow_mesh_verts,
            camera,
            extra_lights,
            glares,
            &veh_opts,
            params,
            vfs,
        );

        // 3. Always restore shared template matrices, switches, and hidden flags in reverse order.
        for (nid, prev) in saved_matrices.into_iter().rev() {
            let _ = graph.apply_matrix(nid, prev, MatrixApplyMode::Overwrite, true);
        }
        for (nid, prev) in saved_hidden.into_iter().rev() {
            let _ = graph.set_node_hidden(nid, prev);
        }
        for (sid, prev) in saved_switches.into_iter().rev() {
            let _ = graph.restore_switch_slot(sid, prev);
        }
        for (wid, prev) in saved_wheels {
            let _ = graph.apply_matrix(wid, prev, MatrixApplyMode::Overwrite, true);
        }
        if let Some((cid, prev)) = saved_cab {
            let _ = graph.apply_matrix(cid, prev, MatrixApplyMode::Overwrite, true);
        }

        result
    }

    /// Compiles one visible world vehicle's subtree once (with zero `&mut SceneGraph` mutations
    /// via [`LayeredOverrides`]), separating its deferred `effect_Shadow` decal triangles so
    /// Desktop Prepass, Pass 5 Opaque, and Pass 7 `PostSsr1x` submit from the same compiled frame.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn compile_world_vehicle_with_overrides(
        &self,
        assets: &SceneAssetBank,
        graph: &SceneGraph,
        base_overrides: &SceneOverrides,
        desc: &WorldVehicleRenderDesc<'_>,
        camera: &VisibilityCamera,
        extra_lights: &[SceneLightDesc],
        glares: &[GlareEmitterDesc],
        opts: &DrawCompileOptions,
    ) -> Option<CompiledWorldVehicle> {
        let model = desc.model_idx.and_then(|idx| self.models.get(idx));
        let mut veh_ov = SceneOverrides::default();

        if !desc.is_copter {
            let n_wheels = desc
                .wheel_count
                .min(desc.wheel_nodes.len())
                .min(desc.wheel_mats.len());
            for i in 0..n_wheels {
                veh_ov.set_matrix(graph, desc.wheel_nodes[i], desc.wheel_mats[i]);
            }
            if let Some((cid, rest)) = desc.cab_node.or_else(|| model.and_then(|m| m.cab_node)) {
                let rock = Mat3x4::rotation_x(desc.rock_x)
                    .mul_mat(&Mat3x4::rotation_y(desc.rock_y))
                    .mul_mat(&rest);
                veh_ov.set_matrix(graph, cid, rock);
            }
            if desc.switch_overrides.is_empty()
                && let Some(m) = model
            {
                for &sid in &m.headlight_switches {
                    veh_ov.set_switch(graph, sid, i32::from(desc.headlights_on));
                }
                for &sid in &m.brake_switches {
                    veh_ov.set_switch(graph, sid, i32::from(desc.brakes_on));
                }
            }
        }

        for &(raw_sid, slot) in desc.switch_overrides {
            veh_ov.set_switch(graph, raw_sid, slot);
        }
        for &(nid, hidden) in desc.hidden_overrides {
            veh_ov.set_hidden(nid, hidden);
        }
        for &(nid, mat) in desc.matrix_overrides {
            veh_ov.set_matrix(graph, nid, mat);
        }

        let layered = LayeredOverrides {
            base: base_overrides,
            top: Some(&veh_ov),
        };
        let mut local_cam = *camera;
        local_cam.view_mat = desc.visual_world_mat.mul_mat(&camera.view_mat);
        let mut vis = collect_visible_interpolated_with_overrides(
            graph,
            layered,
            desc.body_node,
            &local_cam,
            1.0,
        );
        if vis.packets.is_empty() && glares.is_empty() {
            return None;
        }

        for v in &mut vis.views {
            v.cam_view_mat = camera.view_mat;
            v.mvp_mat = v.model_mat.mul_mat(&camera.view_mat).mul_mat(&v.proj_mat);
        }
        for pkt in &mut vis.packets {
            pkt.world_mat = pkt.world_mat.mul_mat(&desc.visual_world_mat);
        }
        for gl in &mut vis.global_lights {
            gl.world_mat = gl.world_mat.mul_mat(&desc.visual_world_mat);
        }
        for sl in &mut vis.scoped_lights {
            sl.world_mat = sl.world_mat.mul_mat(&desc.visual_world_mat);
        }

        let shadow_bounds = (desc.draw_shadow && !desc.is_copter)
            .then(|| model.map(|m| (m.bounds_min, m.bounds_max)))
            .flatten();
        let shadow_verts = if let (Some((bmin, bmax)), Some(_)) =
            (shadow_bounds, self.trucks_cluster)
        {
            if let Some(mesh_verts) = desc.shadow_mesh_verts
                && mesh_verts.len() >= 3
            {
                Some(mesh_verts.to_vec())
            } else {
                let (corners, shadow_normal) = if let Some(gp) = desc.shadow_ground_plane {
                    let n = if gp.1.length() > 1e-4 && gp.1.z > 0.25 {
                        gp.1.normalized()
                    } else {
                        Vec3::new(0.0, 0.0, 1.0)
                    };
                    (
                        project_vehicle_shadow_quad(bmin, bmax, &desc.visual_world_mat, (gp.0, n)),
                        [n.x, n.y, n.z],
                    )
                } else {
                    let pad_x = 0.45f32;
                    let pad_y = 0.55f32;
                    let sx0 = bmin.x - pad_x;
                    let sx1 = bmax.x + pad_x;
                    let sy0 = bmin.y - pad_y;
                    let sy1 = bmax.y + pad_y;
                    let sz = desc.shadow_z_local.unwrap_or(bmin.z + 0.025);
                    (
                        [
                            Vec3::new(sx0, sy0, sz).transform_point(&desc.visual_world_mat),
                            Vec3::new(sx1, sy0, sz).transform_point(&desc.visual_world_mat),
                            Vec3::new(sx1, sy1, sz).transform_point(&desc.visual_world_mat),
                            Vec3::new(sx0, sy1, sz).transform_point(&desc.visual_world_mat),
                        ],
                        [0.0, 0.0, 1.0],
                    )
                };
                let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
                let q: [Vertex3D; 4] = core::array::from_fn(|i| {
                    Vertex3D::from_f32_color(
                        [corners[i].x, corners[i].y, corners[i].z],
                        shadow_normal,
                        [1.0, 1.0, 1.0, 0.68],
                        uvs[i],
                        uvs[i],
                    )
                });
                Some(vec![q[0], q[1], q[2], q[0], q[2], q[3]])
            }
        } else {
            None
        };

        let mut veh_opts = *opts;
        veh_opts.material_caps.quality_level = usize::try_from(desc.sub_model).unwrap_or(0);
        let frame = compile_scene_draws_with_overrides(
            graph,
            layered,
            &vis,
            None,
            &[],
            glares,
            extra_lights,
            None,
            &veh_opts,
            |c| assets.palette_for_cluster(c),
            |c, idx| assets.tex_meta(c, idx),
            |c, idx| assets.mask_dims(c, idx),
        );

        Some(CompiledWorldVehicle {
            vis,
            frame,
            shadow_verts,
        })
    }

    /// Compiles ONLY glare billboards and under-body shadow quads (zero B3D hull packets) for a
    /// modular `.glb` vehicle rendered via [`crate::Vehicle3dBank`] so headlight/brake/reverse
    /// halos, wet-road SSR reflections, and `ShadowQuality::Off` shadows match retail traffic.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn compile_glares_and_shadow_only(
        &self,
        assets: &SceneAssetBank,
        graph: &SceneGraph,
        base_overrides: &SceneOverrides,
        camera: &VisibilityCamera,
        glares: &[GlareEmitterDesc],
        shadow_mesh_verts: Option<&[Vertex3D]>,
        opts: &DrawCompileOptions,
    ) -> Option<CompiledWorldVehicle> {
        let shadow_verts = shadow_mesh_verts
            .filter(|v| v.len() >= 3)
            .map(|v| v.to_vec());
        if glares.is_empty() && shadow_verts.is_none() {
            return None;
        }
        let vis = openkor_scene::VisibilityFrame {
            views: vec![openkor_scene::PortalViewState::from_camera(camera)],
            ..openkor_scene::VisibilityFrame::default()
        };
        let layered = LayeredOverrides::single(base_overrides);
        let frame = compile_scene_draws_with_overrides(
            graph,
            layered,
            &vis,
            None,
            &[],
            glares,
            &[],
            None,
            opts,
            |c| assets.palette_for_cluster(c),
            |c, idx| assets.tex_meta(c, idx),
            |c, idx| assets.mask_dims(c, idx),
        );
        Some(CompiledWorldVehicle {
            vis,
            frame,
            shadow_verts,
        })
    }

    /// Read-only Phase 2 twin of [`Self::render_world_vehicle`]: layers a tiny per-vehicle
    /// [`SceneOverrides`] (`< 12` entries) over `base_overrides` via [`LayeredOverrides`] so
    /// shared `TRUCKS.B3D` templates render strictly from `&SceneGraph` with zero graph mutations.
    #[allow(clippy::too_many_arguments)]
    pub fn render_world_vehicle_with_overrides(
        &self,
        submitter: &mut SceneSubmitter,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        base_overrides: &SceneOverrides,
        desc: &WorldVehicleRenderDesc<'_>,
        camera: &VisibilityCamera,
        extra_lights: &[SceneLightDesc],
        glares: &[GlareEmitterDesc],
        opts: &DrawCompileOptions,
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
    ) -> Result<SceneSubmitStats, RenderError> {
        let Some(compiled) = self.compile_world_vehicle_with_overrides(
            assets,
            graph,
            base_overrides,
            desc,
            camera,
            extra_lights,
            glares,
            opts,
        ) else {
            return Ok(SceneSubmitStats::default());
        };
        let mut stats = submitter.submit_compiled_frame(
            engine,
            assets,
            graph,
            &compiled.vis,
            &compiled.frame,
            params,
            vfs,
        )?;
        if let Some(ref shadow_verts) = compiled.shadow_verts
            && !shadow_verts.is_empty()
        {
            stats.batches_submitted +=
                self.render_shadow_quads(engine, assets, graph, shadow_verts, camera, params, vfs)?;
        }
        Ok(stats)
    }

    /// Read-only CSM shadow-caster twin of [`Self::render_world_vehicle_with_overrides`]: applies
    /// the vehicle's wheel/cab/switch/hidden overrides via [`LayeredOverrides`], traverses the
    /// vehicle subtree with shadow-safe Euclidean LODs against `ortho_planes` (including the
    /// player's truck in interior cab view), and submits shadow batches into the active cascade.
    /// Compiles a single world vehicle's shadow-caster frame without submitting it so callers can
    /// reuse the compiled frame across multiple CSM cascades and batch-submit vehicles together.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn compile_world_vehicle_shadow_with_overrides(
        &self,
        assets: &SceneAssetBank,
        graph: &SceneGraph,
        base_overrides: &SceneOverrides,
        desc: &WorldVehicleRenderDesc<'_>,
        ortho_planes: &[Plane; 6],
        lod_cam: &VisibilityCamera,
        light_view: PortalViewState,
        opts: &DrawCompileOptions,
    ) -> Option<openkor_scene::CompiledSceneFrame> {
        let model = desc.model_idx.and_then(|idx| self.models.get(idx));
        let mut veh_ov = SceneOverrides::default();

        if !desc.is_copter {
            let n_wheels = desc
                .wheel_count
                .min(desc.wheel_nodes.len())
                .min(desc.wheel_mats.len());
            for i in 0..n_wheels {
                veh_ov.set_matrix(graph, desc.wheel_nodes[i], desc.wheel_mats[i]);
            }
            if let Some((cid, rest)) = desc.cab_node.or_else(|| model.and_then(|m| m.cab_node)) {
                let rock = Mat3x4::rotation_x(desc.rock_x)
                    .mul_mat(&Mat3x4::rotation_y(desc.rock_y))
                    .mul_mat(&rest);
                veh_ov.set_matrix(graph, cid, rock);
            }
            if desc.switch_overrides.is_empty()
                && let Some(m) = model
            {
                for &sid in &m.headlight_switches {
                    veh_ov.set_switch(graph, sid, i32::from(desc.headlights_on));
                }
                for &sid in &m.brake_switches {
                    veh_ov.set_switch(graph, sid, i32::from(desc.brakes_on));
                }
            }
        }
        for &(raw_sid, slot) in desc.switch_overrides {
            veh_ov.set_switch(graph, raw_sid, slot);
        }
        for &(nid, hidden) in desc.hidden_overrides {
            veh_ov.set_hidden(nid, hidden);
        }
        for &(nid, mat) in desc.matrix_overrides {
            veh_ov.set_matrix(graph, nid, mat);
        }

        let mut veh_opts = *opts;
        veh_opts.material_caps.quality_level = usize::try_from(desc.sub_model).unwrap_or(0);
        let layered = LayeredOverrides {
            base: base_overrides,
            top: Some(&veh_ov),
        };
        let casters = collect_subtree_shadow_casters_with_overrides(
            graph,
            layered,
            desc.body_node,
            &desc.visual_world_mat,
            ortho_planes,
            lod_cam,
            1.0,
        );
        if casters.packets.is_empty() {
            return None;
        }
        let vis = shadow_casters_to_visibility_frame(&casters.packets, light_view);
        Some(compile_scene_draws_with_overrides(
            graph,
            layered,
            &vis,
            None,
            &[],
            &[],
            &[],
            None,
            &veh_opts,
            |c| assets.palette_for_cluster(c),
            |c, idx| assets.tex_meta(c, idx),
            |c, idx| assets.mask_dims(c, idx),
        ))
    }

    /// Compiles and submits one world vehicle into an active shadow pass (`CSM` or `ShadowSpot`).
    #[allow(clippy::too_many_arguments)]
    pub fn render_world_vehicle_shadow_with_overrides(
        &self,
        submitter: &mut SceneSubmitter,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        base_overrides: &SceneOverrides,
        desc: &WorldVehicleRenderDesc<'_>,
        ortho_planes: &[Plane; 6],
        lod_cam: &VisibilityCamera,
        light_view: PortalViewState,
        opts: &DrawCompileOptions,
        vfs: Option<&dyn Vfs>,
    ) -> Result<usize, RenderError> {
        let Some(compiled) = self.compile_world_vehicle_shadow_with_overrides(
            assets,
            graph,
            base_overrides,
            desc,
            ortho_planes,
            lod_cam,
            light_view,
            opts,
        ) else {
            return Ok(0);
        };
        submitter.submit_compiled_shadow_frame(engine, assets, graph, &compiled, vfs)
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_vehicle_subtree_and_shadow(
        &self,
        submitter: &mut SceneSubmitter,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        root: NodeId,
        instance_world: &Mat3x4,
        shadow_bounds: Option<(Vec3, Vec3)>,
        shadow_z_local: Option<f32>,
        shadow_ground_plane: Option<(Vec3, Vec3)>,
        shadow_mesh_verts: Option<&[Vertex3D]>,
        camera: &VisibilityCamera,
        extra_lights: &[SceneLightDesc],
        glares: &[GlareEmitterDesc],
        opts: &DrawCompileOptions,
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
    ) -> Result<SceneSubmitStats, RenderError> {
        self.submit_vehicle_subtree_and_shadow_with_overrides(
            submitter,
            engine,
            assets,
            graph,
            LayeredOverrides::empty(),
            root,
            instance_world,
            shadow_bounds,
            shadow_z_local,
            shadow_ground_plane,
            shadow_mesh_verts,
            camera,
            extra_lights,
            glares,
            opts,
            params,
            vfs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn submit_vehicle_subtree_and_shadow_with_overrides(
        &self,
        submitter: &mut SceneSubmitter,
        engine: &mut RenderEngine,
        assets: &mut SceneAssetBank,
        graph: &SceneGraph,
        overrides: LayeredOverrides<'_>,
        root: NodeId,
        instance_world: &Mat3x4,
        shadow_bounds: Option<(Vec3, Vec3)>,
        shadow_z_local: Option<f32>,
        shadow_ground_plane: Option<(Vec3, Vec3)>,
        shadow_mesh_verts: Option<&[Vertex3D]>,
        camera: &VisibilityCamera,
        extra_lights: &[SceneLightDesc],
        glares: &[GlareEmitterDesc],
        opts: &DrawCompileOptions,
        params: &FrameRenderParams,
        vfs: Option<&dyn Vfs>,
    ) -> Result<SceneSubmitStats, RenderError> {
        let mut local_cam = *camera;
        local_cam.view_mat = instance_world.mul_mat(&camera.view_mat);
        let mut vis =
            collect_visible_interpolated_with_overrides(graph, overrides, root, &local_cam, 1.0);
        if vis.packets.is_empty() && glares.is_empty() {
            return Ok(SceneSubmitStats::default());
        }

        for v in &mut vis.views {
            v.cam_view_mat = camera.view_mat;
            v.mvp_mat = v.model_mat.mul_mat(&camera.view_mat).mul_mat(&v.proj_mat);
        }
        for pkt in &mut vis.packets {
            pkt.world_mat = pkt.world_mat.mul_mat(instance_world);
        }
        for gl in &mut vis.global_lights {
            gl.world_mat = gl.world_mat.mul_mat(instance_world);
        }
        for sl in &mut vis.scoped_lights {
            sl.world_mat = sl.world_mat.mul_mat(instance_world);
        }

        // Draw ground shadow BEFORE the vehicle mesh (at the live wheel-contact plane) so tires
        // always render cleanly on top of the shadow and never appear sliced/sunken into asphalt.
        let mut shadow_batches = 0usize;
        if let (Some((bmin, bmax)), Some(trucks_clu)) = (shadow_bounds, self.trucks_cluster) {
            let root_view = PortalViewState::from_camera(camera);
            let dev_vp = root_view.to_device_viewport(&root_view, params.win_rect);
            let (view_4x4, _) =
                build_d3d_camera_matrices(&camera.view_mat, &camera.proj_mat, camera.near_z, None);
            let pal = assets.palette_for_cluster(trucks_clu);
            let fog_scope = ScopedFogAmbient {
                fog_start: camera.fog_start,
                fog_end: camera.fog_end,
                fog_palette_idx: camera.fog_palette_idx,
                ambient: camera.ambient,
            };
            let fog_amb = compile_fog_ambient(&fog_scope, &pal);
            let mut st_sh = build_named_material_draw_state(
                engine,
                assets,
                graph,
                trucks_clu,
                "effect_Shadow",
                false,
                [0.0, 0.0, 0.0, 0.55],
                CullMode::None,
                &dev_vp,
                view_4x4,
                &fog_amb,
                &[],
                params,
                vfs,
            );
            st_sh.alpha_blend_enable = true;
            st_sh.z_write_enable = false;
            if let Some(mesh_verts) = shadow_mesh_verts
                && mesh_verts.len() >= 3
            {
                if engine.draw_3d(&st_sh, mesh_verts, None).is_ok() {
                    shadow_batches += 1;
                }
            } else {
                let (corners, shadow_normal) = if let Some(gp) = shadow_ground_plane {
                    let n = if gp.1.length() > 1e-4 && gp.1.z > 0.25 {
                        gp.1.normalized()
                    } else {
                        Vec3::new(0.0, 0.0, 1.0)
                    };
                    (
                        project_vehicle_shadow_quad(bmin, bmax, instance_world, (gp.0, n)),
                        [n.x, n.y, n.z],
                    )
                } else {
                    let pad_x = 0.45f32;
                    let pad_y = 0.55f32;
                    let sx0 = bmin.x - pad_x;
                    let sx1 = bmax.x + pad_x;
                    let sy0 = bmin.y - pad_y;
                    let sy1 = bmax.y + pad_y;
                    let sz = shadow_z_local.unwrap_or(bmin.z + 0.025);
                    (
                        [
                            Vec3::new(sx0, sy0, sz).transform_point(instance_world),
                            Vec3::new(sx1, sy0, sz).transform_point(instance_world),
                            Vec3::new(sx1, sy1, sz).transform_point(instance_world),
                            Vec3::new(sx0, sy1, sz).transform_point(instance_world),
                        ],
                        [0.0, 0.0, 1.0],
                    )
                };
                let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
                let shadow_verts: [Vertex3D; 4] = core::array::from_fn(|i| {
                    Vertex3D::from_f32_color(
                        [corners[i].x, corners[i].y, corners[i].z],
                        shadow_normal,
                        [1.0, 1.0, 1.0, 0.68],
                        uvs[i],
                        uvs[i],
                    )
                });
                if engine
                    .draw_3d(&st_sh, &shadow_verts, Some(&[0, 1, 2, 0, 2, 3]))
                    .is_ok()
                {
                    shadow_batches += 1;
                }
            }
        }

        let compiled = compile_scene_draws_with_overrides(
            graph,
            overrides,
            &vis,
            None,
            &[],
            glares,
            extra_lights,
            None,
            opts,
            |c| assets.palette_for_cluster(c),
            |c, idx| assets.tex_meta(c, idx),
            |c, idx| assets.mask_dims(c, idx),
        );
        let mut result =
            submitter.submit_compiled_frame(engine, assets, graph, &vis, &compiled, params, vfs);
        if let Ok(stats) = &mut result {
            stats.batches_submitted += shadow_batches;
        }
        result
    }
}

/// Projects a vehicle's world-space AABB footprint horizontally onto an arbitrary ground plane
/// `(ground_point, ground_normal)` (`normal.z > 0.25`) lifted by `+0.035 * normal` so the shadow
/// stays flush on asphalt even when the vehicle rolls onto its side or pitches on a slope.
#[must_use]
pub fn project_vehicle_shadow_quad(
    bmin: Vec3,
    bmax: Vec3,
    instance_world: &Mat3x4,
    ground_plane: (Vec3, Vec3),
) -> [Vec3; 4] {
    let (gp, raw_n) = ground_plane;
    let gn = if raw_n.length() > 1e-4 && raw_n.z > 0.25 {
        raw_n.normalized()
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    let m = &instance_world.m;
    let fwd_xy = Vec3::new(m[3], m[4], 0.0);
    let fwd = if fwd_xy.length() > 0.1 {
        fwd_xy.normalized()
    } else {
        let up_xy = Vec3::new(m[6], m[7], 0.0);
        if up_xy.length() > 0.1 {
            up_xy.normalized()
        } else {
            Vec3::new(0.0, 1.0, 0.0)
        }
    };
    let right = Vec3::new(fwd.y, -fwd.x, 0.0);

    let mut min_r = f32::INFINITY;
    let mut max_r = f32::NEG_INFINITY;
    let mut min_f = f32::INFINITY;
    let mut max_f = f32::NEG_INFINITY;
    for &lx in &[bmin.x, bmax.x] {
        for &ly in &[bmin.y, bmax.y] {
            for &lz in &[bmin.z, bmax.z] {
                let p = Vec3::new(lx, ly, lz).transform_point(instance_world);
                let r = p.x * right.x + p.y * right.y;
                let f = p.x * fwd.x + p.y * fwd.y;
                min_r = min_r.min(r);
                max_r = max_r.max(r);
                min_f = min_f.min(f);
                max_f = max_f.max(f);
            }
        }
    }
    let r0 = min_r - 0.45;
    let r1 = max_r + 0.45;
    let f0 = min_f - 0.55;
    let f1 = max_f + 0.55;

    let inv_nz = 1.0 / gn.z.max(0.25);
    let lift = 0.035f32;
    let project_xy = |r: f32, f: f32| -> Vec3 {
        let x = right.x * r + fwd.x * f;
        let y = right.y * r + fwd.y * f;
        let z = gp.z - (gn.x * (x - gp.x) + gn.y * (y - gp.y)) * inv_nz;
        Vec3::new(x + gn.x * lift, y + gn.y * lift, z + gn.z * lift)
    };
    [
        project_xy(r0, f0),
        project_xy(r1, f0),
        project_xy(r1, f1),
        project_xy(r0, f1),
    ]
}

/// Retail `TreeRender` / `Med_Sound_PlayAt` (`src/engine/media.cpp:2695-2716`):
/// maps procedural tree `flags` (`k = (flags >> 8) & 15`) to `(use_shadtree1, height_scale)`
/// (`0, 4 => shadtree0 (false)`; `1, 2, 3, 5, 6+ => shadtree1 (true)`).
#[must_use]
pub const fn retail_tree_shadow_spec(tree_flags: u32) -> (bool, f32) {
    match (tree_flags >> 8) & 15 {
        0 => (false, 0.50),
        1 => (true, 0.75),
        2 => (true, 2.0 / 3.0),
        3 => (true, 0.80),
        4 => (false, 0.80),
        5 => (true, 0.55),
        _ => (true, 1.00),
    }
}

/// Emits a ground-conforming retail tree shadow quad (`Shadow_Attach` +
/// `Obj_BillboardDraw`, `src/engine/media.cpp:3684-3690, 4725-4766`) into `out`.
pub fn append_tree_shadow_quad(
    out: &mut Vec<Vertex3D>,
    ground_pos: Vec3,
    ground_normal: Vec3,
    size: f32,
    sway_xy: [f32; 2],
    sky_rgb: [f32; 3],
    brightness: f32,
) {
    if !size.is_finite() || size <= 0.1 {
        return;
    }
    let n = if ground_normal.length_sq() > 1e-4 && ground_normal.z > 0.2 {
        ground_normal.normalized()
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    let alpha = sky_rgb[0].max(sky_rgb[1]).max(sky_rgb[2]).clamp(0.0, 0.80);
    if alpha <= 0.02 {
        return;
    }
    // Retail `Shadow_Attach`: `axis_a = (0, 1, 0) x n`, `axis_b = n x axis_a`.
    let raw_a = Vec3::new(n.z, 0.0, -n.x);
    let axis_a = if raw_a.length_sq() > 1e-4 {
        raw_a.normalized()
    } else {
        Vec3::new(1.0, 0.0, 0.0)
    };
    let raw_b = n.cross(axis_a);
    let axis_b = if raw_b.length_sq() > 1e-4 {
        raw_b.normalized()
    } else {
        Vec3::new(0.0, 1.0, 0.0)
    };
    let half = size * 0.5;
    let a = axis_a * half;
    let b = axis_b * half;
    let sx = if sway_xy[0].is_finite() {
        sway_xy[0] * 0.75
    } else {
        0.0
    };
    let sy = if sway_xy[1].is_finite() {
        sway_xy[1] * 0.75
    } else {
        0.0
    };
    let p = ground_pos + n * 0.10 - axis_a * sx - axis_b * sy;
    let rgb = brightness.clamp(0.0, 1.0);
    let col = [rgb, rgb, rgb, alpha];
    let v0 = p - a + b;
    let v1 = p - a - b;
    let v2 = p + a + b;
    let v3 = p + a - b;
    let mk = |pt: Vec3, uv: [f32; 2]| {
        Vertex3D::from_f32_color([pt.x, pt.y, pt.z], [n.x, n.y, n.z], col, uv, uv)
    };
    out.extend_from_slice(&[
        mk(v0, [0.0, 1.0]),
        mk(v1, [0.0, 0.0]),
        mk(v2, [1.0, 1.0]),
        mk(v1, [0.0, 0.0]),
        mk(v3, [1.0, 0.0]),
        mk(v2, [1.0, 1.0]),
    ]);
}

// ============================================================================

/// Computes the exact rendered local AABB of a vehicle model by reusing `collect_visible`
/// from an unobstructed probe camera so `Instance` wheels, `TransformGroup`s, `VertexGroup2`s,
/// `Switch`es, and `Lod`s all match the exact GPU-submitted transforms.
fn compute_subtree_local_aabb(graph: &SceneGraph, root: NodeId) -> (Vec3, Vec3) {
    let probe_cam = VisibilityCamera {
        view_mat: Mat3x4::translation(Vec3::new(0.0, 45.0, -2.0)),
        proj_mat: crate::scene_submit::build_perspective_proj(1.5, 1.125, false, Some(1.0)),
        near_z: 0.5,
        far_z: 200.0,
        viewport_width: 640,
        viewport_height: 480,
        has_d3d_device: true,
        ..VisibilityCamera::default()
    };
    let vis = collect_visible(graph, root, &probe_cam);
    let mut min_v = Vec3::new(f32::INFINITY, f32::INFINITY, f32::INFINITY);
    let mut max_v = Vec3::new(f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for pkt in &vis.packets {
        if pkt.kind != openkor_scene::DrawPacketKind::Mesh {
            continue;
        }
        let Some(vg_id) = pkt.active_vertex_group else {
            continue;
        };
        let Some(vg_node) = graph.node(vg_id) else {
            continue;
        };
        let verts = match &vg_node.kind {
            openkor_scene::SceneNodeKind::VertexGroup1 { vertices, .. }
            | openkor_scene::SceneNodeKind::VertexGroup2 { vertices, .. } => vertices.as_slice(),
            _ => continue,
        };
        let Some(mesh_node) = graph.node(pkt.node) else {
            continue;
        };
        let mut include = |idx: i32| {
            if let Ok(u) = usize::try_from(idx)
                && let Some(v) = verts.get(u)
            {
                let p = Vec3::new(v.pos[0], v.pos[1], v.pos[2]).transform_point(&pkt.world_mat);
                if p.x.is_finite() && p.y.is_finite() && p.z.is_finite() {
                    min_v.x = min_v.x.min(p.x);
                    min_v.y = min_v.y.min(p.y);
                    min_v.z = min_v.z.min(p.z);
                    max_v.x = max_v.x.max(p.x);
                    max_v.y = max_v.y.max(p.y);
                    max_v.z = max_v.z.max(p.z);
                }
            }
        };
        if let openkor_scene::SceneNodeKind::Mesh { faces, .. } = &mesh_node.kind {
            match faces {
                openkor_formats::b3d::B3dMeshFaces::Polygons(polys) => {
                    for f in polys {
                        for fv in &f.vertices {
                            if let Ok(idx) = i32::try_from(fv.index) {
                                include(idx);
                            }
                        }
                    }
                }
                openkor_formats::b3d::B3dMeshFaces::Triangles(tris) => {
                    for t in tris {
                        for idx in t.indices {
                            include(idx);
                        }
                    }
                }
            }
        }
    }
    if !min_v.x.is_finite() || !max_v.x.is_finite() {
        return (Vec3::new(-1.2, -3.0, -0.7), Vec3::new(1.2, 3.0, 2.2));
    }
    (min_v, max_v)
}
