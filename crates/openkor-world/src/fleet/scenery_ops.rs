use crate::catalog::CarCatalog;
use crate::host::{HostNodeHandle, SceneFxEvent, SceneHost};
use crate::ids::{ModelId, MoverId};
use crate::moving_bodies::{DamageProgress, plane_set_with_point};
use crate::scenery::{
    CarPartSelectAction, PartReleaseAction, SlotConstructAction, encode_scenery_car_res156,
    scenery_hit_debris, scenery_hit_impact, scenery_step_damping,
};
use crate::v3;
use openkor_formats::cp1251::encode_cp1251;
use openkor_math::Mat3x4;

use super::registry::MoverFleet;
use super::types::{DamageSlot, PackedSceneryResource};

impl MoverFleet {
    // -----------------------------------------------------------------------
    // Scenery Setup, Hit, Damping, Run Steps & Resource Packing (`scenery.cpp`)
    // -----------------------------------------------------------------------

    /// Mirrors `Parked_Setup` (`src/truck/scenery.cpp:1162-1223`).
    pub fn parked_setup<H: SceneHost>(
        &mut self,
        id: MoverId,
        model_id: ModelId,
        parked_mode: i32,
        catalog: &CarCatalog,
        host: &mut H,
    ) -> bool {
        let Some(model_idx) = model_id.catalog_index() else {
            return false;
        };
        let Some(desc) = catalog.models.records.get(model_idx) else {
            return false;
        };

        let host_node = {
            let Some(b) = self.get_mut(id) else {
                return false;
            };
            b.scenery.parked_mode = parked_mode;
            b.scenery.slot_3568 = 1;
            b.scenery.model_id = Some(model_id);
            b.item.flags_1196 = (b.item.flags_1196 | 2) & !1;
            b.move_mode = 3;
            let r = b.item.mat692.m;
            b.item.mass = desc.mass;
            b.item.center_3436 = [
                (f64::from(r[3]) * f64::from(desc.center[1])
                    + f64::from(r[6]) * f64::from(desc.center[2])
                    + f64::from(desc.center[0]) * f64::from(r[0])
                    + f64::from(r[9])) as f32,
                (f64::from(r[4]) * f64::from(desc.center[1])
                    + f64::from(r[1]) * f64::from(desc.center[0])
                    + f64::from(r[7]) * f64::from(desc.center[2])
                    + f64::from(r[10])) as f32,
                (f64::from(r[5]) * f64::from(desc.center[1])
                    + f64::from(r[2]) * f64::from(desc.center[0])
                    + f64::from(r[8]) * f64::from(desc.center[2])
                    + f64::from(r[11])) as f32,
            ];
            b.item.scale_f400 = desc.model_param();
            b.item.inertia_v404 = desc.inertia;
            b.item.inertia_3288 = desc.inertia;
            // Retail `Car52b7c0_Construct` passes `desc->dampParam` to `Body58b5b0_Construct`.
            b.item.bounce_1424 = desc.damp_param();
            b.first_pts.clear();
            b.first_vals.clear();
            let n_a = desc.num_pts_a.clamp(0, 20) as usize;
            for pt in &desc.pts_a[..n_a] {
                let p = [
                    (f64::from(pt[1]) * f64::from(r[3])
                        + f64::from(r[0]) * f64::from(pt[0])
                        + f64::from(pt[2]) * f64::from(r[6])
                        + f64::from(r[9])) as f32,
                    (f64::from(pt[1]) * f64::from(r[4])
                        + f64::from(r[1]) * f64::from(pt[0])
                        + f64::from(r[7]) * f64::from(pt[2])
                        + f64::from(r[10])) as f32,
                    (f64::from(pt[1]) * f64::from(r[5])
                        + f64::from(r[8]) * f64::from(pt[2])
                        + f64::from(r[2]) * f64::from(pt[0])
                        + f64::from(r[11])) as f32,
                ];
                b.first_pts.push(p);
                b.first_vals.push(0);
            }
            b.active_pts.clear();
            b.active_flags.clear();
            let n_b = desc.num_pts_b.clamp(0, 4) as usize;
            for pt in &desc.pts_b[..n_b] {
                let p = [
                    (f64::from(pt[2]) * f64::from(r[6])
                        + f64::from(r[0]) * f64::from(pt[0])
                        + f64::from(r[3]) * f64::from(pt[1])
                        + f64::from(r[9])) as f32,
                    (f64::from(r[4]) * f64::from(pt[1])
                        + f64::from(pt[0]) * f64::from(r[1])
                        + f64::from(r[7]) * f64::from(pt[2])
                        + f64::from(r[10])) as f32,
                    (f64::from(pt[1]) * f64::from(r[5])
                        + f64::from(r[8]) * f64::from(pt[2])
                        + f64::from(pt[0]) * f64::from(r[2])
                        + f64::from(r[11])) as f32,
                ];
                b.active_pts.push(p);
                // Retail `Points_Add(second=1)` initializes all `pts_b` as active (`1`).
                b.active_flags.push(1);
            }
            b.local_planes.clear();
            let n_pl = desc.num_planes.clamp(0, 20) as usize;
            for pl in &desc.planes[..n_pl] {
                b.local_planes.push(plane_set_with_point(*pl));
            }
            b.contact_mode_3588 = 0;
            b.item.host_node
        };

        self.update_planes(id);
        let root = if host_node.is_null() {
            HostNodeHandle::NULL
        } else {
            host.node_root(host_node)
        };
        let local = if host_node.is_null() {
            Mat3x4::IDENTITY
        } else {
            host.node_get_local_matrix(host_node)
        };
        if let Some(b) = self.get_mut(id) {
            if !root.is_null() {
                b.item.room = root;
            }
            b.item.mat500 = b.item.mat740.mul_mat(&local);
            b.item.mat596 = b.item.mat500.inverse();
        }
        self.probe_ground(id, true, host);
        if let Some(b) = self.get_mut(id) {
            b.item.vel = [0.0; 3];
            b.item.local_spin = [0.0; 3];
            b.item.world_spin = [0.0; 3];
            b.sync_placement_radii();
            b.invalidate_modern_hull();
        }
        self.save_state(id);
        self.make_out(id, host);
        true
    }

    /// Mirrors `Car_SetModel` (`src/truck/scenery.cpp:1058-1086`, `body_type_392 = 1`).
    pub fn car_set_model<H: SceneHost>(
        &mut self,
        id: MoverId,
        model_id: ModelId,
        sub_slot: i32,
        catalog: &CarCatalog,
        host: &mut H,
    ) -> bool {
        let Some(model_idx) = model_id.catalog_index() else {
            return false;
        };
        let Some(desc) = catalog.models.records.get(model_idx) else {
            return false;
        };
        let host_node = {
            let Some(b) = self.get_mut(id) else {
                return false;
            };
            b.scenery.slot_3568 = model_id.raw();
            b.scenery.slot_3572 = sub_slot;
            b.scenery.model_id = Some(model_id);
            b.item.body_type_392 = 1;
            b.item.mass = desc.mass;
            let r = b.item.mat692.m;
            b.item.center_3436 = [
                (f64::from(r[6]) * f64::from(desc.center[2])
                    + f64::from(r[3]) * f64::from(desc.center[1])
                    + f64::from(desc.center[0]) * f64::from(r[0])
                    + f64::from(r[9])) as f32,
                (f64::from(r[7]) * f64::from(desc.center[2])
                    + f64::from(r[1]) * f64::from(desc.center[0])
                    + f64::from(r[4]) * f64::from(desc.center[1])
                    + f64::from(r[10])) as f32,
                (f64::from(r[8]) * f64::from(desc.center[2])
                    + f64::from(r[2]) * f64::from(desc.center[0])
                    + f64::from(r[5]) * f64::from(desc.center[1])
                    + f64::from(r[11])) as f32,
            ];
            b.item.scale_f400 = desc.model_param();
            b.item.inertia_v404 = desc.inertia;
            b.item.inertia_3288 = desc.inertia;
            b.item.bounce_1424 = desc.damp_param();
            b.item.friction_1428 = desc.damp_param();
            b.item.host_node
        };

        let root = if host_node.is_null() {
            HostNodeHandle::NULL
        } else {
            host.node_root(host_node)
        };
        let local = if host_node.is_null() {
            Mat3x4::IDENTITY
        } else {
            host.node_get_local_matrix(host_node)
        };
        if let Some(b) = self.get_mut(id) {
            if !root.is_null() {
                b.item.room = root;
            }
            b.item.mat500 = b.item.mat740.mul_mat(&local);
            b.item.mat596 = b.item.mat500.inverse();
            b.item.vel = [0.0; 3];
            b.item.local_spin = [0.0; 3];
            b.item.world_spin = [0.0; 3];
            b.sync_placement_radii();
            b.invalidate_modern_hull();
        }
        self.save_state(id);
        self.make_out(id, host);
        true
    }

    /// Mirrors `ParkedCar_Destroy` (`scenery.cpp:1096-1113`, `i392 == 1`, keys
    /// `(slot_3568, slot_3572)`, unconditional `Resources_SetData`).
    #[must_use]
    pub fn pack_parked_car_resource(
        &self,
        id: MoverId,
        room_name: &str,
        catalog: &CarCatalog,
    ) -> Option<PackedSceneryResource> {
        let b = self.get(id)?;
        let groups = catalog.models.class_groups();
        let room_cp = encode_cp1251(room_name);
        let model_cp = encode_cp1251(&b.scenery.node_name);
        let (key, payload) = encode_scenery_car_res156(
            b.scenery.slot_3568,
            b.scenery.slot_3572,
            &groups,
            b.item.net_slave_372,
            b.item.state_1200,
            b.item.vel,
            b.item.local_spin,
            b.item.mat500.m,
            &room_cp,
            &model_cp,
        );
        Some(PackedSceneryResource {
            key,
            cluster_name: b.scenery.resource_cluster_name.clone(),
            payload,
            only_if_existing: false,
        })
    }

    /// Mirrors `Scenery_Destroy` (`scenery.cpp:830-851`, `i392 == 2`, keys
    /// `(model_id, parked_mode)`, conditional save only when resource exists).
    #[must_use]
    pub fn pack_scenery_body_resource(
        &self,
        id: MoverId,
        room_name: &str,
        catalog: &CarCatalog,
    ) -> Option<PackedSceneryResource> {
        let b = self.get(id)?;
        let model_idx = b.scenery.model_id?.raw();
        let groups = catalog.models.class_groups();
        let room_cp = encode_cp1251(room_name);
        let model_cp = encode_cp1251(&b.scenery.node_name);
        let (key, payload) = encode_scenery_car_res156(
            model_idx,
            b.scenery.parked_mode,
            &groups,
            b.item.net_slave_372,
            b.item.state_1200,
            b.item.vel,
            b.item.local_spin,
            b.item.mat500.m,
            &room_cp,
            &model_cp,
        );
        Some(PackedSceneryResource {
            key,
            cluster_name: b.scenery.resource_cluster_name.clone(),
            payload,
            only_if_existing: true,
        })
    }

    /// Mirrors `Scenery_Hit` (`src/truck/scenery.cpp:1120-1148`):
    /// skips remote-owned (`net_slave_372 != 0`) or undamageable bodies, advances
    /// damage stages 1..=3 + corner stage 2 in place without per-stage heap
    /// allocations, updates switch nodes via [`SceneHost::switch_select`], and
    /// emits [`SceneFxEvent::DebrisBurst`] (does NOT touch `SparksPool`).
    pub fn scenery_hit<H: SceneHost>(
        &mut self,
        id: MoverId,
        hit_pt: [f32; 3],
        impulse: [f32; 3],
        host: &mut H,
    ) -> bool {
        let Some((stages, switches, burst_inputs)) = self.get_mut(id).and_then(|b| {
            if b.item.net_slave_372 != 0 || b.damage_slots.is_empty() {
                return None;
            }
            let stages = scenery_hit_impact(impulse, b.item.mass, hit_pt, &b.item.mat596)?;
            let mut cnt = 0_i32;
            let mut fin = 0_i32;
            let mut switches: [(HostNodeHandle, i32); 4] = [(HostNodeHandle::NULL, 0); 4];
            let mut switch_count = 0usize;
            let mut advance_stage = |slots: &mut [DamageSlot], stage_idx: usize, k: f32| {
                if let Some(slot) = slots.get_mut(stage_idx) {
                    let mut single = [slot.progress];
                    if DamageProgress::advance_indexed(&mut single, 0, k, &mut cnt, &mut fin) {
                        slot.progress = single[0];
                        if !slot.switch_node.is_null() && switch_count < switches.len() {
                            switches[switch_count] = (slot.switch_node, slot.progress.step);
                            switch_count += 1;
                        }
                    }
                }
            };
            if stages.apply_stages_1_to_3 {
                for stage_idx in 1..=3 {
                    advance_stage(&mut b.damage_slots, stage_idx, stages.stage_1_to_3_k);
                }
            }
            if stages.apply_stage_2_corner {
                advance_stage(&mut b.damage_slots, 2, stages.stage_2_corner_k);
            }
            if cnt == 0 {
                return None;
            }
            Some((
                stages,
                (switches, switch_count),
                (
                    cnt,
                    fin,
                    b.item.local_spin,
                    b.item.vel,
                    b.item.mat500,
                    b.item.q912.normal,
                ),
            ))
        }) else {
            return false;
        };

        let (sw_arr, sw_len) = switches;
        for &(sw_node, step) in &sw_arr[..sw_len] {
            host.switch_select(sw_node, step, false);
        }
        let (cnt, fin, spin, vel, mat500, nrm) = burst_inputs;
        let burst = scenery_hit_debris(cnt, fin, stages.local_hit, spin, vel, &mat500);
        host.on_fx_event(SceneFxEvent::DebrisBurst {
            pos: v3(hit_pt),
            normal: nrm,
            vel: v3(burst.vel),
            size: burst.speed,
            count: burst.count,
            speed: burst.size,
            kind: 1,
        });
        true
    }

    /// Mirrors `Sr32_Run` (`src/truck/scenery.cpp:1351-1416`):
    /// checks per-entity `net_slave_372 != 0` (`i372`), runs lying/ground or fly,
    /// damps spin when moving, settles body, and finishes with `item_rest`.
    pub fn run_scenery_step<H: SceneHost>(
        &mut self,
        id: MoverId,
        with_checks: bool,
        tag_prefix: &str,
        host: &mut H,
    ) {
        let Some((mat500, is_slave)) = self
            .get(id)
            .map(|b| (b.item.mat500, b.item.net_slave_372 != 0))
        else {
            return;
        };
        if with_checks {
            self.check_frame_validity(id, &mat500, tag_prefix, 0, host);
        }
        if is_slave {
            self.frame_moving_item(id, host);
            return;
        }
        self.save_state(id);
        if with_checks {
            self.update_lying(id, host);
            self.ground_step(id, 0.0, host);
        } else {
            self.moving_item_fly(id, host);
        }
        let dt = host.frame_time();
        if let Some(b) = self.get_mut(id) {
            if b.item.flags_892 != 0 {
                let (out_spin, out_turn) = scenery_step_damping(
                    b.item.local_spin,
                    b.item.inertia_v404,
                    &b.item.mat500,
                    dt,
                );
                b.item.local_spin = out_spin;
                b.item.world_spin = out_turn;
            }
            if with_checks {
                b.contact_mode_3588 = 0;
            }
            b.item.flags_896 = b.item.flags_892 as i32;
            b.item.flags_892 &= 0xFA;
        }
        self.item_apply_84(id, dt as f32, 0, host);
        if let Some(b) = self.get_mut(id) {
            let moving = i32::from(b.item.flags_896 != 0 || b.item.flags_892 != 0);
            b.item.flags_900 = b.item.flags_892;
            b.item.flags_896 = moving;
        }
        if with_checks && let Some(m) = self.get(id).map(|b| b.item.mat500) {
            self.check_frame_validity(id, &m, tag_prefix, 1, host);
        }
        self.item_rest(id, host);
        if with_checks && let Some(m) = self.get(id).map(|b| b.item.mat500) {
            self.check_frame_validity(id, &m, tag_prefix, 2, host);
        }
    }

    pub fn ftree_run<H: SceneHost>(&mut self, id: MoverId, host: &mut H) {
        self.run_scenery_step(id, true, "_FTree::run", host);
    }

    /// Retail `MovingItem_FindTreeContactVel` (`src/truck/startup.cpp:1429`):
    /// returns the pre-bounce velocity (`saved_vel_452`) of the first neighbour slot
    /// within squared distance `threshold` (`1000.0`).
    #[must_use]
    pub fn find_tree_contact_vel(&self, id: MoverId, threshold: f32) -> Option<[f32; 3]> {
        let b = self.get(id)?;
        for i in 0..6 {
            if let Some(slot) = b.item.contact_slots[i]
                && b.item.slot_dist_sq[i] < threshold
                && let Some(other) = self.get(slot)
            {
                return Some(other.item.saved_vel_452);
            }
        }
        None
    }

    pub fn trash_box_run<H: SceneHost>(&mut self, id: MoverId, host: &mut H) {
        self.run_scenery_step(id, true, "_TrashBox::run", host);
    }

    pub fn scenery_run<H: SceneHost>(&mut self, id: MoverId, host: &mut H) {
        self.run_scenery_step(id, false, "_Scenery::run", host);
    }

    /// Mirrors `Slot_Construct` (`scenery.cpp:121`), updating the body's active collision column
    /// and returning `(model_idx, action)` for host `CarCollisionRow` texture-cluster acquire.
    pub fn slot_construct(&mut self, id: MoverId) -> Option<(i32, SlotConstructAction)> {
        let model_idx = self.get(id)?.scenery.model_id?.raw();
        let action = self.collision_slots.construct_slot(model_idx);
        if let Some(b) = self.get_mut(id) {
            b.scenery.collision_col = action.col;
        }
        Some((model_idx, action))
    }

    /// Mirrors `CarPart_Select` (`scenery.cpp:314`), updating the body's active
    /// column and returning the exact [`CarPartSelectAction`] for host model sync.
    pub fn car_part_select(
        &mut self,
        id: MoverId,
        mode: i32,
        target_col: i32,
    ) -> Option<CarPartSelectAction> {
        let (model_idx, old_col) = {
            let b = self.get(id)?;
            (b.scenery.model_id?.raw(), b.scenery.collision_col)
        };
        let action = self
            .collision_slots
            .select_part(model_idx, old_col, mode, target_col);
        if let Some(b) = self.get_mut(id) {
            b.scenery.collision_col = action.new_col;
        }
        Some(action)
    }

    /// Mirrors `Part_Release` (`scenery.cpp:674`), returning the exact
    /// [`PartReleaseAction`] for host model release.
    pub fn part_release(&mut self, id: MoverId) -> Option<PartReleaseAction> {
        let (model_idx, col) = {
            let b = self.get(id)?;
            (b.scenery.model_id?.raw(), b.scenery.collision_col)
        };
        Some(self.collision_slots.release_part(model_idx, col))
    }
}
