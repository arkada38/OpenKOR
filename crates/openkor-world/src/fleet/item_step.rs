use crate::host::{HostNodeHandle, SceneHost, SceneKnockOverCmd, SceneQueryHit, SceneQueryKind};
use crate::ids::MoverId;
use crate::moving_items::{
    CarrierSlot, ItemSettleBranch, MovingItemFrameCarriedInput, item_knock_over_impact,
    item_knock_over_probe, item_knock_over_tilt, moving_item_frame_carried,
    moving_item_frame_timeout_drag, moving_item_settle, moving_item_step_contact_gate,
    moving_item_step_ground_pushout, moving_item_step_history_unwind, moving_item_step_pose,
    points_below_plane,
};
use crate::object_ids::check_point_xy_out_of_box;
use crate::{arr3, v3};
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::collision_solver::{
    CollisionSolverMode, StaticWallContactInput, VEHICLE_WALL_FRICTION, VEHICLE_WALL_RESTITUTION,
    solve_static_wall_contact,
};

use super::registry::MoverFleet;
use super::types::{AXIS_UP, HIT_WAKE_BIAS, HIT_WAKE_SCALE, MoverKind, raw_world_to_local_spin};

/// Retail `MovingItem_Step` rail slope threshold (`0.7`, `0x3FE6666666666666`).
const STEP_RAIL_MIN_NORMAL_Z: f64 = f64::from_bits(0x3FE6_6666_6666_6666);
const HIT_WAKE_CAP: f64 = f64::from_bits(0x3FE0_0000_0000_0000); // 0.5

impl MoverFleet {
    /// Default vcall 41 (`on_hit`) handler: queues `VehicleBody` hits in `pending_vehicle_hits`
    /// and dispatches scenery hits directly.
    pub(super) fn default_on_hit<H: SceneHost>(
        &mut self,
        hit_id: MoverId,
        pt: Vec3,
        imp: Vec3,
        host: &mut H,
    ) {
        if self
            .get(hit_id)
            .is_some_and(|b| b.kind == MoverKind::VehicleBody)
        {
            self.pending_vehicle_hits.push((hit_id, pt, imp));
        } else {
            self.scenery_hit(hit_id, arr3(pt), arr3(imp), host);
        }
    }

    /// Mirrors `MovingItem_BodyContact` (`moving_items.cpp:1580-1634`) with default deferred hit dispatch.
    pub fn body_contact<H: SceneHost>(
        &mut self,
        id: MoverId,
        contact: &SceneQueryHit,
        fl: u32,
        k: f32,
        host: &mut H,
    ) {
        self.body_contact_with_hit(id, contact, fl, k, host, &mut Self::default_on_hit);
    }

    /// Mirrors `Item_KnockOver` (`moving_items.cpp:1641-1742`):
    /// reads `b.item.i1208`, uses `sign_frame` + `parent` world matrix as `mat_b`,
    /// passes `&probe.mat_c` into `item_knock_over_tilt`, uses `GroundRay` in the
    /// transitioned room, updates velocity/spin only when `tilt.over && tilt.fell`,
    /// and returns `tilt.fell`.
    pub fn knock_over<H: SceneHost>(&mut self, id: MoverId, host: &mut H) -> bool {
        let Some((
            kind,
            sign_frame,
            sign_obj,
            hit_pt_1220,
            q912_pt,
            q912_nrm,
            mat3220,
            mat500,
            pos536,
            world_spin,
            inertia,
            vel,
            local_spin,
            mass,
            cur_i1412,
            cur_f1416,
            room,
            extra_id,
            extra_names,
        )) = self.get(id).map(|b| {
            (
                b.item.i1208,
                b.item.sign_frame,
                b.item.sign_obj,
                b.item.hit_pt_1220,
                arr3(b.item.q912.point),
                arr3(b.item.q912.normal),
                b.item.mat3220,
                b.item.mat500,
                v3(b.pos536()),
                b.item.world_spin,
                b.item.inertia_v404,
                b.item.vel,
                b.item.local_spin,
                b.item.mass,
                b.item.i1412,
                b.item.f1416,
                b.item.room,
                b.item.sign_extra_id_1232,
                b.item.sign_extra_names_1232.clone(),
            )
        })
        else {
            return false;
        };

        if kind == 2 {
            let sign_obj = self
                .get(id)
                .map_or(HostNodeHandle::NULL, |b| b.item.sign_obj);
            let p0 = vel;
            self.point_bounce(id, q912_pt, q912_nrm, host);
            let p1 = self.get(id).map_or(p0, |b| b.item.vel);
            let impulse = Vec3::new(
                (p0[0] - p1[0]) * mass,
                (p0[1] - p1[1]) * mass,
                (p0[2] - p1[2]) * mass,
            );
            host.on_sign_swing(sign_obj, impulse);
            return false;
        }
        if !matches!(kind, 1 | 4 | 5 | 6) || sign_frame.is_null() {
            return false;
        }

        let impact = item_knock_over_impact(
            kind,
            hit_pt_1220,
            &mat3220,
            &mat500,
            world_spin,
            inertia,
            vel,
            mass,
            cur_i1412,
            cur_f1416,
        );
        if let Some(b) = self.get_mut(id) {
            b.item.i1412 = impact.new_i1412;
            b.item.f1416 = impact.new_f1416;
        }
        if !impact.proceeds {
            return false;
        }

        let parent = host.node_parent(sign_frame);
        let node_name = host.node_name(sign_frame).unwrap_or_default();
        if parent.is_null() {
            host.on_fatal(&format!(
                "Item_KnockOver sign_frame has no parent: {node_name}"
            ));
            return false;
        }
        let mat_a = host.node_get_local_matrix(sign_frame);
        let mat_b = host.node_get_world_matrix(parent);
        let probe = item_knock_over_probe(&mat_a, &mat_b, impact.mv, impact.spd, AXIS_UP);
        let query_room = host
            .query_room_transition(room, pos536, v3(q912_pt))
            .unwrap_or(room);
        let probe_hit = host.query_scene(
            SceneQueryKind::GroundRay,
            Some(id),
            query_room,
            v3(probe.probe_from),
            v3(probe.probe_to),
            0.0,
        );
        let tilt = item_knock_over_tilt(
            &mat_a,
            &mat_b,
            &probe.mat_c,
            impact.mv,
            impact.spd,
            impact.lim,
            probe.push_dir,
            AXIS_UP,
            probe_hit.is_some(),
            probe_hit.map_or([0.0; 3], |h| arr3(h.point)),
            vel,
            local_spin,
        );
        if !tilt.applied {
            return false;
        }
        if tilt.over && tilt.fell {
            self.set_velocity(id, tilt.new_vel, "Item_KnockOver", host);
            self.set_spin(id, tilt.new_spin, "Item_KnockOver", host);
        }
        host.node_apply_matrix(sign_frame, tilt.mat_m1, false);
        host.on_knock_over_node(SceneKnockOverCmd {
            node: sign_frame,
            sign_obj,
            node_name,
            world_mat: tilt.mat_m1,
            over: tilt.over,
            fell: tilt.fell,
            kind,
            extra_id,
            extra_names,
        });
        tilt.fell
    }

    /// Mirrors `Box_ReceiveHit` (`moving_items.cpp:1086-1130`):
    /// wakes `state_1200 == 0` with an upward speed hop, sets `flags_892 |= 2`,
    /// clears `settled_1192`, negates `q912.normal`, computes `(vel - saved_vel_452) * mass`
    /// impulse for `scenery_hit`, and updates `frame_move`/`frame_spin`/`last_body_contact_3144`.
    pub fn receive_hit_with_hit<H: SceneHost>(
        &mut self,
        id: MoverId,
        hit: &SceneQueryHit,
        hitter: Option<MoverId>,
        dt: f32,
        host: &mut H,
        on_hit: &mut dyn FnMut(&mut Self, MoverId, Vec3, Vec3, &mut H),
    ) {
        let needs_wake = self.get(id).is_some_and(|b| b.item.state_1200 == 0);
        if needs_wake {
            host.on_queue_post_event_mover(id, 1);
            if let Some(vel) = self.get_mut(id).map(|b| {
                b.item.state_1200 = 1;
                let mut l = v3(b.item.vel).length() * HIT_WAKE_SCALE;
                if l > HIT_WAKE_CAP {
                    l = HIT_WAKE_CAP;
                }
                l += HIT_WAKE_BIAS;
                [
                    b.item.vel[0] + (f64::from(AXIS_UP[0]) * l) as f32,
                    b.item.vel[1] + (f64::from(AXIS_UP[1]) * l) as f32,
                    b.item.vel[2] + (f64::from(AXIS_UP[2]) * l) as f32,
                ]
            }) {
                self.set_velocity(id, vel, "Box_ReceiveHit", host);
            }
        }

        let now = host.game_time() as f32;
        let Some((hit_pt, imp)) = self.get_mut(id).map(|b| {
            let f = b.item.flags_892 | 2;
            b.item.settled_1192 = 0;
            b.item.flags_892 = f;
            b.item.flags_896 = f as i32;
            b.item.last_contact_904 = now;
            b.item.q912.point = hit.point;
            b.item.q912.normal = Vec3::new(-hit.normal.x, -hit.normal.y, -hit.normal.z);
            b.item.q912.hit_mover = hitter;
            b.item.q912.hit_node = hit.hit_node;
            let m = f64::from(b.item.mass);
            let dx = f64::from(b.item.vel[0]) - f64::from(b.item.saved_vel_452[0]);
            let dy = (f64::from(b.item.vel[1]) - f64::from(b.item.saved_vel_452[1])) as f32;
            let dz = (f64::from(b.item.vel[2]) - f64::from(b.item.saved_vel_452[2])) as f32;
            let imp = [
                (dx * m) as f32,
                (f64::from(dy) * m) as f32,
                (f64::from(dz) * m) as f32,
            ];
            for k in 0..3 {
                b.item.frame_move_3148[k] = (f64::from(dt) * f64::from(b.item.vel[k])) as f32;
                b.item.frame_spin_3160[k] =
                    (f64::from(dt) * f64::from(b.item.local_spin[k])) as f32;
            }
            b.item.last_body_contact_3144 = now;
            (arr3(hit.point), imp)
        }) else {
            return;
        };

        on_hit(self, id, v3(hit_pt), v3(imp), host);
    }

    /// Mirrors `Box_ReceiveHit` (`moving_items.cpp:1084-1130`) with default deferred vehicle hit queue.
    pub fn receive_hit<H: SceneHost>(
        &mut self,
        id: MoverId,
        hit: &SceneQueryHit,
        hitter: Option<MoverId>,
        dt: f32,
        host: &mut H,
    ) {
        self.receive_hit_with_hit(id, hit, hitter, dt, host, &mut Self::default_on_hit);
    }

    /// Mirrors `MovingItem_Frame` (`moving_items.cpp:1904-2013`).
    pub fn frame_moving_item<H: SceneHost>(&mut self, id: MoverId, host: &mut H) {
        let Some(host_node) = self.get_mut(id).map(|b| {
            b.item.frame_phase_3556 = 2;
            b.item.host_node
        }) else {
            return;
        };
        self.dispatch_find_neighbours(id);

        let dt64 = host.frame_time();
        let dt = dt64 as f32;
        let local_m = if host_node.is_null() {
            Mat3x4::IDENTITY
        } else {
            host.node_get_local_matrix(host_node)
        };

        let Some((mat_a, mat_b, is_net_guest)) = self.get(id).map(|b| {
            let a = b.item.mat740.mul_mat(&local_m);
            let bb = b.item.mat692.mul_mat(&b.item.mat548);
            (a, bb, host.is_net_guest())
        }) else {
            return;
        };

        if is_net_guest {
            let root = host.node_root(host_node);
            let old_pos = Vec3::new(local_m.m[9], local_m.m[10], local_m.m[11]);
            let new_pos = Vec3::new(mat_a.m[9], mat_a.m[10], mat_a.m[11]);
            let room = host
                .query_room_transition(root, old_pos, new_pos)
                .unwrap_or(root);
            if let Some(b) = self.get_mut(id) {
                b.item.mat500 = mat_a;
                b.item.mat596 = mat_a.inverse();
                b.item.local_spin =
                    raw_world_to_local_spin(&b.item.mat596, b.item.world_spin, b.item.inertia_v404);
                b.item.room = room;
            }
        } else {
            let carried_inp = {
                let Some(b) = self.get(id) else {
                    return;
                };
                let mut carriers = [CarrierSlot::default(); 6];
                for ci in 0..6 {
                    if let Some(cid) = b.item.contact_slots[ci]
                        && let Some(cb) = self.get(cid)
                        && cb.item.flag_1204 != 0
                    {
                        carriers[ci] = CarrierSlot {
                            active: true,
                            speed_3460: cb.item.speed_3460,
                            radius_3272: cb.item.radius_3272,
                            dist_sq: b.item.slot_dist_sq[ci],
                        };
                    }
                }
                MovingItemFrameCarriedInput {
                    dt_f64: dt64,
                    dt_f32: dt,
                    ease_gain: b.item.carry_ease_gain,
                    flags_1196: b.item.flags_1196,
                    vel: b.item.vel,
                    self_speed_3460: b.item.speed_3460,
                    self_radius_3272: b.item.radius_3272,
                    mat_a,
                    mat_b,
                    mat548: b.item.mat548,
                    mat644: b.item.mat644,
                    mat816: b.item.mat816,
                    carriers,
                }
            };
            let carried = moving_item_frame_carried(&carried_inp);
            if !carried.take_frame {
                if let Some(b) = self.get_mut(id) {
                    b.item.frame_move_3148 = carried.frame_move;
                    b.item.frame_spin_3160 = carried.frame_spin;
                }
            } else {
                let root = host.node_root(host_node);
                let old_pos = Vec3::new(local_m.m[9], local_m.m[10], local_m.m[11]);
                let new_pos =
                    Vec3::new(carried.mat_a.m[9], carried.mat_a.m[10], carried.mat_a.m[11]);
                let room = host
                    .query_room_transition(root, old_pos, new_pos)
                    .unwrap_or(root);
                let place_after = if let Some(b) = self.get_mut(id) {
                    b.item.mat500 = carried.mat_a;
                    b.item.mat596 = carried.mat_a.inverse();
                    b.item.local_spin = raw_world_to_local_spin(
                        &b.item.mat596,
                        b.item.world_spin,
                        b.item.inertia_v404,
                    );
                    b.item.room = room;
                    b.item.flags_892 = 0;
                    b.item.flags_896 = 0;
                    b.item.step_flags_3464 = 0;
                    (b.item.flags_1196 & 4) != 0
                } else {
                    false
                };
                if place_after {
                    self.place_world(id, host);
                }
            }

            let mv_time = host.main_view_time();
            if let Some(b) = self.get_mut(id)
                && mv_time - f64::from(b.item.creation_ts_808) > 1.0
            {
                let (new_v, new_s, new_ws) = moving_item_frame_timeout_drag(
                    dt,
                    b.item.vel,
                    b.item.local_spin,
                    b.item.inertia_v404,
                    &b.item.mat500,
                );
                b.item.vel = new_v;
                b.item.local_spin = new_s;
                b.item.world_spin = new_ws;
            }
        }

        self.save_state(id);
        self.make_out(id, host);
        if let Some(b) = self.get_mut(id) {
            b.item.frame_phase_3556 = 0;
        }
    }

    /// Mirrors `MovingItem_Step` (`moving_items.cpp:2035-2214`) preserving exact
    /// retail branch ordering with immediate vcall 41 (`on_hit`) dispatch.
    pub fn step_moving_item_with_hit<H: SceneHost>(
        &mut self,
        id: MoverId,
        fl: i32,
        k: f32,
        host: &mut H,
        on_hit: &mut dyn FnMut(&mut Self, MoverId, Vec3, Vec3, &mut H),
    ) {
        let is_modern = self.collision_solver() == CollisionSolverMode::Modern;
        let now = host.game_time() as f32;
        let (pose, has_moving_104, below_lowest, q912_snapshot, prev_step_room, m1888_pos) = {
            let Some(b) = self.get_mut(id) else {
                return;
            };
            let idx = b.item.hist_idx_1432.min(4);
            b.item.spin_hist[idx] = b.item.local_spin;
            b.item.step_queries[idx] = b.item.q1464;
            if check_point_xy_out_of_box(arr3(b.item.q1464.point), 10_000.0) {
                host.on_fatal("MovingItem_Step q1464 point out of range");
            }
            if check_point_xy_out_of_box(arr3(b.item.q1464.normal), 2.0) {
                host.on_fatal("MovingItem_Step q1464 normal out of range");
            }

            // Old q912 checks BEFORE overwriting q912 = q1464!
            let old_has_moving = b.item.q912.hit_mover.is_some();
            if !old_has_moving {
                if f64::from(b.item.q912.normal.z) > STEP_RAIL_MIN_NORMAL_Z
                    && (b.item.flags_892 & 4) == 0
                {
                    b.item.on_rail_1676 = true;
                }
                if b.item.q912.has_material()
                    && b.item.q912.surface_kind() == 1
                    && (b.item.flags_892 & 4) == 0
                {
                    b.item.v1176 = arr3(b.item.q912.normal);
                    b.item.v1164 = arr3(b.item.q912.point);
                }
            }

            b.item.step_k_1456 = k;
            b.item.v1120 = arr3(b.item.q912.normal);
            b.item.q912 = b.item.q1464;
            b.item.flags_892 |= 1;
            b.item.step_flags_3464 |= 1;
            b.item.last_contact_904 = now;
            b.item.knocked_1692 = false;

            // Deviation DEV-049: in Modern mode, continue integrating from previous substep
            // contact pose `mat1888` (= prior `mat1792`) instead of restarting from `mat548`.
            let continue_from_prior = b.item.on_rail_1676
                || (is_modern
                    && (b.item.hist_idx_1432 > 0
                        || b.item.step_dt_1452 < b.item.flight_dt_1448 - 1e-6));
            let pose = moving_item_step_pose(
                continue_from_prior,
                k,
                b.item.step_dt_1452,
                b.item.frame_move_3148,
                b.item.frame_spin_3160,
                &b.item.mat1888,
                &b.item.mat1696,
                &b.item.mat548,
                &b.item.mat644,
            );
            b.item.step_dt_1452 = pose.new_f1452;
            b.item.mat1792 = pose.mat1792;

            // SceneObj_5820c0 -> Points_BelowPlane iterates Points_Next (mode 0: first_pts,
            // mode 1: active_pts with active_flags != 0, advancing and wrapping the cursor).
            let below = if b.item.body_type_392 == 2 {
                let mut pts_buf = [[0.0_f32; 3]; 20];
                let mut count = 0usize;
                if b.contact_mode_3588 == 0 {
                    while b.first_cursor < b.first_pts.len() {
                        let pt = b.first_pts[b.first_cursor];
                        b.first_cursor += 1;
                        if count < 20 {
                            pts_buf[count] = pt;
                            count += 1;
                        }
                    }
                    b.first_cursor = 0;
                } else if b.contact_mode_3588 == 1 {
                    while b.active_cursor < b.active_pts.len() {
                        let idx = b.active_cursor;
                        b.active_cursor += 1;
                        if b.active_flags.get(idx).copied().unwrap_or(0) != 0 && count < 20 {
                            pts_buf[count] = b.active_pts[idx];
                            count += 1;
                        }
                    }
                    b.active_cursor = 0;
                }
                if count > 0 {
                    let pb = points_below_plane(
                        &pts_buf[..count],
                        &b.item.mat1792,
                        arr3(b.item.q912.point),
                        arr3(b.item.q912.normal),
                    );
                    if pb.hits > 0 { Some(pb.lowest) } else { None }
                } else {
                    None
                }
            } else {
                None
            };
            let has_moving = b.item.q912.hit_mover.is_some();
            (
                pose,
                has_moving,
                below,
                b.item.q912,
                b.item.prev_step_room,
                Vec3::new(
                    b.item.mat1888.m[9],
                    b.item.mat1888.m[10],
                    b.item.mat1888.m[11],
                ),
            )
        };

        if let Some(lowest) = below_lowest {
            let ground_nrm = self.ground_normal(id, host);
            let po = {
                let Some(b) = self.get(id) else {
                    return;
                };
                moving_item_step_ground_pushout(
                    lowest,
                    b.item.on_rail_1676,
                    arr3(b.item.q912.normal),
                    ground_nrm,
                    [
                        b.item.mat1792.m[9],
                        b.item.mat1792.m[10],
                        b.item.mat1792.m[11],
                    ],
                )
            };
            if let Some(b) = self.get_mut(id) {
                b.item.mat1792.m[9] = po.new_pos[0];
                b.item.mat1792.m[10] = po.new_pos[1];
                b.item.mat1792.m[11] = po.new_pos[2];
            }
            if po.out_of_box {
                host.on_fatal("MovingItem_Step ground pushout out of box");
            }
        }

        let (new_vel, new_spin, step_pos) = {
            let Some(b) = self.get_mut(id) else {
                return;
            };
            b.item.frame_move_3148 = pose.new_v3148;
            b.item.frame_spin_3160 = pose.new_v3160;
            b.item.mat1840 = b.item.mat1792.inverse();
            let r = f64::from(pose.damp);
            let nv = [
                (f64::from(b.item.vel[0])
                    - f64::from((r * f64::from(b.item.delta_vel_476[0])) as f32))
                    as f32,
                (f64::from(b.item.vel[1])
                    - f64::from((r * f64::from(b.item.delta_vel_476[1])) as f32))
                    as f32,
                (f64::from(b.item.vel[2]) - r * f64::from(b.item.delta_vel_476[2])) as f32,
            ];
            let ns = [
                (f64::from(b.item.local_spin[0])
                    - f64::from((r * f64::from(b.item.delta_spin_488[0])) as f32))
                    as f32,
                (f64::from(b.item.local_spin[1])
                    - f64::from((r * f64::from(b.item.delta_spin_488[1])) as f32))
                    as f32,
                (f64::from(b.item.local_spin[2]) - r * f64::from(b.item.delta_spin_488[2])) as f32,
            ];
            for c in 0..3 {
                b.item.delta_vel_476[c] *= k;
                b.item.delta_spin_488[c] *= k;
            }
            (
                nv,
                ns,
                Vec3::new(
                    b.item.mat1792.m[9],
                    b.item.mat1792.m[10],
                    b.item.mat1792.m[11],
                ),
            )
        };

        let next_step_room = host
            .query_room_transition(prev_step_room, m1888_pos, step_pos)
            .unwrap_or(prev_step_room);
        if let Some(b) = self.get_mut(id) {
            b.item.step_room = next_step_room;
        }
        self.set_velocity(id, new_vel, "MovingItem_Step", host);
        self.set_spin(id, new_spin, "MovingItem_Step", host);

        let (hist_idx, has_hit_flags, body_type, flags_892, mat500) = {
            let Some(b) = self.get_mut(id) else {
                return;
            };
            if b.item.hist_idx_1432 > b.item.max_hist_1680 {
                return;
            }
            if b.item.hit_flags_1672 > 0 {
                b.item.mat3172 = b.item.mat1792;
                b.item.mat3220 = b.item.mat1840;
            } else {
                b.item.mat3172 = b.item.mat548;
                b.item.mat3220 = b.item.mat644;
            }
            b.item.v2020 = b.item.vel;
            (
                b.item.hist_idx_1432,
                b.item.hit_flags_1672,
                b.item.body_type_392,
                b.item.flags_892,
                b.item.mat500,
            )
        };

        if (fl & 4) != 0 {
            self.hold_on_rail(
                id,
                q912_snapshot.query_radius,
                arr3(q912_snapshot.point),
                arr3(q912_snapshot.normal),
                host,
            );
            return;
        }
        if body_type == 1 && !has_moving_104 {
            self.surface_response(id, arr3(q912_snapshot.normal), &mat500, host);
            return;
        }
        if has_moving_104 {
            let allow = self.get(id).is_some_and(|b| b.item.allow_body_contact_1688);
            if allow {
                self.body_contact_with_hit(id, &q912_snapshot, has_hit_flags, k, host, on_hit);
            }
            if let Some(b) = self.get_mut(id) {
                b.item.step_flags_3464 |= 8;
            }
            return;
        }
        if (flags_892 & 4) != 0 {
            if let Some(b) = self.get_mut(id) {
                b.item.step_flags_3464 |= 4;
            }
            if !self.knock_over(id, host) {
                self.point_bounce(
                    id,
                    arr3(q912_snapshot.point),
                    arr3(q912_snapshot.normal),
                    host,
                );
            }
            if let Some(b) = self.get_mut(id) {
                b.item.knocked_1692 = true;
                b.item.flags_892 &= !4;
            }
            return;
        }

        // Deviation DEV-049: in Modern mode, resolve vertical/angled static wall contacts
        // (`normal.z <= 0.7`) via `solve_static_wall_contact` with anti-catapult Z-arm clamp
        // and low sliding friction, and bypass legacy `moving_item_step_history_unwind`.
        if is_modern && f64::from(q912_snapshot.normal.z) <= STEP_RAIL_MIN_NORMAL_Z {
            let wall_inp = self.get_mut(id).map(|b| {
                b.item.step_flags_3464 |= 16;
                let wall_mass = if b.item.mass_3268 > 1.0 && b.item.mass_3268.is_finite() {
                    b.item.mass_3268
                } else {
                    b.item.mass.max(50.0)
                };
                let pick_i = |c: f32, own: f32| {
                    if c > 1.0 && c.is_finite() {
                        c
                    } else {
                        own.max(10.0)
                    }
                };
                StaticWallContactInput {
                    pose: b.item.mat3172,
                    vel: b.item.vel,
                    local_spin: b.item.local_spin,
                    mass: wall_mass,
                    inertia_local: [
                        pick_i(b.item.inertia_3288[0], b.item.inertia_v404[0]),
                        pick_i(b.item.inertia_3288[1], b.item.inertia_v404[1]),
                        pick_i(b.item.inertia_3288[2], b.item.inertia_v404[2]),
                    ],
                    is_wheeled_vehicle: matches!(
                        b.kind,
                        super::types::MoverKind::VehicleBody | super::types::MoverKind::ParkedCar
                    ),
                    contact_point: arr3(q912_snapshot.point),
                    contact_normal: arr3(q912_snapshot.normal),
                    restitution: VEHICLE_WALL_RESTITUTION,
                    friction: VEHICLE_WALL_FRICTION,
                }
            });
            if let Some(inp) = wall_inp {
                let out = solve_static_wall_contact(&inp);
                self.set_velocity(id, out.new_vel, "ModernStaticWall", host);
                self.set_spin(id, out.new_local_spin, "ModernStaticWall", host);
                if let Some(b) = self.get_mut(id) {
                    // Tiny clearance nudge along wall normal prevents re-hitting the same
                    // static plane at `k = 0` on the continuation substep.
                    let n = q912_snapshot.normal;
                    let n_len = n.length();
                    if n_len > 1e-4 {
                        let inv = 0.004 / n_len;
                        b.item.mat1792.m[9] += (f64::from(n.x) * inv) as f32;
                        b.item.mat1792.m[10] += (f64::from(n.y) * inv) as f32;
                        b.item.mat1792.m[11] += (f64::from(n.z) * inv) as f32;
                        b.item.mat1840 = b.item.mat1792.inverse();
                    }
                }
            }
            return;
        }

        // Contact gate: fixed-point impulse vs point bounce + history unwind.
        let gate = {
            let Some(b) = self.get_mut(id) else {
                return;
            };
            b.item.step_flags_3464 |= 16;
            moving_item_step_contact_gate(
                &b.item.mat3172,
                b.item.vel,
                b.item.local_spin,
                arr3(b.item.q912.point),
                b.item.q912.normal.z,
                fl,
                b.item.hit_flags_1672,
                host.game_time(),
                b.item.last_body_contact_3144,
                b.item.thrown_1420,
            )
        };
        if gate {
            self.fixed_point_contact(
                id,
                arr3(q912_snapshot.point),
                arr3(q912_snapshot.normal),
                host,
            );
            return;
        }
        self.point_bounce(
            id,
            arr3(q912_snapshot.point),
            arr3(q912_snapshot.normal),
            host,
        );

        if is_modern {
            return;
        }

        let unwind = {
            let Some(b) = self.get(id) else {
                return;
            };
            let n = hist_idx.min(4);
            let mut i = n;
            if i > 0 {
                let mut cur = i as isize - 1;
                while cur >= 0 {
                    if b.item.step_queries[cur as usize].hit_mover.is_none() {
                        break;
                    }
                    cur -= 1;
                }
                i = if cur < 0 { n } else { cur as usize };
            }
            if i == n {
                None
            } else {
                let uw = moving_item_step_history_unwind(
                    arr3(b.item.step_queries[i].point),
                    arr3(b.item.step_queries[n].point),
                    arr3(b.item.step_queries[n].normal),
                    b.item.spin_hist[n],
                    b.item.vel,
                    b.item.local_spin,
                );
                if uw.apply {
                    Some((uw.new_spin, uw.new_vel))
                } else {
                    None
                }
            }
        };
        if let Some((uw_spin, uw_vel)) = unwind {
            self.set_spin(id, uw_spin, "MovingItem_Step unwind", host);
            self.set_velocity(id, uw_vel, "MovingItem_Step unwind", host);
        }
    }

    /// Mirrors `MovingItem_Step` (`moving_items.cpp:2035-2214`) with default deferred vehicle hit queue.
    pub fn step_moving_item<H: SceneHost>(&mut self, id: MoverId, fl: i32, k: f32, host: &mut H) {
        self.step_moving_item_with_hit(id, fl, k, host, &mut Self::default_on_hit);
    }

    /// Mirrors `Body_Place` (vcall 21, `moving_bodies.cpp`): resets flags and either returns
    /// `true` to run substeps (`move_mode != 0`) or integrates directly and returns `false`.
    pub fn body_place_step<H: SceneHost>(
        &mut self,
        id: MoverId,
        flags: &mut u32,
        host: &mut H,
    ) -> bool {
        self.race.flag_6f6568 = false;
        let Some((
            move_mode,
            saved_room,
            pos584,
            mat548,
            frame_move,
            frame_spin,
            world_spin,
            inertia,
        )) = self.get_mut(id).map(|b| {
            let f = b.item.flags_892;
            b.item.step_flags_3464 = 0;
            b.item.flags_896 = f as i32;
            b.item.flags_892 = f & !5;
            (
                b.move_mode,
                b.item.saved_room,
                v3(b.pos584()),
                b.item.mat548,
                b.item.frame_move_3148,
                b.item.frame_spin_3160,
                b.item.world_spin,
                b.item.inertia_v404,
            )
        })
        else {
            return false;
        };
        if move_mode != 0 {
            if move_mode == 2 {
                *flags |= 2;
            }
            if move_mode == 1 {
                *flags |= 4;
            }
            return true;
        }
        let d = v3(frame_spin);
        let len = d.length() as f32;
        let rot = Mat3x4::look_at(Vec3::ZERO, d, len);
        let tr = Mat3x4::translation(v3(frame_move));
        let mat500 = (rot * mat548) * tr;
        let mat596 = mat500.inverse();
        let local_spin = raw_world_to_local_spin(&mat596, world_spin, inertia);
        let new_pos = Vec3::new(mat500.m[9], mat500.m[10], mat500.m[11]);
        let (found, oow) = host.lookup_room_with_flag(saved_room, pos584, new_pos);
        let next_room = found.unwrap_or(saved_room);
        if let Some(b) = self.get_mut(id) {
            b.item.mat500 = mat500;
            b.item.mat596 = mat596;
            b.item.local_spin = local_spin;
            b.item.room = next_room;
            b.item.out_of_world_b1132 = oow;
        }
        self.make_out(id, host);
        false
    }

    /// Mirrors `Item_StartFlight` (vcall 24, `moving_items.cpp:871`).
    pub fn start_flight<H: SceneHost>(&mut self, id: MoverId, flags: u32, host: &mut H) -> bool {
        let dt = host.frame_time() as f32;
        let Some(b) = self.get_mut(id) else {
            return false;
        };
        if b.item.thrown_1420 != 0 {
            return false;
        }
        if (flags & 1) != 0 {
            b.item.thrown_1420 = 1;
        }
        b.item.in_step_1440 = 1;
        b.item.flags_1436 = flags as i32;
        b.item.spin_len_1444 = v3(b.item.frame_spin_3160).length() as f32;
        b.item.step_k_1456 = 1.0;
        b.item.flight_dt_1448 = dt;
        b.item.step_dt_1452 = dt;
        b.item.hit_flags_1672 = 0;
        b.item.max_hist_1680 = if b.item.thrown_1420 != 0 { 0 } else { 4 };
        b.item.extra_hist_1684 = usize::from(b.item.thrown_1420 != 0);
        b.item.allow_body_contact_1688 = false;
        b.item.on_rail_1676 = false;
        b.item.knocked_1692 = false;
        let m548 = b.item.mat548;
        let m644 = b.item.mat644;
        b.item.mat1696 = m548;
        b.item.mat1744 = m644;
        b.item.mat1792 = m548;
        b.item.mat1840 = m644;
        b.item.mat1888 = m548;
        b.item.mat1936 = m644;
        b.item.step_room = b.item.saved_room;
        b.item.prev_step_room = b.item.saved_room;
        b.item.v2020 = [0.0; 3];
        b.item.hist_idx_1432 = 0;
        b.item.i1412 = 0;
        b.item.f1416 = 0.0;
        for i in 0..5 {
            b.item.spin_hist[i] = [0.0; 3];
            b.item.step_queries[i] = SceneQueryHit::default();
        }
        true
    }

    /// Mirrors `MovingItem_StepStart` (vcall 25, `moving_items.cpp:542`).
    pub fn step_start(&mut self, id: MoverId) {
        let Some(b) = self.get_mut(id) else {
            return;
        };
        b.item.allow_body_contact_1688 = b.item.hist_idx_1432 <= b.item.max_hist_1680;
        b.item.on_rail_1676 = false;
        b.item.mat1888 = b.item.mat1792;
        b.item.prev_step_room = b.item.step_room;
        b.item.mat1936 = b.item.mat1840;
        let m = &b.item.mat1696.m;
        let [px, py, pz] = b.item.probe_3448;
        b.item.v1996 = [
            (f64::from(m[6]) * f64::from(pz)
                + f64::from(m[3]) * f64::from(py)
                + f64::from(m[0]) * f64::from(px)
                + f64::from(m[9])) as f32,
            (f64::from(m[7]) * f64::from(pz)
                + f64::from(m[1]) * f64::from(px)
                + f64::from(m[4]) * f64::from(py)
                + f64::from(m[10])) as f32,
            (f64::from(m[8]) * f64::from(pz)
                + f64::from(m[2]) * f64::from(px)
                + f64::from(m[5]) * f64::from(py)
                + f64::from(m[11])) as f32,
        ];
        b.item.v2008 = [m[9], m[10], m[11]];
    }

    /// Mirrors `Item_StepFrame` (vcall 26, `moving_items.cpp:1146`).
    pub fn step_frame<H: SceneHost>(&mut self, id: MoverId, t: f32, host: &mut H) {
        let is_modern = self.collision_solver() == CollisionSolverMode::Modern;
        let Some(b) = self.get_mut(id) else {
            return;
        };
        b.item.step_k_1456 = t;
        let tr = Mat3x4::translation(Vec3::new(
            (f64::from(t) * f64::from(b.item.frame_move_3148[0])) as f32,
            (f64::from(t) * f64::from(b.item.frame_move_3148[1])) as f32,
            (f64::from(t) * f64::from(b.item.frame_move_3148[2])) as f32,
        ));
        let ang = (f64::from(b.item.spin_len_1444) * f64::from(t)) as f32;
        let rot = Mat3x4::look_at(Vec3::ZERO, v3(b.item.frame_spin_3160), ang);
        // Deviation DEV-049: in Modern mode, advance continuation substeps from `mat1792`
        // rather than rolling back to pre-frame `mat548` on every vertical wall contact.
        let base = if b.item.on_rail_1676
            || (is_modern
                && (b.item.hist_idx_1432 > 0 || b.item.step_dt_1452 < b.item.flight_dt_1448 - 1e-6))
        {
            b.item.mat1792
        } else {
            b.item.mat548
        };
        let mat1696 = (rot * base) * tr;
        b.item.mat1696 = mat1696;
        b.item.mat1744 = mat1696.inverse();
        if check_point_xy_out_of_box([mat1696.m[9], mat1696.m[10], mat1696.m[11]], 10_000.0) {
            host.on_fatal("Item_StepFrame position out of range");
        }
    }

    /// Mirrors `Item582920_HasLink` (vcall 28, `moving_items.cpp:450`).
    pub fn has_link<H: SceneHost>(&self, id: MoverId, host: &mut H) -> bool {
        if let Some(b) = self.get(id)
            && b.item.hit_flags_1672 != 0
        {
            host.on_fatal("Item582920_HasLink called with pending hit_flags_1672");
        }
        false
    }

    /// Mirrors `MovingItem_StepEnd` (vcall 31, `moving_items.cpp:569`): returns optional
    /// `(hit_point, impulse)` to apply via `Car_Hit` (`vcall 41`) before calling `flight_speeds`.
    pub fn step_end(&mut self, id: MoverId, flags: u32) -> Option<(Vec3, Vec3)> {
        let (k, vel, v2020, hit_flags, pt) = {
            let b = self.get(id)?;
            if b.item.hist_idx_1432 > b.item.max_hist_1680 || (flags & 4) != 0 {
                return None;
            }
            (
                f64::from(b.item.mass),
                b.item.vel,
                b.item.v2020,
                b.item.hit_flags_1672,
                b.item.q1464.point,
            )
        };
        let mut imp = Vec3::new(
            ((f64::from(vel[0]) - f64::from(v2020[0])) * k) as f32,
            ((f64::from(vel[1]) - f64::from(v2020[1])) * k) as f32,
            ((f64::from(vel[2]) - f64::from(v2020[2])) * k) as f32,
        );
        if let Some(b) = self.get_mut(id) {
            b.item.v1984 = [imp.x, imp.y, imp.z];
        }
        if (hit_flags & 0x0200_0000) != 0 {
            imp = imp.scale(0.1);
        }
        self.flight_speeds(id);
        Some((pt, imp))
    }

    /// Mirrors `Movite_Step` (vcall 32, `moving_items.cpp:346`).
    pub fn movite_step(&mut self, id: MoverId) -> bool {
        let Some(b) = self.get_mut(id) else {
            return false;
        };
        b.item.hist_idx_1432 += 1;
        b.item.hist_idx_1432 <= b.item.max_hist_1680 + b.item.extra_hist_1684
    }

    /// Mirrors `MovingItem_Settle` (`moving_items.cpp:2295-2322`).
    pub fn settle_moving_item<H: SceneHost>(&mut self, id: MoverId, host: &mut H) {
        let dt = host.frame_time();
        let Some((
            vel,
            spin,
            flags1196,
            flags892,
            q912_z,
            room,
            saved_room,
            mat500,
            mat548,
            q912_mover,
        )) = self.get(id).map(|b| {
            (
                b.item.vel,
                b.item.local_spin,
                b.item.flags_1196,
                b.item.flags_892 as i32,
                b.item.q912.normal.z,
                b.item.room,
                b.item.saved_room,
                b.item.mat500,
                b.item.mat548,
                b.item.q912.hit_mover,
            )
        })
        else {
            return;
        };

        let out = moving_item_settle(vel, spin, flags1196, flags892, q912_z, dt);
        match out.branch {
            ItemSettleBranch::PlaceCurrent => {
                self.set_position_v35(id, room, &mat500, host);
            }
            ItemSettleBranch::RestPose => {
                self.set_position_v35(id, saved_room, &mat548, host);
                if (flags1196 & 2) != 0
                    && (flags892 == 0 || q912_mover.is_none())
                    && let Some(b) = self.get_mut(id)
                {
                    b.item.settled_1192 = 1;
                }
            }
            ItemSettleBranch::ActiveStep => {
                if out.damp_vel {
                    self.set_velocity(id, out.new_vel, "MovingItem_Settle", host);
                }
                if out.damp_spin {
                    self.set_spin(id, out.new_spin, "MovingItem_Settle", host);
                }
                self.set_position_v35(id, room, &mat500, host);
            }
        }
        if let Some(b) = self.get_mut(id) {
            b.item.flags_896 = i32::from(b.item.flags_896 != 0 || b.item.flags_892 != 0);
            b.item.flags_900 = b.item.flags_892;
        }
    }
}
