//! Phased `Modern` multi-body collision integration for [`NativeWorldHost`].
//!
//! // Deviation DEV-049: replaces legacy concave per-vehicle `sweep_neighbours` in `Modern`
//! mode with three-phase stepping (`Phase A` static sweeps -> `Phase B` joint beveled
//! convex-hull SAT + Sequential Impulse PGS + 3-DOF kingpin + wall-guarded Split Impulse
//! -> `Phase C` `car_after_physics` + `car_hits_and_frame` + `vehicle_record_history`).

use crate::ai_driver::{AiDriverHost, AiVehicleId, cop_step_pre_body};
use crate::fleet::MoverKind;
use crate::host::{HostNodeHandle, SceneHost, SceneQueryKind, TruckHost};
use crate::ids::{CabId, MoverId, TruckCarId};
use crate::vehicle::{CabDispatchKind, VehicleKind};
use crate::{arr3, v3};
use openkor_math::{DVec3, Mat3x4, Vec3};
use openkor_net::records::MSG_ITEM_BASE;
use openkor_physics::collision_solver::{
    ContactPairInput, HitchConstraintInput, SolverBody, VEHICLE_VEHICLE_FRICTION,
    VEHICLE_VEHICLE_RESTITUTION, collide_shapes, collide_shapes_swept, integrate_pose_delta,
    mat_inv_rotate_dir_d, mat_pos_d, mat_rotate_dir_d, mat_transform_point_d, solve_contact_island,
};
use std::collections::BTreeMap;

use super::{NativeWorldHost, SplitNativeAiHost};

/// Minimum normal impulse (`N*s`) required to wake a sleeping mover or vehicle.
const WAKE_IMPULSE_THRESHOLD_NS: f64 = 50.0;
/// Minimum total collision impulse (`N*s`) required to fire `car_hit` / `scenery_hit`.
const HIT_NOTIFY_IMPULSE_THRESHOLD_NS: f64 = 150.0;
/// Minimum wall-clearance margin (`m`) when clamping Split Impulse depenetration.
const WALL_GUARD_MARGIN_M: f64 = 0.02;

enum PhaseAVehicleRecord {
    Single {
        car_id: TruckCarId,
        was_awake: bool,
        ran_physics: bool,
        ai_flags: Option<u32>,
        is_cop: bool,
    },
    TractorPair {
        tractor: TruckCarId,
        trailer: TruckCarId,
        ran_tr: bool,
        ran_tl: bool,
        ai_flags: Option<u32>,
    },
}

struct MoverSnapshot {
    mover_id: MoverId,
    car_id: Option<TruckCarId>,
    cab_id: Option<CabId>,
    vehicle_kind: Option<VehicleKind>,
    hitch_partner_car: Option<TruckCarId>,
    is_wheeled_vehicle: bool,
    is_remote_slave: bool,
    is_sleeping: bool,
    pose: Mat3x4,
    prev_pose: Mat3x4,
    vel: [f32; 3],
    local_spin: [f32; 3],
    mass: f32,
    inertia: [f32; 3],
    attached_body: Option<MoverId>,
    room: HostNodeHandle,
    host_node: HostNodeHandle,
    net_id: i32,
    bound_center_world: DVec3,
    bound_radius: f64,
}

impl NativeWorldHost {
    /// Executes one full `Modern` collision-mode physics tick:
    /// - **Phase A**: per-vehicle `Car_V` + static wall/trigger sweep + tree knocks + free movers
    /// - **Phase B**: joint multi-body beveled convex-hull SAT + PGS + 3-DOF kingpin + Split Impulse
    /// - **Phase C**: `car_after_physics`, `car_hits_and_frame`, sleep cache, and history recording
    // Deviation DEV-049: three-phase Modern vehicle & mover stepping.
    pub(super) fn step_modern_physics_frame(&mut self) {
        let active: Vec<TruckCarId> = self.world.core.vehicles.iter_active().collect();
        let player_car = self
            .world
            .core
            .player_view
            .validated_player_car(&self.world.core.vehicles);

        let mut records = Vec::with_capacity(active.len());

        // --- Phase A: Vehicle Car_V + static wall/trigger sweep ---
        for car_id in active {
            let Some((kind, is_police, is_ai)) = self.world.core.vehicles.get(car_id).map(|v| {
                (
                    v.kind,
                    self.env.police_cars.contains(&car_id),
                    self.env.ai_logged_cars.contains(&car_id),
                )
            }) else {
                continue;
            };

            let mut ai_host = SplitNativeAiHost::snapshot(&self.world.core, &self.env);
            if is_police {
                if let Some(fr) = cop_step_pre_body(
                    &mut self.world.core,
                    &mut self.world.ai,
                    AiVehicleId::from(car_id),
                    &mut ai_host,
                    &mut self.env,
                ) {
                    self.env.on_log_frame("cop_body_step_enter");
                    let (was_awake, ran_physics) =
                        self.phase_a_single_vehicle(car_id, &mut ai_host);
                    records.push(PhaseAVehicleRecord::Single {
                        car_id,
                        was_awake,
                        ran_physics,
                        ai_flags: Some(fr),
                        is_cop: true,
                    });
                }
            } else {
                match kind {
                    VehicleKind::Trailer => {
                        if self
                            .world
                            .core
                            .vehicles
                            .get(car_id)
                            .is_some_and(|v| v.hitch_partner.is_some())
                        {
                            continue;
                        }
                        if let Some(cid) = self.world.core.vehicles.get(car_id).and_then(|v| v.cab)
                            && let Some(cab) = self.world.core.cabs.get_mut(cid)
                        {
                            cab.engine.brake_key_10006 = 1;
                            cab.engine.pedal_brake_10000 = 1.0;
                        }
                        let (was_awake, ran_physics) =
                            self.phase_a_single_vehicle(car_id, &mut ai_host);
                        records.push(PhaseAVehicleRecord::Single {
                            car_id,
                            was_awake,
                            ran_physics,
                            ai_flags: None,
                            is_cop: false,
                        });
                    }
                    _ if is_ai => {
                        let mut flags = 0u32;
                        let should_step = self.world.ai_car_frame(
                            AiVehicleId::from(car_id),
                            &mut flags,
                            &mut ai_host,
                            &mut self.env,
                        );
                        if should_step {
                            if kind == VehicleKind::Tractor {
                                if let Some(rec) =
                                    self.phase_a_tractor(car_id, Some(flags), &mut ai_host)
                                {
                                    records.push(rec);
                                }
                            } else {
                                let (was_awake, ran_physics) =
                                    self.phase_a_single_vehicle(car_id, &mut ai_host);
                                records.push(PhaseAVehicleRecord::Single {
                                    car_id,
                                    was_awake,
                                    ran_physics,
                                    ai_flags: Some(flags),
                                    is_cop: false,
                                });
                            }
                        }
                    }
                    VehicleKind::Tractor => {
                        if let Some(rec) = self.phase_a_tractor(car_id, None, &mut ai_host) {
                            records.push(rec);
                        }
                    }
                    VehicleKind::Standard => {
                        let (was_awake, ran_physics) =
                            self.phase_a_single_vehicle(car_id, &mut ai_host);
                        records.push(PhaseAVehicleRecord::Single {
                            car_id,
                            was_awake,
                            ran_physics,
                            ai_flags: None,
                            is_cop: false,
                        });
                    }
                }
            }
            let deferred = std::mem::take(&mut ai_host.deferred);
            self.env
                .flush_deferred_ai(&mut self.world.core, &mut self.world.ai, deferred);
        }

        // Newly knocked trees and awake free movers run their static sweeps before Phase B.
        self.drain_pending_tree_knocks();
        self.step_free_movers();

        // --- Phase B: Joint multi-body convex-hull SAT + PGS + Split Impulse ---
        self.resolve_modern_body_collisions();

        // --- Phase C: Vehicle finalization (`car_after_physics`, `car_hits_and_frame`, history) ---
        for rec in records {
            let mut ai_host = SplitNativeAiHost::snapshot(&self.world.core, &self.env);
            match rec {
                PhaseAVehicleRecord::Single {
                    car_id,
                    was_awake,
                    ran_physics,
                    ai_flags,
                    is_cop,
                } => {
                    if let Some((body_id, cab_id, player_opt)) = self
                        .world
                        .core
                        .vehicles
                        .get(car_id)
                        .map(|v| (v.body, v.cab, v.player))
                    {
                        if was_awake {
                            if ran_physics {
                                self.world.core.vehicles.car_after_physics(
                                    car_id,
                                    &mut self.world.core.fleet,
                                    &self.world.core.cabs,
                                    Some(&mut self.world.core.copters),
                                    &self.world.core.weather,
                                    &self.world.ai,
                                    &mut ai_host,
                                    &mut self.env,
                                );
                            }
                            self.world.core.vehicles.car_body_step_post_awake(
                                car_id,
                                player_car,
                                body_id,
                                cab_id,
                                player_opt,
                                &mut self.world.core.fleet,
                                &self.world.core.cabs,
                                &mut self.world.ai,
                            );
                        }
                        let need_lamp_shadows =
                            self.world.core.vehicles.take_lamp_shadow_dirty(car_id);
                        self.world.core.vehicles.vehicle_record_history(
                            car_id,
                            &self.world.core.fleet,
                            &self.world.core.cabs,
                            &mut self.env,
                        );
                        if is_cop {
                            if need_lamp_shadows {
                                self.world.core.ai_drivers.pending_lamp_shadow_car = Some(car_id);
                            }
                            self.env.on_log_frame("cop_body_step_exit");
                        }
                        if let Some(flags) = ai_flags {
                            self.world.car_hits_and_frame(
                                AiVehicleId::from(car_id),
                                flags,
                                &mut ai_host,
                                &mut self.env,
                            );
                        }
                    }
                }
                PhaseAVehicleRecord::TractorPair {
                    tractor,
                    trailer,
                    ran_tr,
                    ran_tl,
                    ai_flags,
                } => {
                    if ran_tr {
                        self.world.core.vehicles.car_after_physics(
                            tractor,
                            &mut self.world.core.fleet,
                            &self.world.core.cabs,
                            Some(&mut self.world.core.copters),
                            &self.world.core.weather,
                            &self.world.ai,
                            &mut ai_host,
                            &mut self.env,
                        );
                    }
                    if ran_tl {
                        self.world.core.vehicles.car_after_physics(
                            trailer,
                            &mut self.world.core.fleet,
                            &self.world.core.cabs,
                            Some(&mut self.world.core.copters),
                            &self.world.core.weather,
                            &self.world.ai,
                            &mut ai_host,
                            &mut self.env,
                        );
                    }
                    self.world.core.vehicles.drain_gate_bonus_hits(
                        tractor,
                        player_car,
                        &mut self.world.core.fleet,
                        &mut self.world.ai,
                    );
                    let _ = self.world.core.vehicles.take_lamp_shadow_dirty(tractor);
                    let _ = self.world.core.vehicles.take_lamp_shadow_dirty(trailer);
                    if let Some(flags) = ai_flags {
                        self.world.car_hits_and_frame(
                            AiVehicleId::from(tractor),
                            flags,
                            &mut ai_host,
                            &mut self.env,
                        );
                    }
                }
            }
            let deferred = std::mem::take(&mut ai_host.deferred);
            self.env
                .flush_deferred_ai(&mut self.world.core, &mut self.world.ai, deferred);
        }
    }

    /// Runs Phase A for a single non-hitched vehicle (`car_can_sleep` OR `car_step` + `car_54ef20`).
    /// Returns `(was_awake, ran_physics)`.
    fn phase_a_single_vehicle(
        &mut self,
        id: TruckCarId,
        ai_host: &mut SplitNativeAiHost,
    ) -> (bool, bool) {
        let Some((not_towed, body_id, cab_id, cab_dispatch)) = self
            .world
            .core
            .vehicles
            .get(id)
            .map(|v| (v.not_towed_20936, v.body, v.cab, v.cab_dispatch))
        else {
            return (false, false);
        };
        if not_towed == 0 {
            return (false, false);
        }
        let frame_dt = TruckHost::frame_time(&mut self.env) as f32;
        if self.world.core.vehicles.car_can_sleep(
            id,
            &self.world.core.fleet,
            &self.world.core.cabs,
            frame_dt,
        ) {
            let sleep_cab = if let Some(cid) = cab_id
                && cab_dispatch == CabDispatchKind::AiDriver
            {
                if let Some(cab) = self.world.core.cabs.get_mut(cid) {
                    cab.engine.pending_skip_10112 = 1;
                }
                crate::ai_driver::ai_driver_step(
                    &mut self.world.core,
                    &mut self.world.ai,
                    AiVehicleId::from(id),
                    ai_host,
                    &mut self.env,
                );
                None
            } else {
                cab_id
            };
            self.world.core.vehicles.car_body_step_sleep(
                id,
                body_id,
                sleep_cab,
                &mut self.world.core.fleet,
                &mut self.world.core.cabs,
                &self.world.core.catalog,
                &mut self.world.core.histories,
                &self.world.core.startup,
                &mut self.env,
            );
            return (false, false);
        }

        let (ok, flags) =
            self.world
                .core
                .car_step_with_driver(id, &mut self.world.ai, ai_host, &mut self.env);
        if ok {
            self.world.core.vehicles.car_54ef20(
                id,
                flags,
                &mut self.world.core.fleet,
                &mut self.world.core.cabs,
                Some(&mut self.world.core.copters),
                &self.world.core.catalog,
                &self.world.core.startup,
                &mut self.world.ai,
                ai_host,
                &mut self.env,
            );
        }
        (true, ok)
    }

    /// Runs Phase A for a tractor (either unhitched single vehicle or coupled tractor + trailer).
    fn phase_a_tractor(
        &mut self,
        tractor: TruckCarId,
        ai_flags: Option<u32>,
        ai_host: &mut SplitNativeAiHost,
    ) -> Option<PhaseAVehicleRecord> {
        let trailer_opt = self.world.core.vehicles.get(tractor)?.hitch_partner;
        let Some(trailer) = trailer_opt else {
            if let Some(v) = self.world.core.vehicles.get_mut(tractor) {
                v.net_flags_10164 &= !0x20000;
            }
            let (was_awake, ran_physics) = self.phase_a_single_vehicle(tractor, ai_host);
            return Some(PhaseAVehicleRecord::Single {
                car_id: tractor,
                was_awake,
                ran_physics,
                ai_flags,
                is_cop: false,
            });
        };

        let run_convoy_ai = self.world.core.vehicles.get(tractor).and_then(|tr| {
            let tr_cab = tr.cab?;
            let pl = tr.player?;
            let cab = self.world.core.cabs.get(tr_cab)?;
            (cab.substep.mode_9784 == 3
                && cab.engine.is_player_10048 == 0
                && self.world.ai.player_kind(pl) == 8)
                .then_some(tr_cab)
        });
        if let Some(tr_cab) = run_convoy_ai {
            if let Some(cab) = self.world.core.cabs.get_mut(tr_cab) {
                cab.engine.pending_skip_10112 = 1;
            }
            crate::ai_driver::ai_driver_step(
                &mut self.world.core,
                &mut self.world.ai,
                AiVehicleId::from(tractor),
                ai_host,
                &mut self.env,
            );
        }

        let should_detach = self.world.core.vehicles.tractor_frame_hitched_pre(
            tractor,
            trailer,
            &mut self.world.core.fleet,
            &mut self.world.core.cabs,
            &self.world.core.catalog,
            &mut self.world.core.histories,
            &self.world.core.startup,
            &mut self.env,
        )?;

        if should_detach {
            let (ok_tr, fl_tr) = self.world.core.car_step_with_driver(
                tractor,
                &mut self.world.ai,
                ai_host,
                &mut self.env,
            );
            if ok_tr {
                self.world.core.vehicles.car_54ef20(
                    tractor,
                    fl_tr,
                    &mut self.world.core.fleet,
                    &mut self.world.core.cabs,
                    Some(&mut self.world.core.copters),
                    &self.world.core.catalog,
                    &self.world.core.startup,
                    &mut self.world.ai,
                    ai_host,
                    &mut self.env,
                );
            }
            self.world.core.vehicles.tractor_detach_restore_kinematics(
                tractor,
                trailer,
                &mut self.world.core.fleet,
                &mut self.world.core.cabs,
                &mut self.env,
            );
            let (ok_tl, fl_tl) = self.world.core.car_step_with_driver(
                trailer,
                &mut self.world.ai,
                ai_host,
                &mut self.env,
            );
            if ok_tl {
                self.world.core.vehicles.car_54ef20(
                    trailer,
                    fl_tl,
                    &mut self.world.core.fleet,
                    &mut self.world.core.cabs,
                    Some(&mut self.world.core.copters),
                    &self.world.core.catalog,
                    &self.world.core.startup,
                    &mut self.world.ai,
                    ai_host,
                    &mut self.env,
                );
            }
            self.world.core.vehicles.tractor_detach_unhitch(
                tractor,
                trailer,
                &mut self.world.core.fleet,
                &mut self.world.core.cabs,
                &self.world.core.catalog,
                &mut self.env,
            );
            return Some(PhaseAVehicleRecord::TractorPair {
                tractor,
                trailer,
                ran_tr: ok_tr,
                ran_tl: ok_tl,
                ai_flags,
            });
        }

        let (ok_tr, r1) = self.world.core.car_step_with_driver(
            tractor,
            &mut self.world.ai,
            ai_host,
            &mut self.env,
        );
        let (_ok_tl, r2) = self.world.core.car_step_with_driver(
            trailer,
            &mut self.world.ai,
            ai_host,
            &mut self.env,
        );
        if ok_tr {
            self.world.core.vehicles.tractor_move(
                tractor,
                trailer,
                r1,
                r2,
                &mut self.world.core.fleet,
                &mut self.world.core.cabs,
                Some(&mut self.world.core.copters),
                &self.world.core.catalog,
                &self.world.core.startup,
                &mut self.world.ai,
                ai_host,
                &mut self.env,
            );
        }
        Some(PhaseAVehicleRecord::TractorPair {
            tractor,
            trailer,
            ran_tr: ok_tr,
            ran_tl: ok_tr,
            ai_flags,
        })
    }

    /// Phase B: joint multi-body convex-hull SAT + Sequential Impulse PGS + 3-DOF kingpin
    /// + wall-guarded Split Impulse depenetration across all active collidable movers.
    // Deviation DEV-049: joint Modern body-body collision pass.
    pub(crate) fn resolve_modern_body_collisions(&mut self) {
        let dt = TruckHost::frame_time(&mut self.env).clamp(1e-4, 0.1);
        let now = SceneHost::game_time(&mut self.env) as f32;

        // 1. Collect collidable movers in deterministic `MoverId` order, lazily ensuring hulls.
        let mut active_ids: Vec<MoverId> = self.world.core.fleet.iter_active().collect();
        active_ids.sort_by_key(|id| (id.index(), id.generation()));

        let mut snapshots: Vec<MoverSnapshot> = Vec::with_capacity(active_ids.len());
        let mut mover_to_idx: BTreeMap<(u32, u32), usize> = BTreeMap::new();

        for mid in active_ids {
            let car_info = self.world.core.vehicles.find_by_body(mid).and_then(|cid| {
                self.world
                    .core
                    .vehicles
                    .get(cid)
                    .map(|v| (cid, v.cab, v.kind, v.hitch_partner, v.copter.is_some()))
            });
            // Skip police helicopters (strictly airborne, excluded from ground vehicle collisions).
            if car_info.is_some_and(|(_, _, _, _, is_copter)| is_copter) {
                continue;
            }
            let Some(b) = self.world.core.fleet.get_mut(mid) else {
                continue;
            };
            if b.move_mode == 0 || (b.item.body_type_392 != 1 && b.item.body_type_392 != 2) {
                continue;
            }
            b.ensure_modern_hull();
            let (local_c, bound_r) = b.modern_bounding_sphere_local();
            let pose = b.item.mat500;
            let bound_center_world = mat_transform_point_d(&pose, DVec3::from_vec3(local_c));
            let is_wheeled_vehicle =
                matches!(b.kind, MoverKind::VehicleBody | MoverKind::ParkedCar);
            let is_remote_slave = b.item.net_slave_372 != 0;
            let vel = b.item.vel;
            let speed_sq =
                f64::from(vel[0]).powi(2) + f64::from(vel[1]).powi(2) + f64::from(vel[2]).powi(2);
            let is_sleeping = if b.kind == MoverKind::VehicleBody {
                b.item.settled_1192 != 0 && speed_sq < 1e-4
            } else {
                b.item.state_1200 == 0
            };
            // Use per-body mass/inertia (`mass`, `inertia_v404`) rather than coupled
            // `mass_3268`/`inertia_3288` so hitched tractor-trailers do not double-count
            // trailer inertia alongside the explicit 3-DOF kingpin joint constraint.
            let mass = if b.item.mass > 1.0 && b.item.mass.is_finite() {
                b.item.mass
            } else {
                b.item.mass_3268.max(50.0)
            };
            let pick_inertia = |own: f32, combined: f32| {
                if own > 1.0 && own.is_finite() {
                    own
                } else {
                    combined.max(10.0)
                }
            };
            let inertia = [
                pick_inertia(b.item.inertia_v404[0], b.item.inertia_3288[0]),
                pick_inertia(b.item.inertia_v404[1], b.item.inertia_3288[1]),
                pick_inertia(b.item.inertia_v404[2], b.item.inertia_3288[2]),
            ];

            let idx = snapshots.len();
            mover_to_idx.insert((mid.index(), mid.generation()), idx);
            snapshots.push(MoverSnapshot {
                mover_id: mid,
                car_id: car_info.map(|c| c.0),
                cab_id: car_info.and_then(|c| c.1),
                vehicle_kind: car_info.map(|c| c.2),
                hitch_partner_car: car_info.and_then(|c| c.3),
                is_wheeled_vehicle,
                is_remote_slave,
                is_sleeping,
                pose,
                prev_pose: b.item.mat548,
                vel,
                local_spin: b.item.local_spin,
                mass,
                inertia,
                attached_body: b.attached_body,
                room: b.item.room,
                host_node: b.item.host_node,
                net_id: b.item.net_id_1188,
                bound_center_world,
                bound_radius: f64::from(bound_r),
            });
        }

        let n = snapshots.len();
        if n < 2 {
            return;
        }

        // 2. Deterministic broadphase + SAT narrowphase (with 3-step TOI bisection anti-tunneling).
        let mut contact_pairs: Vec<ContactPairInput> = Vec::new();
        let mut participating = vec![false; n];

        for i in 0..n {
            for j in (i + 1)..n {
                let a = &snapshots[i];
                let b = &snapshots[j];

                if a.attached_body == Some(b.mover_id) || b.attached_body == Some(a.mover_id) {
                    continue;
                }
                if a.is_sleeping && b.is_sleeping {
                    continue;
                }
                if a.is_remote_slave && b.is_remote_slave {
                    continue;
                }

                // Tight trailer-local unhitched (Tractor, Trailer) fifth-wheel docking corridor.
                if self.in_unhitched_docking_corridor(a, b) {
                    continue;
                }

                let rel_v = DVec3::new(
                    f64::from(a.vel[0]) - f64::from(b.vel[0]),
                    f64::from(a.vel[1]) - f64::from(b.vel[1]),
                    f64::from(a.vel[2]) - f64::from(b.vel[2]),
                );
                let max_rel_disp = rel_v.length() * dt;
                let max_dist = a.bound_radius + b.bound_radius + max_rel_disp + 0.25;
                if (a.bound_center_world - b.bound_center_world).length_sq() > max_dist * max_dist {
                    continue;
                }

                let (Some(ma), Some(mb)) = (
                    self.world.core.fleet.get(a.mover_id),
                    self.world.core.fleet.get(b.mover_id),
                ) else {
                    continue;
                };
                let shape_a = ma.modern_collider();
                let shape_b = mb.modern_collider();
                let both_upright = a.is_wheeled_vehicle && b.is_wheeled_vehicle;
                let min_extent = shape_a.min_half_extent().min(shape_b.min_half_extent());

                let manifold = if max_rel_disp > 0.5 * min_extent {
                    collide_shapes_swept(
                        &shape_a,
                        &a.prev_pose,
                        &a.pose,
                        &shape_b,
                        &b.prev_pose,
                        &b.pose,
                        both_upright,
                    )
                } else {
                    collide_shapes(&shape_a, &a.pose, &shape_b, &b.pose, both_upright)
                };

                if let Some(m) = manifold {
                    participating[i] = true;
                    participating[j] = true;
                    contact_pairs.push(ContactPairInput {
                        body_a: i,
                        body_b: j,
                        manifold: m,
                        restitution: VEHICLE_VEHICLE_RESTITUTION,
                        friction: VEHICLE_VEHICLE_FRICTION,
                    });
                }
            }
        }

        if contact_pairs.is_empty() {
            return;
        }

        // 3. Collect 3-DOF kingpin constraints for coupled tractor-trailer pairs in the island.
        let mut hitches: Vec<HitchConstraintInput> = Vec::new();
        for i in 0..n {
            if snapshots[i].vehicle_kind != Some(VehicleKind::Tractor) {
                continue;
            }
            let (Some(tractor_car), Some(trailer_car)) =
                (snapshots[i].car_id, snapshots[i].hitch_partner_car)
            else {
                continue;
            };
            let Some(trailer_body) = self.world.core.vehicles.get(trailer_car).map(|v| v.body)
            else {
                continue;
            };
            let Some(&j) = mover_to_idx.get(&(trailer_body.index(), trailer_body.generation()))
            else {
                continue;
            };
            if !participating[i] && !participating[j] {
                continue;
            }
            participating[i] = true;
            participating[j] = true;
            let (p_tr_local, p_tl_local) = self
                .world
                .core
                .vehicles
                .hitch_anchors_local(
                    tractor_car,
                    trailer_car,
                    &self.world.core.fleet,
                    &self.world.core.catalog,
                )
                .unwrap_or((Vec3::new(0.0, -1.5, 0.5), Vec3::new(0.0, 3.0, 0.5)));
            hitches.push(HitchConstraintInput {
                body_a: i,
                body_b: j,
                anchor_local_a: p_tr_local,
                anchor_local_b: p_tl_local,
            });
        }

        // 4. Build SolverBody array (remote MP slaves use their real mass/inertia so they
        //    never behave like infinite-mass concrete walls; outputs apply only to local bodies).
        let mut solver_bodies: Vec<SolverBody> = snapshots
            .iter()
            .map(|s| {
                SolverBody::from_mover(
                    &s.pose,
                    s.vel,
                    s.local_spin,
                    s.mass,
                    s.inertia,
                    true,
                    s.is_wheeled_vehicle,
                )
            })
            .collect();

        let island_out = solve_contact_island(&mut solver_bodies, &contact_pairs, &hitches, dt);

        // 5. Track strongest contact per body for `q912` metadata, `car_hit` representative point,
        //    and remote MP hit broadcast.
        struct BodyContactSummary {
            max_impulse: f64,
            total_normal_impulse: f64,
            other_idx: usize,
            rep_point: Vec3,
            rep_normal_into_self: Vec3,
        }
        let mut summaries: Vec<Option<BodyContactSummary>> = (0..n).map(|_| None).collect();
        let mut remote_hits_to_send: Vec<(usize, usize, Vec3, Vec3)> = Vec::new();

        for pair_out in &island_out {
            let imp = pair_out.total_normal_impulse;
            let rep_pt = pair_out.point.to_vec3();
            let n_ab = pair_out.normal.to_vec3();
            let n_ba = Vec3::new(-n_ab.x, -n_ab.y, -n_ab.z);

            let update =
                |slot: &mut Option<BodyContactSummary>, other_idx: usize, n_into_self: Vec3| {
                    match slot {
                        Some(cur) => {
                            cur.total_normal_impulse += imp;
                            if imp >= cur.max_impulse {
                                cur.max_impulse = imp;
                                cur.other_idx = other_idx;
                                cur.rep_point = rep_pt;
                                cur.rep_normal_into_self = n_into_self;
                            }
                        }
                        None => {
                            *slot = Some(BodyContactSummary {
                                max_impulse: imp,
                                total_normal_impulse: imp,
                                other_idx,
                                rep_point: rep_pt,
                                rep_normal_into_self: n_into_self,
                            });
                        }
                    }
                };
            // `pair_out.normal` points from A toward B, so into A is `-n` and into B is `+n`.
            update(&mut summaries[pair_out.body_a], pair_out.body_b, n_ba);
            update(&mut summaries[pair_out.body_b], pair_out.body_a, n_ab);

            if imp > HIT_NOTIFY_IMPULSE_THRESHOLD_NS {
                if snapshots[pair_out.body_b].is_remote_slave
                    && !snapshots[pair_out.body_a].is_remote_slave
                {
                    remote_hits_to_send.push((pair_out.body_a, pair_out.body_b, rep_pt, n_ab));
                } else if snapshots[pair_out.body_a].is_remote_slave
                    && !snapshots[pair_out.body_b].is_remote_slave
                {
                    remote_hits_to_send.push((pair_out.body_b, pair_out.body_a, rep_pt, n_ba));
                }
            }
        }

        // 6. Apply solved velocities, angular momentum, wall-guarded Split Impulse poses,
        //    and wake flags to all participating local bodies.
        let mut hit_notifications: Vec<(usize, Vec3, Vec3)> = Vec::new();

        for i in 0..n {
            if !participating[i] || snapshots[i].is_remote_slave {
                continue;
            }
            let snap = &snapshots[i];
            let sb = &solver_bodies[i];
            let summary = summaries[i].as_ref();

            let raw_dpos = sb.split_pos_delta(dt);
            let raw_dtheta = sb.split_rot_delta(dt);
            let guarded_dpos = if raw_dpos.length_sq() > 1e-8 {
                self.guard_split_impulse_shift(snap, raw_dpos)
            } else {
                DVec3::ZERO
            };
            let pose_shifted = guarded_dpos.length_sq() > 1e-8 || raw_dtheta.length_sq() > 1e-8;
            let new_pose = if pose_shifted {
                integrate_pose_delta(&snap.pose, guarded_dpos, raw_dtheta)
            } else {
                snap.pose
            };

            let new_vel = [sb.vel.x as f32, sb.vel.y as f32, sb.vel.z as f32];
            let new_local_spin = sb.local_spin_out();
            let new_world_spin = sb.world_angular_momentum_out();

            let next_room = if pose_shifted {
                let old_pos = Vec3::new(snap.pose.m[9], snap.pose.m[10], snap.pose.m[11]);
                let new_pos = Vec3::new(new_pose.m[9], new_pose.m[10], new_pose.m[11]);
                let (found, oow) = self.env.lookup_room_with_flag(snap.room, old_pos, new_pos);
                if let Some(b) = self.world.core.fleet.get_mut(snap.mover_id) {
                    b.item.out_of_world_b1132 = oow;
                }
                found.unwrap_or(snap.room)
            } else {
                snap.room
            };

            let wake = summary.is_some_and(|s| s.total_normal_impulse > WAKE_IMPULSE_THRESHOLD_NS);

            if let Some(b) = self.world.core.fleet.get_mut(snap.mover_id) {
                b.item.vel = new_vel;
                b.item.local_spin = new_local_spin;
                b.item.world_spin = new_world_spin;
                b.item.speed_888 = v3(new_vel).length() as f32;
                if pose_shifted {
                    b.item.room = next_room;
                    b.item.mat500 = new_pose;
                    b.item.mat596 = new_pose.inverse();
                }
                if let Some(sum) = summary {
                    let other = &snapshots[sum.other_idx];
                    b.item.q912.point = sum.rep_point;
                    b.item.q912.normal = sum.rep_normal_into_self;
                    b.item.q912.hit_mover = Some(other.mover_id);
                    b.item.q912.hit_node = other.host_node;
                    b.item.flags_892 |= 1 | 2;
                    b.item.flags_896 |= 1 | 2;
                    b.item.last_contact_904 = now;
                    b.item.last_body_contact_3144 = now;
                    b.item.step_flags_3464 |= 8;
                }
                if wake {
                    b.item.state_1200 = 1;
                    b.item.settled_1192 = 0;
                }
            }

            if pose_shifted {
                self.world.core.fleet.make_out(snap.mover_id, &mut self.env);
                self.world
                    .core
                    .fleet
                    .place_world(snap.mover_id, &mut self.env);
            }

            if let Some(cid) = snap.cab_id {
                // Apply pose shift FIRST so `set_position` (`spin_axis`) and `set_velocity`
                // (`world_spin_76 -> body_spin_88`) project against the updated cab orientation.
                if pose_shifted {
                    self.world.core.cabs.apply_collision_shift(
                        cid,
                        next_room,
                        &new_pose,
                        guarded_dpos.to_vec3(),
                        raw_dtheta.length() as f32,
                        &self.world.core.catalog,
                        &self.world.core.startup,
                        &mut self.env,
                    );
                }
                // `CabFleet::set_position` sets linear velocity (`vel_64`);
                // `CabFleet::set_velocity` sets world angular momentum (`world_spin_76`) & `body_spin_88`.
                self.world
                    .core
                    .cabs
                    .set_position(cid, v3(new_vel), &mut self.env);
                self.world.core.cabs.set_velocity(cid, v3(new_world_spin));
            }

            if wake
                && let Some(car_id) = snap.car_id
                && let Some(v) = self.world.core.vehicles.get_mut(car_id)
            {
                // Invalidate sleep cache so awakened vehicles step on subsequent ticks.
                v.sleep_cache.pos_20560 = [f32::MAX; 3];
            }

            // Compute contact-point impact shock `J_eff = (dv_lin + d_omega x r) * mass` (N*s)
            // so off-center high-speed bumper impacts (where yaw spin absorbs part of the
            // momentum transfer) still report realistic local crash severity to `car_hit`.
            if let Some(sum) = summary {
                let m = f64::from(snap.mass);
                let dv_lin = DVec3::new(
                    f64::from(new_vel[0]) - f64::from(snap.vel[0]),
                    f64::from(new_vel[1]) - f64::from(snap.vel[1]),
                    f64::from(new_vel[2]) - f64::from(snap.vel[2]),
                );
                let old_omega = mat_rotate_dir_d(
                    &snap.pose,
                    DVec3::new(
                        f64::from(snap.local_spin[0]),
                        f64::from(snap.local_spin[1]),
                        f64::from(snap.local_spin[2]),
                    ),
                );
                let d_omega = sb.omega - old_omega;
                let mut r_arm = DVec3::from_vec3(sum.rep_point) - mat_pos_d(&snap.pose);
                if snap.is_wheeled_vehicle {
                    r_arm.z = r_arm.z.clamp(-0.22, 0.22);
                }
                let dv_contact = dv_lin + d_omega.cross(r_arm);
                let imp = (dv_contact * m).to_vec3();
                if imp.length() > HIT_NOTIFY_IMPULSE_THRESHOLD_NS {
                    hit_notifications.push((i, sum.rep_point, imp));
                }
            }
        }

        // 7. Dispatch single accumulated `car_hit` / `scenery_hit` per struck local body
        //    (after all bodies' velocities and `q912` are updated so `car_give_way` sees
        //    both vehicles' post-collision velocities).
        for (idx, rep_point, total_impulse_ns) in hit_notifications {
            let snap = &snapshots[idx];
            if let Some(car_id) = snap.car_id {
                let work_before = self
                    .world
                    .core
                    .vehicles
                    .car_working_order(car_id, &self.world.core.fleet);
                let mut ai_host = SplitNativeAiHost::snapshot(&self.world.core, &self.env);
                self.world.core.vehicles.car_hit(
                    car_id,
                    rep_point,
                    total_impulse_ns,
                    &mut self.world.core.fleet,
                    &mut self.world.core.cabs,
                    &self.world.core.catalog,
                    &mut self.world.ai,
                    &mut ai_host,
                    &mut self.env,
                );
                let deferred = std::mem::take(&mut ai_host.deferred);
                self.env
                    .flush_deferred_ai(&mut self.world.core, &mut self.world.ai, deferred);

                // Deviation DEV-049: in Modern mode, smooth lateral sliding prevents artificial
                // wheel-flip catapults against the road, so a catastrophic direct T-bone into a
                // fuel tanker (`fuel_flag == 3`) ignites the tanker directly once the tank ruptures
                // (`delta_v > 22.0 m/s` single blow, or `delta_v > 7.0 m/s` on an already-damaged tank).
                let delta_v = total_impulse_ns.length() / f64::from(snap.mass.max(1.0));
                if (delta_v > 22.0 || (delta_v > 7.0 && work_before < 0.98))
                    && let Some(v) = self.world.core.vehicles.get_mut(car_id)
                    && (v.sync_flags_20900 & 0x100) != 0
                    && v.effect_21568.active_0 == 0
                    && usize::try_from(v.car_type)
                        .ok()
                        .and_then(|idx| self.world.core.catalog.types.records.get(idx))
                        .is_some_and(|r| r.fuel_flag == 3)
                {
                    v.effect_21568.start(delta_v as f32, now);
                }
            } else {
                self.world.core.fleet.scenery_hit(
                    snap.mover_id,
                    arr3(rep_point),
                    arr3(total_impulse_ns),
                    &mut self.env,
                );
            }
        }

        // 8. Broadcast remote MP hit notifications (`MSG_ITEM_BASE`, kind 1) matching retail
        //    `Item_SendContact` -> `Cars_ApplyUpdate` 296-byte packet layout.
        if self.env.mp_sync.is_some() {
            for (local_idx, remote_idx, hit_pt, hit_nrm) in remote_hits_to_send {
                let local = &snapshots[local_idx];
                let remote = &snapshots[remote_idx];
                if remote.net_id == 0 || local.net_id == 0 {
                    continue;
                }
                let sb_remote = &solver_bodies[remote_idx];
                let mut pkt = [0u8; 296];
                pkt[0..4].copy_from_slice(&remote.net_id.to_le_bytes());
                pkt[4..8].copy_from_slice(&1_i32.to_le_bytes());
                // 288-byte `Cars_ApplyUpdate` record starts at offset 8:
                let rec = &mut pkt[8..296];
                rec[0..4].copy_from_slice(&local.net_id.to_le_bytes());
                rec[56..60].copy_from_slice(&hit_pt.x.to_le_bytes());
                rec[60..64].copy_from_slice(&hit_pt.y.to_le_bytes());
                rec[64..68].copy_from_slice(&hit_pt.z.to_le_bytes());
                rec[68..72].copy_from_slice(&hit_nrm.x.to_le_bytes());
                rec[72..76].copy_from_slice(&hit_nrm.y.to_le_bytes());
                rec[76..80].copy_from_slice(&hit_nrm.z.to_le_bytes());
                rec[212..216].copy_from_slice(&(dt as f32).to_le_bytes());
                for (k, &v) in remote.pose.m.iter().enumerate() {
                    let off = 216 + k * 4;
                    rec[off..off + 4].copy_from_slice(&v.to_le_bytes());
                }
                let rv = [
                    sb_remote.vel.x as f32,
                    sb_remote.vel.y as f32,
                    sb_remote.vel.z as f32,
                ];
                let rs = sb_remote.local_spin_out();
                for k in 0..3 {
                    rec[264 + k * 4..268 + k * 4].copy_from_slice(&rv[k].to_le_bytes());
                    rec[276 + k * 4..280 + k * 4].copy_from_slice(&rs[k].to_le_bytes());
                }
                self.env.mp_on_ai_net_send(MSG_ITEM_BASE as u32, &pkt);
            }
        }
    }

    /// Returns `true` when `(a, b)` is an unhitched `(Tractor, Trailer)` pair aligned inside
    /// the tight trailer-local fifth-wheel docking corridor so the tractor can slide smoothly
    /// under the trailer kingpin without false nose/side ghosting.
    fn in_unhitched_docking_corridor(&self, a: &MoverSnapshot, b: &MoverSnapshot) -> bool {
        let (tr, tl) = match (a.vehicle_kind, b.vehicle_kind) {
            (Some(VehicleKind::Tractor), Some(VehicleKind::Trailer)) => (a, b),
            (Some(VehicleKind::Trailer), Some(VehicleKind::Tractor)) => (b, a),
            _ => return false,
        };
        if tr.hitch_partner_car.is_some() || tl.hitch_partner_car.is_some() {
            return false;
        }
        let front_tr = mat_rotate_dir_d(&tr.pose, DVec3::AXIS_Y);
        let front_tl = mat_rotate_dir_d(&tl.pose, DVec3::AXIS_Y);
        if front_tr.dot(front_tl) <= 0.85 {
            return false;
        }
        let rel_speed = DVec3::new(
            f64::from(tr.vel[0]) - f64::from(tl.vel[0]),
            f64::from(tr.vel[1]) - f64::from(tl.vel[1]),
            f64::from(tr.vel[2]) - f64::from(tl.vel[2]),
        )
        .length();
        if rel_speed >= 4.0 {
            return false;
        }

        let (saddle_tr_local, kingpin_tl_local) =
            if let (Some(tr_car), Some(tl_car)) = (tr.car_id, tl.car_id) {
                self.world
                    .core
                    .vehicles
                    .hitch_anchors_local(
                        tr_car,
                        tl_car,
                        &self.world.core.fleet,
                        &self.world.core.catalog,
                    )
                    .unwrap_or((Vec3::new(0.0, -1.5, 0.5), Vec3::new(0.0, 3.0, 0.5)))
            } else {
                (Vec3::new(0.0, -1.5, 0.5), Vec3::new(0.0, 3.0, 0.5))
            };

        let p_tr_world = mat_transform_point_d(&tr.pose, DVec3::from_vec3(saddle_tr_local));
        let p_tl_world = mat_transform_point_d(&tl.pose, DVec3::from_vec3(kingpin_tl_local));
        let diff_tl = mat_inv_rotate_dir_d(&tl.pose, p_tr_world - p_tl_world);

        // In trailer local coordinates (`+Y` = forward), a tractor backing under the trailer's
        // front overhang approaches with its saddle AHEAD of the kingpin (`diff_tl.y in (0, +3.5)`),
        // with small overshoot slack (`-0.8 m`) to allow fifth-wheel latching.
        if diff_tl.x.abs() >= 1.1 || diff_tl.y <= -0.8 || diff_tl.y >= 3.5 || diff_tl.z.abs() >= 1.2
        {
            return false;
        }

        // Ensure tractor cab front is not penetrating the trailer's front bulkhead/box:
        // tractor CG must stay ahead of the trailer's cargo box front (in trailer local +Y).
        let tr_cg_in_tl = mat_inv_rotate_dir_d(&tl.pose, mat_pos_d(&tr.pose) - mat_pos_d(&tl.pose));
        let tl_front_y = self
            .world
            .core
            .fleet
            .get(tl.mover_id)
            .and_then(|mb| mb.cached_hull.as_ref())
            .map_or(3.0_f64, |h| f64::from(h.center.y + h.half_extents.y));
        tr_cg_in_tl.y > tl_front_y - 1.5
    }

    /// Probes `SceneQueryKind::StaticSegment` (ignoring dynamic movers!) from the body's
    /// CG center and bounding corners along `raw_dpos`, clamping translation so Split Impulse
    /// depenetration can never shove a vehicle into or through a static guardrail/wall.
    fn guard_split_impulse_shift(&mut self, snap: &MoverSnapshot, raw_dpos: DVec3) -> DVec3 {
        let len = raw_dpos.length();
        if len <= 1e-6 || snap.room.is_null() {
            return raw_dpos;
        }
        let dir = raw_dpos / len;
        let probe_len = len + WALL_GUARD_MARGIN_M;
        let probe_vec = dir * probe_len;

        // Probe hull center plus 4 XY bounding corners at hull center height (or sphere center).
        let (center, hx, hy) = self.world.core.fleet.get(snap.mover_id).map_or(
            (DVec3::ZERO, 0.9_f64, 2.0_f64),
            |mb| {
                if !mb.uses_modern_sphere_collider()
                    && let Some(h) = mb.cached_hull.as_ref()
                {
                    (
                        DVec3::from_vec3(h.center),
                        (f64::from(h.half_extents.x) * 0.85).clamp(0.2, 2.0),
                        (f64::from(h.half_extents.y) * 0.85).clamp(0.2, 6.0),
                    )
                } else {
                    let (sc, sr) = mb.modern_bounding_sphere_local();
                    let r = (f64::from(sr) * 0.85).clamp(0.2, 2.0);
                    (DVec3::from_vec3(sc), r, r)
                }
            },
        );
        let local_origins = [
            center,
            DVec3::new(center.x + hx, center.y + hy, center.z),
            DVec3::new(center.x - hx, center.y + hy, center.z),
            DVec3::new(center.x + hx, center.y - hy, center.z),
            DVec3::new(center.x - hx, center.y - hy, center.z),
        ];

        let mut allowed = len;
        for lo in local_origins {
            let from_d = mat_transform_point_d(&snap.pose, lo);
            let to_d = from_d + probe_vec;
            if let Some(hit) = SceneHost::query_scene(
                &mut self.env,
                SceneQueryKind::StaticSegment,
                Some(snap.mover_id),
                snap.room,
                from_d.to_vec3(),
                to_d.to_vec3(),
                0.0,
            ) {
                let hit_dist = (DVec3::from_vec3(hit.point) - from_d).dot(dir);
                let safe_dist = (hit_dist - WALL_GUARD_MARGIN_M).max(0.0);
                if safe_dist < allowed {
                    allowed = safe_dist;
                }
            }
        }
        dir * allowed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fleet::SpawnMoverParams;
    use crate::native_scene::NativeSceneAdapter;
    use crate::vehicle::SpawnVehicleParams;
    use openkor_formats::b3d::B3dInts3;
    use openkor_math::Plane;
    use openkor_physics::collision_solver::CollisionSolverMode;
    use openkor_scene::{
        BoundingSphere, ClusterId, NodeId, SceneNode, SceneNodeKind, ScenePolygon, SceneShape,
    };
    use openkor_vfs::{MemoryVfs, Vfs};
    use std::sync::Arc;

    fn make_host_modern() -> NativeWorldHost {
        let vfs: Arc<dyn Vfs> = Arc::new(MemoryVfs::new());
        let mut host = NativeWorldHost::new(vfs);
        host.world
            .core
            .fleet
            .set_collision_solver(CollisionSolverMode::Modern);
        host.env.clock.frame_time = 1.0 / 60.0;
        host.env.clock.main_view_dt = 1.0 / 60.0;
        host.env.clock.game_time = 10.0;
        host
    }

    #[allow(clippy::too_many_arguments)]
    fn spawn_box_mover(
        host: &mut NativeWorldHost,
        kind: MoverKind,
        room: HostNodeHandle,
        hx: f32,
        hy: f32,
        hz: f32,
        pos: Vec3,
        vel: [f32; 3],
        mass: f32,
    ) -> MoverId {
        let id = host.world.core.spawn_mover(
            &SpawnMoverParams {
                kind,
                room,
                ..SpawnMoverParams::default()
            },
            &mut host.env,
        );
        if let Some(b) = host.world.core.fleet.get_mut(id) {
            b.item.body_type_392 = 2;
            b.move_mode = 3;
            b.item.mass = mass;
            b.item.mass_3268 = mass;
            b.item.inertia_v404 = [mass * 1.5, mass * 3.0, mass * 3.2];
            b.item.inertia_3288 = b.item.inertia_v404;
            b.item.radius_3272 = (hx * hx + hy * hy + hz * hz).sqrt();
            // Retail box_bounds order: [minX, maxX, maxY, minY, maxZ, minZ].
            b.box_bounds = [-hx, hx, hy, -hy, hz, -hz];
            b.item.mat500 = Mat3x4::translation(pos);
            b.item.mat548 = b.item.mat500;
            b.item.mat596 = b.item.mat500.inverse();
            b.item.mat644 = b.item.mat596;
            b.item.vel = vel;
            b.item.saved_vel_452 = vel;
            b.item.state_1200 = 1;
            b.item.settled_1192 = 0;
            b.invalidate_modern_hull();
        }
        id
    }

    fn attach_vehicle_record(
        host: &mut NativeWorldHost,
        body: MoverId,
        vkind: VehicleKind,
    ) -> TruckCarId {
        let slots = crate::fleet::make_vehicle_damage_slots(&mut host.env);
        if let Some(b) = host.world.core.fleet.get_mut(body) {
            b.damage_slots = slots;
        }
        let id = host.world.core.vehicles.spawn_vehicle(SpawnVehicleParams {
            kind: vkind,
            body,
            cab: None,
            car_type: 0,
            resource_id: 0,
            cab_dispatch: CabDispatchKind::default(),
        });
        if let Some(v) = host.world.core.vehicles.get_mut(id) {
            v.sync_flags_20900 = 128;
            v.ramps_21152[0].set_range(0, 1.0, 1.0, 1.0);
            v.ramps_21152[0].set_position(1.0);
        }
        id
    }

    #[test]
    fn zil_overtake_corner_clip_glances_and_syncs_mover() {
        let mut host = make_host_modern();
        // ZIL ahead at 15 m/s; faster car in adjacent lane overtakes at 25 m/s clipping rear-right corner.
        let zil = spawn_box_mover(
            &mut host,
            MoverKind::VehicleBody,
            HostNodeHandle::NULL,
            1.25,
            3.6,
            1.3,
            Vec3::new(0.0, 5.60, 1.3),
            [0.0, 15.0, 0.0],
            9_000.0,
        );
        let car = spawn_box_mover(
            &mut host,
            MoverKind::VehicleBody,
            HostNodeHandle::NULL,
            0.95,
            2.2,
            0.75,
            Vec3::new(2.02, 0.0, 0.75),
            [0.0, 25.0, 0.0],
            1_500.0,
        );

        host.resolve_modern_body_collisions();

        let zb = host.world.core.fleet.get(zil).unwrap();
        let cb = host.world.core.fleet.get(car).unwrap();
        assert!(
            zb.item.vel[1] > 14.0,
            "ZIL must not dead-stop: {:?}",
            zb.item.vel
        );
        assert!(
            cb.item.vel[1] > 20.0,
            "car must glance past: {:?}",
            cb.item.vel
        );
        assert!(
            cb.item.vel[0] > 0.5,
            "car must deflect sideways: {:?}",
            cb.item.vel
        );
        assert_eq!(zb.item.q912.hit_mover, Some(car));
        assert_eq!(cb.item.q912.hit_mover, Some(zil));
    }

    #[test]
    fn sleeping_parked_car_wakes_and_deflects_on_impact() {
        let mut host = make_host_modern();
        let truck = spawn_box_mover(
            &mut host,
            MoverKind::VehicleBody,
            HostNodeHandle::NULL,
            1.25,
            3.5,
            1.3,
            Vec3::new(0.0, 0.0, 1.3),
            [0.0, 20.0, 0.0],
            10_000.0,
        );
        let parked = spawn_box_mover(
            &mut host,
            MoverKind::ParkedCar,
            HostNodeHandle::NULL,
            0.95,
            2.2,
            0.75,
            Vec3::new(0.0, 5.55, 0.75),
            [0.0, 0.0, 0.0],
            1_500.0,
        );
        if let Some(p) = host.world.core.fleet.get_mut(parked) {
            p.item.state_1200 = 0;
            p.item.settled_1192 = 1;
        }

        host.resolve_modern_body_collisions();

        let pb = host.world.core.fleet.get(parked).unwrap();
        assert_eq!(pb.item.state_1200, 1, "parked car must wake up on impact");
        assert_eq!(pb.item.settled_1192, 0);
        assert!(
            pb.item.vel[1] > 10.0,
            "parked car should be knocked forward: {:?}",
            pb.item.vel
        );
        let tb = host.world.core.fleet.get(truck).unwrap();
        assert!(tb.item.vel[1] > 14.0 && tb.item.vel[1] < 20.0);
    }

    #[test]
    fn multi_car_pileup_resolves_jointly_without_interpenetration() {
        let mut host = make_host_modern();
        let a = spawn_box_mover(
            &mut host,
            MoverKind::VehicleBody,
            HostNodeHandle::NULL,
            1.0,
            2.0,
            0.8,
            Vec3::new(0.0, 0.0, 0.8),
            [0.0, 20.0, 0.0],
            5_000.0,
        );
        let b = spawn_box_mover(
            &mut host,
            MoverKind::VehicleBody,
            HostNodeHandle::NULL,
            1.0,
            2.0,
            0.8,
            Vec3::new(0.0, 3.85, 0.8),
            [0.0, 0.0, 0.0],
            1_500.0,
        );
        let c = spawn_box_mover(
            &mut host,
            MoverKind::VehicleBody,
            HostNodeHandle::NULL,
            1.0,
            2.0,
            0.8,
            Vec3::new(0.0, 7.70, 0.8),
            [0.0, 0.0, 0.0],
            1_500.0,
        );

        host.resolve_modern_body_collisions();

        let va = host.world.core.fleet.get(a).unwrap().item.vel[1];
        let vb = host.world.core.fleet.get(b).unwrap().item.vel[1];
        let vc = host.world.core.fleet.get(c).unwrap().item.vel[1];
        assert!(
            vc > 5.0,
            "front car in 3-car pileup must receive impulse: vc={vc}"
        );
        assert!(
            vb >= va - 0.5 && vc >= vb - 0.5,
            "pileup velocities should separate: {va}, {vb}, {vc}"
        );
    }

    #[test]
    fn wall_blocked_split_impulse_does_not_shove_through_static_wall() {
        let mut host = make_host_modern();

        // Build a room containing a static vertical wall at x = 2.05 (blocking +X shift).
        let cluster = ClusterId(0);
        let room_id = host.env.scene.graph.insert_node(SceneNode {
            id: NodeId(0),
            cluster,
            alive: true,
            name: "room_wall_test".to_owned(),
            raw_kind: 19,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::ZERO, 100.0),
            slots: vec![Vec::new()],
            kind: SceneNodeKind::Room {
                ways: Vec::new(),
                env_params: None,
                env_mat_table: Vec::new(),
            },
        });
        let wall_id = host.env.scene.graph.insert_node(SceneNode {
            id: NodeId(0),
            cluster,
            alive: true,
            name: "static_guardrail".to_owned(),
            raw_kind: 23,
            parent: None,
            flags: 0,
            sphere: BoundingSphere::new(Vec3::new(2.05, 0.0, 1.0), 20.0),
            slots: vec![Vec::new()],
            kind: SceneNodeKind::Trigger {
                info: B3dInts3 {
                    a: 1,
                    b: 1,
                    values: vec![0],
                },
                shape: SceneShape::Polygons(vec![ScenePolygon {
                    plane: Plane {
                        normal: Vec3::new(-1.0, 0.0, 0.0),
                        d: 2.05,
                    },
                    center: Vec3::new(2.05, 0.0, 1.0),
                    radius: 20.0,
                    points: vec![
                        Vec3::new(2.05, -10.0, -5.0),
                        Vec3::new(2.05, 10.0, -5.0),
                        Vec3::new(2.05, 10.0, 5.0),
                        Vec3::new(2.05, -10.0, 5.0),
                    ],
                }]),
            },
        });
        host.env.scene.graph.attach_child(room_id, 0, wall_id);
        let room_h = NativeSceneAdapter::encode_node(room_id);

        // Two deeply overlapping cars; right car's right edge (`x = 1.0 + 0.95 = 1.95`) is
        // only 0.10 m away from the static wall at `x = 2.05`.
        let left = spawn_box_mover(
            &mut host,
            MoverKind::VehicleBody,
            room_h,
            0.95,
            2.0,
            0.75,
            Vec3::new(-0.5, 0.0, 0.8),
            [0.0; 3],
            10_000.0,
        );
        let right = spawn_box_mover(
            &mut host,
            MoverKind::VehicleBody,
            room_h,
            0.95,
            2.0,
            0.75,
            Vec3::new(1.0, 0.0, 0.8),
            [0.0; 3],
            1_500.0,
        );
        let _ = left;

        host.resolve_modern_body_collisions();

        let rx = host.world.core.fleet.get(right).unwrap().item.mat500.m[9];
        assert!(
            rx + 0.95 <= 2.06,
            "Split Impulse must not push car through static wall at x=2.05: right_edge={}",
            rx + 0.95
        );
    }

    #[test]
    fn modern_body_collision_delivers_car_hit_and_preserves_pending_guilt() {
        let mut host = make_host_modern();
        let a_body = spawn_box_mover(
            &mut host,
            MoverKind::VehicleBody,
            HostNodeHandle::NULL,
            1.2,
            3.0,
            1.2,
            Vec3::new(0.0, 0.0, 1.2),
            [0.0, 22.0, 0.0],
            8_000.0,
        );
        let b_body = spawn_box_mover(
            &mut host,
            MoverKind::VehicleBody,
            HostNodeHandle::NULL,
            0.95,
            2.2,
            0.75,
            Vec3::new(0.0, 5.0, 0.75),
            [0.0, 0.0, 0.0],
            1_500.0,
        );
        if let Some(ba) = host.world.core.fleet.get_mut(a_body) {
            ba.item.flag_1204 = 1; // Player-controlled mover for `car_give_way`.
        }
        let car_a = attach_vehicle_record(&mut host, a_body, VehicleKind::Standard);
        let car_b = attach_vehicle_record(&mut host, b_body, VehicleKind::Standard);

        host.resolve_modern_body_collisions();

        let vb = host.world.core.vehicles.get(car_b).unwrap();
        assert!(
            vb.hit_slots.iter().any(|s| s.active != 0),
            "Phase B must dispatch car_hit populating hit_slots on the struck car"
        );
        // Simulate Phase B fault verdict and confirm Phase C `car_after_physics` preserves it.
        host.world
            .core
            .vehicles
            .get_mut(car_a)
            .unwrap()
            .give_way
            .pending_20600 = 6;
        let mut ai_host = SplitNativeAiHost::snapshot(&host.world.core, &host.env);
        host.world.core.vehicles.car_after_physics(
            car_a,
            &mut host.world.core.fleet,
            &host.world.core.cabs,
            Some(&mut host.world.core.copters),
            &host.world.core.weather,
            &host.world.ai,
            &mut ai_host,
            &mut host.env,
        );
        assert_eq!(
            host.world
                .core
                .vehicles
                .get(car_a)
                .unwrap()
                .give_way
                .pending_20600,
            6,
            "Phase C car_after_physics must preserve Phase B pending_20600 for car_hits_and_frame"
        );
    }

    #[test]
    fn unhitched_tractor_trailer_docking_corridor_allows_coupling_only_when_aligned() {
        let mut host = make_host_modern();
        // Tractor stands in front of trailer (`+Y`) backing slowly under its front overhang:
        // saddle at `y = 6.0 - 1.5 = 4.5` approaching kingpin at `y = 3.0` (`diff_tl.y = +1.5`).
        let tr_body = spawn_box_mover(
            &mut host,
            MoverKind::VehicleBody,
            HostNodeHandle::NULL,
            1.25,
            3.0,
            1.3,
            Vec3::new(0.0, 6.0, 1.3),
            [0.0, -1.5, 0.0],
            8_000.0,
        );
        let tl_body = spawn_box_mover(
            &mut host,
            MoverKind::VehicleBody,
            HostNodeHandle::NULL,
            1.25,
            5.0,
            1.6,
            Vec3::new(0.0, 0.0, 1.6),
            [0.0, 0.0, 0.0],
            12_000.0,
        );
        let _tr_car = attach_vehicle_record(&mut host, tr_body, VehicleKind::Tractor);
        let _tl_car = attach_vehicle_record(&mut host, tl_body, VehicleKind::Trailer);

        host.resolve_modern_body_collisions();
        assert!(
            (host.world.core.fleet.get(tr_body).unwrap().item.vel[1] - (-1.5)).abs() < 1e-3,
            "aligned slow tractor backing from ahead into docking corridor must not bounce off trailer"
        );

        // Fast ramming at the same docking position (`rel_speed >= 4.0`) MUST collide along +Y!
        if let Some(tb) = host.world.core.fleet.get_mut(tr_body) {
            tb.item.vel = [0.0, -6.0, 0.0];
        }
        host.resolve_modern_body_collisions();
        assert!(
            host.world.core.fleet.get(tr_body).unwrap().item.vel[1] > -4.5,
            "fast tractor ramming trailer nose must collide instead of ghosting"
        );

        // Backing past the kingpin into the trailer cargo box (`diff_tl.y = -1.0 <= -0.8`)
        // must NOT be exempted by the docking corridor (registers contact & depenetration).
        if let Some(tb) = host.world.core.fleet.get_mut(tr_body) {
            tb.item.mat500 = Mat3x4::translation(Vec3::new(0.0, 3.5, 1.3));
            tb.item.mat548 = tb.item.mat500;
            tb.item.mat596 = tb.item.mat500.inverse();
            tb.item.vel = [0.0, -1.5, 0.0];
            tb.item.flags_892 = 0;
        }
        host.resolve_modern_body_collisions();
        assert_ne!(
            host.world.core.fleet.get(tr_body).unwrap().item.flags_892 & 2,
            0,
            "tractor backing past kingpin into trailer bulkhead must register collision"
        );

        // Ramming the trailer from the side at 10 m/s MUST also collide solidly!
        if let Some(tb) = host.world.core.fleet.get_mut(tr_body) {
            tb.item.mat500 = Mat3x4::translation(Vec3::new(2.3, 0.0, 1.3));
            tb.item.mat548 = tb.item.mat500;
            tb.item.mat596 = tb.item.mat500.inverse();
            tb.item.vel = [-10.0, 0.0, 0.0];
        }
        host.resolve_modern_body_collisions();
        assert!(
            host.world.core.fleet.get(tr_body).unwrap().item.vel[0] > -6.0,
            "tractor ramming trailer from the side must collide solidly"
        );
    }

    #[test]
    fn coupled_tractor_trailer_uses_per_body_mass_without_double_counting() {
        let mut host = make_host_modern();
        // Tractor (8 t) hitched to trailer (12 t), so retail sets `mass_3268 = 20 t` on both.
        let tr_body = spawn_box_mover(
            &mut host,
            MoverKind::VehicleBody,
            HostNodeHandle::NULL,
            1.25,
            2.5,
            1.3,
            Vec3::new(0.0, 4.5, 1.3),
            [0.0, 20.0, 0.0],
            8_000.0,
        );
        let tl_body = spawn_box_mover(
            &mut host,
            MoverKind::VehicleBody,
            HostNodeHandle::NULL,
            1.25,
            4.5,
            1.6,
            Vec3::new(0.0, -3.5, 1.6),
            [0.0, 20.0, 0.0],
            12_000.0,
        );
        let car_body = spawn_box_mover(
            &mut host,
            MoverKind::VehicleBody,
            HostNodeHandle::NULL,
            0.95,
            2.0,
            0.75,
            Vec3::new(0.0, 8.9, 0.75),
            [0.0, 0.0, 0.0],
            2_000.0,
        );
        let tr_car = attach_vehicle_record(&mut host, tr_body, VehicleKind::Tractor);
        let tl_car = attach_vehicle_record(&mut host, tl_body, VehicleKind::Trailer);
        let _car = attach_vehicle_record(&mut host, car_body, VehicleKind::Standard);

        // Couple tractor & trailer as retail hitch does (`attached_body`, `hitch_partner`, `mass_3268 = sum`).
        host.world
            .core
            .vehicles
            .get_mut(tr_car)
            .unwrap()
            .hitch_partner = Some(tl_car);
        host.world
            .core
            .vehicles
            .get_mut(tl_car)
            .unwrap()
            .hitch_partner = Some(tr_car);
        let combined_i = [30_000.0, 60_000.0, 64_000.0];
        if let Some(tb) = host.world.core.fleet.get_mut(tr_body) {
            tb.attached_body = Some(tl_body);
            tb.item.mass_3268 = 20_000.0;
            tb.item.inertia_3288 = combined_i;
        }
        if let Some(lb) = host.world.core.fleet.get_mut(tl_body) {
            lb.attached_body = Some(tr_body);
            lb.item.mass_3268 = 20_000.0;
            lb.item.inertia_3288 = combined_i;
        }

        let p_before = 8_000.0 * 20.0 + 12_000.0 * 20.0;
        host.resolve_modern_body_collisions();

        let v_tr = f64::from(host.world.core.fleet.get(tr_body).unwrap().item.vel[1]);
        let v_tl = f64::from(host.world.core.fleet.get(tl_body).unwrap().item.vel[1]);
        let v_car = f64::from(host.world.core.fleet.get(car_body).unwrap().item.vel[1]);
        let p_after = 8_000.0 * v_tr + 12_000.0 * v_tl + 2_000.0 * v_car;

        // With true per-body masses (8 t + 12 t = 20 t total) + 3-DOF kingpin joint:
        // total linear momentum is conserved and tractor + trailer stay coupled (`v_tr ≈ v_tl`).
        assert!(
            (p_after - p_before).abs() / p_before < 0.02,
            "momentum must use per-body mass (not double-counted mass_3268): before={p_before}, after={p_after}"
        );
        assert!(
            (v_tr - v_tl).abs() < 0.5,
            "3-DOF kingpin must keep tractor ({v_tr:.2}) and trailer ({v_tl:.2}) coupled"
        );
        assert!(
            v_car > 18.0,
            "20 t articulated rig must launch 2 t car forward: v_car={v_car:.2}"
        );
    }

    #[test]
    fn ramming_row_of_sloped_parked_cars_keeps_truck_planted_without_hops_or_flip() {
        let mut host = make_host_modern();
        let truck = spawn_box_mover(
            &mut host,
            MoverKind::VehicleBody,
            HostNodeHandle::NULL,
            1.3,
            3.1,
            1.5,
            Vec3::new(0.0, 0.0, 1.5),
            [0.0, 22.0, 0.0],
            10_836.0,
        );
        if let Some(tb) = host.world.core.fleet.get_mut(truck) {
            // Retail HT2 truck inertia (small pitch/roll inertia vs box mass).
            tb.item.inertia_v404 = [9_637.0, 7_007.0, 14_839.0];
            tb.item.inertia_3288 = tb.item.inertia_v404;
        }
        let _truck_car = attach_vehicle_record(&mut host, truck, VehicleKind::Standard);

        // Two sleeping parked sedans in a row with sloped hood/windshield planes (airport parking lot).
        let spawn_sloped_parked_sedan = |host: &mut NativeWorldHost, x: f32, y: f32| -> MoverId {
            let id = spawn_box_mover(
                host,
                MoverKind::ParkedCar,
                HostNodeHandle::NULL,
                0.9,
                2.3,
                0.74,
                Vec3::new(x, y, 0.74),
                [0.0; 3],
                1_500.0,
            );
            if let Some(pb) = host.world.core.fleet.get_mut(id) {
                pb.item.state_1200 = 0; // sleeping
                pb.item.settled_1192 = 1;
                let mk = |normal: [f32; 3], d: f32| crate::moving_bodies::PlaneRecord {
                    normal,
                    d,
                    ..Default::default()
                };
                pb.planes = vec![
                    mk([1.0, 0.0, 0.0], -0.9),
                    mk([-1.0, 0.0, 0.0], -0.9),
                    mk([0.0, 1.0, 0.0], -2.3),
                    mk([0.0, -1.0, 0.0], -2.3),
                    mk([0.0, 0.0, 1.0], -0.74),
                    mk([0.0, 0.0, -1.0], -0.74),
                    mk([0.0, 0.5, 0.866], -1.1),
                    mk([0.0, -0.707, 0.707], -1.35),
                ];
                pb.invalidate_modern_hull();
            }
            id
        };

        let parked_a = spawn_sloped_parked_sedan(&mut host, 0.2, 5.2);
        let parked_b = spawn_sloped_parked_sedan(&mut host, -0.1, 9.7);

        // Simulate 4 ticks of plowing through the parked row.
        for _ in 0..4 {
            let dt = 1.0_f32 / 60.0;
            for mid in [truck, parked_a, parked_b] {
                if let Some(b) = host.world.core.fleet.get_mut(mid) {
                    b.item.mat548 = b.item.mat500;
                    b.item.mat500.m[9] += b.item.vel[0] * dt;
                    b.item.mat500.m[10] += b.item.vel[1] * dt;
                    b.item.mat500.m[11] += b.item.vel[2] * dt;
                    b.item.mat596 = b.item.mat500.inverse();
                }
            }
            host.resolve_modern_body_collisions();
        }

        let tb = host.world.core.fleet.get(truck).unwrap();
        let pa = host.world.core.fleet.get(parked_a).unwrap();
        let pb = host.world.core.fleet.get(parked_b).unwrap();

        assert!(
            tb.item.vel[2].abs() < 0.35,
            "truck must not hop into the air when ramming parked sedans: vel={:?}",
            tb.item.vel
        );
        assert!(
            tb.item.local_spin[0].abs() < 0.5 && tb.item.local_spin[1].abs() < 0.3,
            "truck must not pitch/roll toward a somersault: spin={:?}",
            tb.item.local_spin
        );
        assert!(
            tb.item.mat500.m[8] > 0.98,
            "truck must stay upright: up.z={}",
            tb.item.mat500.m[8]
        );
        assert_eq!(pa.item.state_1200, 1, "first parked sedan must wake up");
        assert!(
            pa.item.vel[1] > 10.0 && pa.item.vel[2].abs() < 1.5,
            "first parked sedan must be shoved horizontally: vel={:?}",
            pa.item.vel
        );
        assert!(
            pb.item.vel[2].abs() < 1.5,
            "second parked sedan must not be slammed vertically: vel={:?}",
            pb.item.vel
        );
    }
}
