use crate::cab::CabFleet;
use crate::catalog::CarCatalog;
use crate::copter::{CopterId, CopterManager};
use crate::fleet::MoverFleet;
use crate::host::{HostNodeHandle, SceneHost, SceneQueryKind};
use crate::ids::{CabId, MoverId, TruckCarId};
use crate::object_ids::{ObjectIdPool, vec3_out_of_box};
use crate::player_view::VehicleHost;
use crate::truck_world::{HistoryRegistry, StartupRuntime};
use crate::{arr3, v3};
use openkor_ai::host::AiHost;
use openkor_ai::ids::PlayerId;
use openkor_ai::world::AiWorld;
use openkor_formats::cp1251::encode_cp1251;
use openkor_formats::wire::WireCodec;
use openkor_formats::wire::truck::{
    CarSetup196, PlacedObjRes160, SceneryCarRes156, VehicleResDesc300,
};
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::vehicle_physics::MAX_WHEELS;

use super::registry::{SpawnVehicleParams, VehicleFleet};
use super::snapshots::{NetVehInHeader, NetVehUnpacked, net_veh_in_get};
use super::types::{
    COPTER_CLUSTER_CAR_TYPE, CabDispatchKind, VEHICLE_RAMP_COUNT, VehicleKind, car_type_record,
    mass_shares, transform_point_mat,
};

fn encode_cp1251_fixed<const N: usize>(s: &str) -> [u8; N] {
    let mut out = [0u8; N];
    let bytes = encode_cp1251(s);
    let copy_len = bytes.len().min(N.saturating_sub(1));
    out[..copy_len].copy_from_slice(&bytes[..copy_len]);
    out
}

fn car_setup_from_array(vals: &[f32; 49]) -> CarSetup196 {
    let mut progress_parts = [0.0_f32; 9];
    progress_parts.copy_from_slice(&vals[0..9]);
    let mut ramps = [0.0_f32; 4];
    ramps.copy_from_slice(&vals[9..13]);
    let mut cab_settings = [0.0_f32; 35];
    cab_settings.copy_from_slice(&vals[14..49]);
    CarSetup196 {
        progress_parts,
        ramps,
        extra_val13: vals[13],
        cab_settings,
    }
}

impl VehicleFleet {
    // --- `.pl1` Persistence (`Car_StoreState`, `Eff_ParkedCar_Destroy`, `Fx_PlaceObjects`, `Vehicle_Destruct`) ---

    fn resolve_body_owner<H: VehicleHost>(
        body: &crate::fleet::MovingBodyState,
        host: &mut H,
    ) -> HostNodeHandle {
        let room_owner = if !body.item.room.is_null() {
            host.node_owner(body.item.room)
        } else {
            HostNodeHandle::NULL
        };
        if !room_owner.is_null() {
            room_owner
        } else if !body.item.owner_node.is_null() {
            body.item.owner_node
        } else if !body.item.host_node.is_null() {
            host.node_owner(body.item.host_node)
        } else {
            HostNodeHandle::NULL
        }
    }

    /// Retail `Car_StoreState` (`effects.cpp:9726-9760`) using `openkor_formats::wire::truck::VehicleResDesc300`.
    pub fn car_store_state<H: VehicleHost>(
        &self,
        id: TruckCarId,
        fleet: &MoverFleet,
        cabs: &CabFleet,
        ai: &mut AiWorld,
        host: &mut H,
    ) {
        let Some(v) = self.get(id) else {
            return;
        };
        let Some(body) = fleet.get(v.body) else {
            return;
        };
        let owner_handle = Self::resolve_body_owner(body, host);
        if owner_handle.is_null() {
            return;
        }
        let state = self.car_get_state(id, fleet, cabs);
        let health = self.car_health_555500(id, fleet, cabs) as f32;
        if v.player.is_none() {
            let room_name = host.node_name(body.item.room).unwrap_or_default();
            let mod_name = host.node_name(owner_handle).unwrap_or_default();
            let rec = VehicleResDesc300 {
                type_and_variant: v.car_type + v.sub_model_20396 * 1000,
                slot_id: v.i9544,
                field8: 0,
                net_mode: 0,
                room_name: encode_cp1251_fixed::<32>(&room_name),
                setup: car_setup_from_array(&state),
                speed_or_param244: health,
                mat: body.active_matrix().m,
                reserved_player_tag: 0,
            };
            host.write_resource_entry(v.resource_id, 100, &mod_name, &rec.to_bytes(), false);
            return;
        }
        let Some((res_mod_name, raw)) = host.read_resource_entry(v.resource_id) else {
            return;
        };
        let Ok(mut rec) = VehicleResDesc300::decode_exact(&raw) else {
            return;
        };
        if let Some(pl) = v.player
            && let Some(p) = ai.players.get_mut(&pl)
        {
            p.flags &= !0x1000;
        }
        rec.setup = car_setup_from_array(&state);
        rec.speed_or_param244 = health;
        rec.reserved_player_tag = v.player.map_or(0, |p| p.raw());
        host.write_resource_entry(v.resource_id, 100, &res_mod_name, &rec.to_bytes(), false);
    }

    /// Retail `Eff_ParkedCar_Destroy` (`effects.cpp:11307-11359`): packs parked vehicle 300B state.
    pub fn eff_parked_car_store<H: VehicleHost>(
        &self,
        id: TruckCarId,
        fleet: &MoverFleet,
        cabs: &CabFleet,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        let Some(v) = self.get(id) else {
            return;
        };
        let Some(body) = fleet.get(v.body) else {
            return;
        };
        let owner_handle = Self::resolve_body_owner(body, host);
        if owner_handle.is_null() {
            return;
        }
        let state = self.car_get_state(id, fleet, cabs);
        let health = self.car_health_single(id, fleet, cabs) as f32;
        let mod_name = host.node_name(owner_handle).unwrap_or_default();
        let w1 = body.active_matrix();

        let (room_name, save_mat) = if v.player.is_none() {
            let spec_mat = car_type_record(catalog, v.car_type)
                .map_or(Mat3x4::IDENTITY, |r| Mat3x4::from_array(r.init_mat));
            let f_mat = spec_mat.mul_mat(&body.item.mat692).mul_mat(&w1);
            let q_room = host
                .query_room_transition(
                    body.item.room,
                    Vec3::new(w1.m[9], w1.m[10], w1.m[11]),
                    Vec3::new(f_mat.m[9], f_mat.m[10], f_mat.m[11]),
                )
                .unwrap_or(body.item.room);
            (host.node_name(q_room).unwrap_or_default(), f_mat)
        } else if host.read_resource_entry(v.resource_id).is_some() {
            (host.node_name(body.item.room).unwrap_or_default(), w1)
        } else {
            return;
        };

        let rec = VehicleResDesc300 {
            type_and_variant: v.car_type + v.sub_model_20396 * 1000,
            slot_id: v.i9544,
            field8: 0,
            net_mode: 0,
            room_name: encode_cp1251_fixed::<32>(&room_name),
            setup: car_setup_from_array(&state),
            speed_or_param244: health,
            mat: save_mat.m,
            reserved_player_tag: v.player.map_or(0, |p| p.raw()),
        };
        host.write_resource_entry(v.resource_id, 100, &mod_name, &rec.to_bytes(), false);
    }

    /// Retail `Fx_PlaceObjects` (`effects.cpp:5666-5710`):
    /// snapshots all active `100xxx`/`101xxx` vehicles (re-homing player car if its cluster changed)
    /// and patches `SceneryCarRes156` in-place for `body_type_392 == 2 && slot_3568 == 1` scenery movers.
    pub fn fx_place_objects<H: VehicleHost>(
        &self,
        player_car: Option<TruckCarId>,
        fleet: &MoverFleet,
        cabs: &CabFleet,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        for car_id in self.iter_active() {
            let Some(v) = self.get(car_id) else {
                continue;
            };
            let kind = v.resource_id / 1000;
            if kind != 100 && kind != 101 {
                continue;
            }
            let Some((old_mod, raw)) = host.read_resource_entry(v.resource_id) else {
                continue;
            };
            let Ok(mut rec) = VehicleResDesc300::decode_exact(&raw) else {
                continue;
            };
            let Some(body) = fleet.get(v.body) else {
                continue;
            };
            let sm = body.active_matrix();
            let spec_mat = car_type_record(catalog, v.car_type)
                .map_or(Mat3x4::IDENTITY, |r| Mat3x4::from_array(r.init_mat));
            let w = spec_mat.mul_mat(&body.item.mat692).mul_mat(&sm);
            let q = host
                .query_room_transition(
                    body.item.room,
                    Vec3::new(sm.m[9], sm.m[10], sm.m[11]),
                    Vec3::new(w.m[9], w.m[10], w.m[11]),
                )
                .unwrap_or(body.item.room);
            let surf = host.node_name(q).unwrap_or_default();
            let state = self.car_get_state(car_id, fleet, cabs);
            rec.setup = car_setup_from_array(&state);
            rec.mat = w.m;
            if Some(car_id) == player_car {
                rec.room_name = encode_cp1251_fixed::<32>(&surf);
                let owner_q = host.node_owner(q);
                let new_mod = host.node_name(owner_q).unwrap_or_else(|| old_mod.clone());
                let bytes = rec.to_bytes();
                if new_mod != old_mod {
                    host.rehome_resource_entry(v.resource_id, &old_mod, &new_mod, kind, &bytes);
                } else {
                    host.write_resource_entry(v.resource_id, kind, &old_mod, &bytes, true);
                }
            } else if kind == 101 {
                rec.room_name = encode_cp1251_fixed::<32>(&surf);
                host.write_resource_entry(v.resource_id, kind, &old_mod, &rec.to_bytes(), true);
            } else {
                host.write_resource_entry(v.resource_id, kind, &old_mod, &rec.to_bytes(), true);
            }
        }

        for mover_id in fleet.active_ids_rev() {
            let Some(m) = fleet.get(mover_id) else {
                continue;
            };
            if m.item.body_type_392 == 2 && m.scenery.slot_3568 == 1 {
                let res_id = m.item.resource_id_344;
                if res_id == 0 {
                    continue;
                }
                let Some((mod_name, raw)) = host.read_resource_entry(res_id) else {
                    continue;
                };
                if let Ok(mut sc) = SceneryCarRes156::decode_exact(&raw) {
                    let room_name = host.node_name(m.item.room).unwrap_or_default();
                    sc.mat = m.active_matrix().m;
                    sc.room_name = encode_cp1251_fixed::<32>(&room_name);
                    let sc_kind = if res_id / 1000 != 0 {
                        res_id / 1000
                    } else {
                        200
                    };
                    host.write_resource_entry(res_id, sc_kind, &mod_name, &sc.to_bytes(), true);
                }
            }
        }
    }

    /// Retail `Vehicle_Destruct` (`vehicle.cpp:3213-3277`):
    /// handles copter `PlacedObjRes160` save at `copter_res_id_20948 + 300_000` + copter destroy,
    /// OR cab destroy + model cluster refcount decrement (`on_model_cluster_ref(acquire=false)`),
    /// then frees owned `MoverId` and `TruckCarId`.
    #[allow(clippy::too_many_arguments)]
    pub fn vehicle_destruct_full<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        copters: &mut CopterManager,
        histories: &mut HistoryRegistry,
        id_pool: &mut ObjectIdPool,
        host: &mut H,
    ) -> bool {
        let Some((body_id, cab_id, copter_id, i9548, car_type, sub_model, copter_res_id)) =
            self.get(id).map(|v| {
                (
                    v.body,
                    v.cab,
                    v.copter,
                    v.i9548,
                    v.car_type,
                    v.sub_model_20396,
                    v.copter_res_id_20948,
                )
            })
        else {
            return false;
        };

        if i9548 == 5 {
            let mut kind = 3i32;
            let mut other = 0i32;
            let mut speed_tag = 1_142_292_480i32; // 600.0f
            if let Some(cid) = copter_id
                && let Some(c) = copters.get(cid)
            {
                kind = c.mode;
                speed_tag = c.speed_tag();
                if let Some(target_car) = c.target
                    && let Some(tv) = self.get(target_car)
                    && fleet.get(tv.body).is_some_and(|tb| tb.item.flag_1204 == 0)
                {
                    other = tv.i9544;
                }
            }
            if let Some(body) = fleet.get(body_id) {
                let res_id = copter_res_id + 300_000;
                let prev = host.read_resource_entry(res_id);
                let prev_rec = prev
                    .as_ref()
                    .and_then(|(_, raw)| PlacedObjRes160::decode_exact(raw).ok());
                let prev_mod = prev.as_ref().map(|(m, _)| m.as_str()).unwrap_or("");
                let is_map_mod = |s: &String| !s.is_empty() && !s.eq_ignore_ascii_case("common");

                let room_name = host.node_name(body.item.room).unwrap_or_default();
                let room_name_bytes = if !room_name.is_empty() {
                    encode_cp1251_fixed::<32>(&room_name)
                } else if let Some(ref p) = prev_rec {
                    p.room_name
                } else {
                    [0u8; 32]
                };
                let model_name = host
                    .node_name(body.item.model_node)
                    .filter(|s| !s.is_empty());
                let obj_name_bytes = if let Some(m) = model_name {
                    encode_cp1251_fixed::<32>(&m)
                } else if let Some(ref p) = prev_rec
                    && p.obj_name[0] != 0
                {
                    p.obj_name
                } else {
                    encode_cp1251_fixed::<32>(&body.scenery.node_name)
                };
                // Retail `Vehicle_Destruct` : resolve owning map cluster from
                // the room/owner node, never from the dynamic `host_node` in `common`.
                let room_owner = host.node_owner(body.item.room);
                let room_root = host.node_root(body.item.room);
                let mod_name = host
                    .node_name(room_owner)
                    .filter(is_map_mod)
                    .or_else(|| host.node_name(body.item.owner_node).filter(is_map_mod))
                    .or_else(|| host.node_name(room_root).filter(is_map_mod))
                    .or_else(|| (!prev_mod.is_empty()).then(|| prev_mod.to_owned()))
                    .or_else(|| {
                        (!body.scenery.resource_cluster_name.is_empty())
                            .then(|| body.scenery.resource_cluster_name.clone())
                    })
                    .or_else(|| {
                        let live_owner = host.node_owner(body.item.host_node);
                        host.node_name(live_owner).filter(is_map_mod)
                    })
                    .unwrap_or_default();
                let rec = PlacedObjRes160 {
                    type_idx: car_type,
                    kind,
                    other_id: other,
                    field12: body.item.net_slave_372,
                    field16: body.item.i364,
                    vel: body.item.vel,
                    ang_vel: body.item.local_spin,
                    mat: body.item.mat500.m,
                    param92: speed_tag,
                    room_name: room_name_bytes,
                    obj_name: obj_name_bytes,
                };
                host.write_resource_entry(res_id, 300, &mod_name, &rec.to_bytes(), false);
            }
            if let Some(cid) = copter_id {
                copters.destroy(cid);
            }
            self.globals.copter_cluster_ref_6ef1f0 =
                (self.globals.copter_cluster_ref_6ef1f0 - 1).max(0);
            if self.globals.copter_cluster_ref_6ef1f0 == 0 {
                host.on_model_cluster_ref(COPTER_CLUSTER_CAR_TYPE, 0, false);
            }
        } else {
            if let Some(cid) = cab_id {
                cabs.destroy_cab(cid, histories);
            }
            if let Some(cm) = usize::try_from(car_type)
                .ok()
                .and_then(|i| self.car_models.get_mut(i))
                && let Some(si) = usize::try_from(sub_model).ok().filter(|&s| s < 6)
            {
                cm.cluster_ref_counts_1008[si] -= 1;
                if cm.cluster_ref_counts_1008[si] == 0 && cm.has_cluster_984[si] {
                    host.on_model_cluster_ref(car_type, sub_model, false);
                }
            }
        }

        fleet.destroy_body(body_id, id_pool);
        self.destroy_vehicle(id)
    }

    // --- Misc Live Vehicle Helpers (`Car_SumAbs9`, `Car_HasInput`, `Car_53fcd0`, `SetFlag1204`,
    //     `Car_Place`, `Car_ApplyPlacement`, `Car_Set54c880`, `Car_NamePart`, `Car_Set54c9d0`/`ca20`/`c8d0`,
    //     `Car_ResetSane`, `Car_FlasherKick`, `Car_546ad0`) ---

    /// Retail `Car_SumAbs9` (`vehicle.cpp:1521`) & tractor `Car_55e470` (`1771`).
    #[must_use]
    pub fn car_sum_abs9(&self, id: TruckCarId, fleet: &MoverFleet) -> i32 {
        let Some(v) = self.get(id) else {
            return 0;
        };
        let mut s = fleet.get(v.body).map_or(0, |b| {
            b.damage_slots
                .iter()
                .take(9)
                .map(|d| d.progress.step.abs())
                .sum::<i32>()
        });
        if v.kind == VehicleKind::Tractor
            && let Some(tid) = v.hitch_partner
        {
            s += self.car_sum_abs9(tid, fleet);
        }
        s
    }

    /// Retail `Car_HasInput` (`vehicle.cpp:2410`): `(|dp[1].step| + |dp[2].step| + |dp[3].step|) != 0`.
    #[must_use]
    pub fn car_has_input(&self, id: TruckCarId, fleet: &MoverFleet) -> bool {
        let Some(body) = self.get(id).and_then(|v| fleet.get(v.body)) else {
            return false;
        };
        let s: i32 = (1..=3)
            .filter_map(|i| body.damage_slots.get(i))
            .map(|d| d.progress.step.abs())
            .sum();
        s != 0
    }

    /// Retail `Car_53fcd0` (`vehicle.cpp:259`): sets `i9544` and sends kind 1.
    pub fn car_53fcd0<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        val: i32,
        fleet: &MoverFleet,
        host: &mut H,
    ) {
        if let Some(v) = self.get_mut(id) {
            v.i9544 = val;
        }
        self.send_kind_packet(id, 1, fleet, host);
    }

    /// Retail `Car_SetFlag1204` (`vehicle.cpp:1717`).
    pub fn car_set_flag_1204(
        &self,
        id: TruckCarId,
        val: i32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
    ) {
        let Some((body_id, cab_id)) = self.get(id).map(|v| (v.body, v.cab)) else {
            return;
        };
        if let Some(b) = fleet.get_mut(body_id) {
            b.item.flag_1204 = val;
        }
        if let Some(cid) = cab_id
            && let Some(cab) = cabs.get_mut(cid)
        {
            cab.engine.is_player_10048 = i16::from(val != 0);
            cab.engine.w10050 = u16::from(val != 0);
        }
    }

    /// Retail `Car_NamePart` (`vehicle.cpp:1608`, vcall 36 on body): sets body velocity + copter + cab.
    #[allow(clippy::too_many_arguments)]
    pub fn car_name_part<H: SceneHost>(
        &self,
        id: TruckCarId,
        vel: [f32; 3],
        label: &str,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        copters: &mut CopterManager,
        host: &mut H,
    ) {
        let Some((body_id, cab_id, copter_id)) = self.get(id).map(|v| (v.body, v.cab, v.copter))
        else {
            return;
        };
        fleet.set_velocity(body_id, vel, label, host);
        let new_vel = fleet.get(body_id).map_or(vel, |b| b.item.vel);
        if let Some(cid) = copter_id
            && let Some(c) = copters.get_mut(cid)
        {
            c.vel = v3(new_vel);
        }
        if let Some(cid) = cab_id {
            cabs.set_position(cid, v3(vel), host);
        }
    }

    /// Retail `Car_Set54c9d0` (`vehicle.cpp:1540`, vcall 37 on body): sets body spin + copter + cab.
    #[allow(clippy::too_many_arguments)]
    pub fn car_set_54c9d0<H: SceneHost>(
        &self,
        id: TruckCarId,
        spin: [f32; 3],
        label: &str,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        copters: &mut CopterManager,
        host: &mut H,
    ) {
        let Some((body_id, cab_id, copter_id)) = self.get(id).map(|v| (v.body, v.cab, v.copter))
        else {
            return;
        };
        fleet.set_spin(body_id, spin, label, host);
        if let Some(b) = fleet.get(body_id) {
            if let Some(cid) = copter_id
                && let Some(c) = copters.get_mut(cid)
            {
                c.ang_vel = v3(b.item.local_spin);
            }
            if let Some(cid) = cab_id {
                cabs.set_velocity(cid, v3(b.item.world_spin));
            }
        }
    }

    /// Retail `Car_Set54ca20` (`vehicle.cpp:1549`, vcall 38 on body): sets body world spin + copter + cab.
    pub fn car_set_54ca20(
        &self,
        id: TruckCarId,
        world_spin: [f32; 3],
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        copters: &mut CopterManager,
    ) {
        let Some((body_id, cab_id, copter_id)) = self.get(id).map(|v| (v.body, v.cab, v.copter))
        else {
            return;
        };
        fleet.set_world_spin(body_id, world_spin);
        if let Some(b) = fleet.get(body_id)
            && let Some(cid) = copter_id
            && let Some(c) = copters.get_mut(cid)
        {
            c.ang_vel = v3(b.item.local_spin);
        }
        if let Some(cid) = cab_id {
            cabs.set_velocity(cid, v3(world_spin));
        }
    }

    /// Deviation DEV-052: syncs wheeled-suspension and tractor/trailer role flags from
    /// `TruckCarState` onto its owning `MovingBodyState`.
    pub fn sync_mover_collision_meta(&self, id: TruckCarId, fleet: &mut MoverFleet) {
        let Some((body_id, on_wheel, is_tractor, is_trailer)) = self.get(id).map(|v| {
            (
                v.body,
                v.cab.is_some() && v.copter.is_none(),
                v.kind == VehicleKind::Tractor,
                v.kind == VehicleKind::Trailer,
            )
        }) else {
            return;
        };
        if let Some(b) = fleet.get_mut(body_id) {
            b.on_wheel_suspension = on_wheel;
            b.is_tractor = is_tractor;
            b.is_trailer = is_trailer;
        }
    }

    /// Retail `Car_54c8d0` (`vehicle.cpp:1988`, vcall 35 on body): sets body position + copter + mode-1 cab.
    #[allow(clippy::too_many_arguments)]
    pub fn car_54c8d0<H: SceneHost>(
        &self,
        id: TruckCarId,
        room: HostNodeHandle,
        mat: &Mat3x4,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        copters: &mut CopterManager,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let Some((body_id, cab_id, copter_id, in_mode)) = self
            .get(id)
            .map(|v| (v.body, v.cab, v.copter, v.in_mode_10924))
        else {
            return;
        };
        fleet.set_position(body_id, room, mat, host);
        if let Some(cid) = copter_id
            && let Some(c) = copters.get_mut(cid)
        {
            c.set_matrix(room, *mat);
        }
        if in_mode == 1
            && let Some(cid) = cab_id
            && let Some((flags_892, overlap_shifted, b_room, b_mat)) =
                fleet.get_mut(body_id).map(|b| {
                    (
                        b.item.flags_892,
                        std::mem::take(&mut b.overlap_shifted),
                        b.item.room,
                        b.item.mat500,
                    )
                })
        {
            if flags_892 != 0 || overlap_shifted {
                cabs.put_down(cid, 1, room, mat, catalog, startup, host);
            } else if cabs.get(cid).is_some_and(|c| c.snap.tipped_13124 != 0) {
                cabs.place_at(cid, b_room, &b_mat);
            }
        }
    }

    /// Retail `Car_Set54c880` (`vehicle.cpp:1558`) & `Car_Place` (`vehicle.cpp:2426`, `put_down_mode` = 1 vs 2).
    #[allow(clippy::too_many_arguments)]
    pub fn car_place_with_mode<H: SceneHost>(
        &self,
        id: TruckCarId,
        room: HostNodeHandle,
        mat: &Mat3x4,
        put_down_mode: i32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        copters: &mut CopterManager,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let Some((body_id, cab_id, copter_id)) = self.get(id).map(|v| (v.body, v.cab, v.copter))
        else {
            return;
        };
        fleet.set_position(body_id, room, mat, host);
        if let Some(cid) = copter_id
            && let Some(c) = copters.get_mut(cid)
        {
            c.set_matrix(room, *mat);
        }
        if let Some(cid) = cab_id {
            cabs.put_down(cid, put_down_mode, room, mat, catalog, startup, host);
        }
    }

    /// Retail `Car_ApplyPlacement` (`vehicle.cpp:1643`).
    pub fn car_apply_placement<H: SceneHost>(
        &self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        copters: &mut CopterManager,
        host: &mut H,
    ) {
        let Some((body_id, cab_id, copter_id, in_mode)) = self
            .get(id)
            .map(|v| (v.body, v.cab, v.copter, v.in_mode_10924))
        else {
            return;
        };
        let Some((saved_room, mat548, vel452, world_spin464)) = fleet.get(body_id).map(|b| {
            (
                b.item.saved_room,
                b.item.mat548,
                b.item.saved_vel_452,
                b.item.v464,
            )
        }) else {
            return;
        };
        fleet.set_position(body_id, saved_room, &mat548, host);
        fleet.set_velocity(body_id, vel452, "Car_ApplyPlacement", host);
        fleet.set_world_spin(body_id, world_spin464);
        if let Some(cid) = copter_id
            && let Some(c) = copters.get_mut(cid)
        {
            c.set_matrix(saved_room, mat548);
        }
        if in_mode == 1
            && let Some(cid) = cab_id
        {
            cabs.place_at(cid, saved_room, &mat548);
            cabs.set_position(cid, v3(vel452), host);
            cabs.set_velocity(cid, v3(world_spin464));
        }
    }

    /// Retail `Car_ResetSane` (`vehicle.cpp:12856-12891`):
    /// checks active frame position against `15000.0` (falling back to `mat548`, fatal if both out),
    /// velocity (`vel`) against `100.0` (falling back to `saved_vel_452`, then `Sn_Clamp(100000.0, 50.0)`),
    /// and local spin against `30.0 && 100000.0` (falling back to local velocity, then `Sn_Clamp(10000.0, 10.0)`),
    /// then reapplies `(saved_room, mat)`, velocity, and spin.
    #[allow(clippy::too_many_arguments)]
    pub fn car_reset_sane<H: SceneHost>(
        &self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        copters: &mut CopterManager,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        const SN_K_VEL: f32 = f32::from_bits(0x4248_0000); // 50.0f (`g_sn64c448`)
        const SN_K_SPIN: f32 = f32::from_bits(0x4120_0000); // 10.0f (`g_sn64c450`)
        fn sn_clamp(v: [f32; 3], lim: f32, k: f32) -> [f32; 3] {
            if vec3_out_of_box(v, lim) {
                return [0.0; 3];
            }
            let n = v3(v).normalized();
            [
                (f64::from(n.x) * f64::from(k)) as f32,
                (f64::from(n.y) * f64::from(k)) as f32,
                (f64::from(n.z) * f64::from(k)) as f32,
            ]
        }

        let Some(body_id) = self.get(id).map(|v| v.body) else {
            return;
        };
        let Some((mut m, mat548, saved_room, mut v, saved_v, mut w, local_vel)) =
            fleet.get(body_id).map(|b| {
                let m1 = b.active_matrix();
                let lv = b.local_velocity();
                (
                    m1,
                    b.item.mat548,
                    b.item.saved_room,
                    b.item.vel,
                    b.item.saved_vel_452,
                    b.item.local_spin,
                    lv,
                )
            })
        else {
            return;
        };
        if vec3_out_of_box([m.m[9], m.m[10], m.m[11]], 15_000.0) {
            m = mat548;
            if vec3_out_of_box([m.m[9], m.m[10], m.m[11]], 15_000.0) {
                host.on_fatal("Car_ResetSane: position out of bounds");
            }
        }
        if vec3_out_of_box(v, 100.0) {
            v = saved_v;
            if vec3_out_of_box(v, 100.0) {
                v = sn_clamp(v, 100_000.0, SN_K_VEL);
            }
        }
        if vec3_out_of_box(w, 30.0) && vec3_out_of_box(w, 100_000.0) {
            w = local_vel;
            if vec3_out_of_box(w, 30.0) {
                w = sn_clamp(w, 10_000.0, SN_K_SPIN);
            }
        }
        self.car_54c8d0(
            id, saved_room, &m, fleet, cabs, copters, catalog, startup, host,
        );
        self.car_name_part(id, v, "Car_ResetSane_v", fleet, cabs, copters, host);
        self.car_set_54c9d0(id, w, "Car_ResetSane_w", fleet, cabs, copters, host);
    }

    /// Retail `Car_546ad0` (`vehicle.cpp:2004`): selects `CarModelRuntime::sub_group_switch_72`
    /// from `net_mode_10168` before scene hit test.
    pub fn car_546ad0<H: SceneHost>(&self, id: TruckCarId, host: &mut H) {
        let Some(v) = self.get(id) else {
            return;
        };
        let slot = match v.net_mode_10168 {
            1 => 2,
            2 => 0,
            3 => 1,
            _ => return,
        };
        if let Some(cm) = usize::try_from(v.car_type)
            .ok()
            .and_then(|i| self.car_models.get(i))
            && !cm.sub_group_switch_72.is_null()
        {
            host.switch_select(cm.sub_group_switch_72, slot, false);
            host.bind_mover_collision_switch(v.body, cm.sub_group_switch_72, slot);
        }
    }

    /// Retail `Car_FlasherKick` (`vehicle.cpp:12108-12154`):
    /// active only when `effect_21568.state_10176` is `1` or `2`.
    /// `mode == 1` stops the flasher (`state = 4`, records timer); `mode == 0` applies
    /// downward-unit kick `u = (0, 0, -1)` to body velocity, rotated torque `P x Fk` to world spin,
    /// and `(M * P, Fk * 25.0)` to `car_hit`.
    #[allow(clippy::too_many_arguments)]
    pub fn car_flasher_kick<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        local_pt: Vec3,
        mode: i32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) {
        const KU_NEG_ONE: f64 = -1.0; // `g_ku64c938 = 0xbf800000`
        let Some((state, body_id)) = self.get(id).map(|v| (v.effect_21568.state_10176, v.body))
        else {
            return;
        };
        if state != 1 && state != 2 {
            return;
        }
        if mode != 0 {
            if mode == 1 {
                let now = host.game_time() as f32;
                if let Some(v) = self.get_mut(id) {
                    v.effect_21568.end(4);
                    v.effect_21568.stop_time_8 = now;
                }
            }
            return;
        }
        let Some((mat692, vel, world_spin, mass, m1)) = fleet.get(body_id).map(|b| {
            (
                b.item.mat692,
                b.item.vel,
                b.item.world_spin,
                b.item.mass_3268,
                b.active_matrix(),
            )
        }) else {
            return;
        };
        let p = transform_point_mat(&mat692, local_pt);
        let u = [0.0_f64, 0.0_f64, KU_NEG_ONE]; // `g_kuUp (0,0,1) * -1.0`
        let nv = [
            (f64::from(vel[0]) + u[0]) as f32,
            (f64::from(vel[1]) + u[1]) as f32,
            (f64::from(vel[2]) + u[2]) as f32,
        ];
        let fk = Vec3::new(
            (u[0] * f64::from(mass)) as f32,
            (u[1] * f64::from(mass)) as f32,
            (u[2] * f64::from(mass)) as f32,
        );
        let tx = (f64::from(fk.z) * f64::from(p.y) - f64::from(fk.y) * f64::from(p.z)) as f32;
        let ty = (f64::from(p.z) * f64::from(fk.x) - f64::from(fk.z) * f64::from(p.x)) as f32;
        let tz = (f64::from(fk.y) * f64::from(p.x) - f64::from(p.y) * f64::from(fk.x)) as f32;
        let r = &m1.m;
        let w = [
            (f64::from(tz) * f64::from(r[6])
                + f64::from(ty) * f64::from(r[3])
                + f64::from(tx) * f64::from(r[0])) as f32,
            (f64::from(tz) * f64::from(r[7])
                + f64::from(ty) * f64::from(r[4])
                + f64::from(tx) * f64::from(r[1])) as f32,
            (f64::from(tz) * f64::from(r[8])
                + f64::from(ty) * f64::from(r[5])
                + f64::from(tx) * f64::from(r[2])) as f32,
        ];
        let ns = [
            world_spin[0] + w[0],
            world_spin[1] + w[1],
            world_spin[2] + w[2],
        ];
        fleet.set_world_spin(body_id, ns);
        fleet.set_velocity(body_id, nv, "", host);
        let world_p = transform_point_mat(&m1, p);
        let fk25 = fk.scale(25.0);
        self.car_hit(id, world_p, fk25, fleet, cabs, catalog, ai, ai_host, host);
    }

    /// Retail `Car_PlaceByRecord` (`vehicle.cpp:3997-4031`): places body mass/inertia/mat692
    /// and transforms model hull/wheel points into `active_pts`/`first_pts` then updates planes.
    pub fn car_place_by_record(
        &self,
        id: TruckCarId,
        mass: f32,
        inertia: [f32; 3],
        mat692: Mat3x4,
        fleet: &mut MoverFleet,
        catalog: &CarCatalog,
    ) {
        let Some((body_id, car_type)) = self.get(id).map(|v| (v.body, v.car_type)) else {
            return;
        };
        let Some(rec) = car_type_record(catalog, car_type) else {
            return;
        };
        if let Some(body) = fleet.get_mut(body_id) {
            body.item.mass = mass;
            body.item.mass_3268 = mass;
            body.item.inertia_v404 = inertia;
            body.item.inertia_3288 = inertia;
            body.item.mat692 = mat692;
            body.item.mat740 = mat692.inverse();

            body.active_pts.clear();
            for p in rec.pts_4.iter().take(rec.num_pts_4.clamp(0, 4) as usize) {
                body.active_pts
                    .push(arr3(transform_point_mat(&mat692, v3(*p))));
            }
            body.first_pts.clear();
            for p in rec.pts_a.iter().take(rec.num_pts_a.clamp(0, 20) as usize) {
                body.first_pts
                    .push(arr3(transform_point_mat(&mat692, v3(*p))));
            }
            for p in rec.pts_b.iter().take(rec.num_pts_b.clamp(0, 20) as usize) {
                body.first_pts
                    .push(arr3(transform_point_mat(&mat692, v3(*p))));
            }
        }
        fleet.update_planes(body_id);
    }

    /// Retail `Car_ApplySettings` (`vehicle.cpp:1191-1224`): unpacks guest net state and applies telemetry/flags.
    pub fn car_apply_settings<H: SceneHost>(
        &mut self,
        id: TruckCarId,
        hdr: &NetVehInHeader,
        packed: &[u8],
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        host: &mut H,
    ) -> Result<NetVehUnpacked, String> {
        const QUARTER_PI_F64: f64 = f64::from_bits(0x3fe9_21fb_5444_2d18);
        const INV_127_F64_LOCAL: f64 = f64::from_bits(0x3f80_2040_8102_0408);

        if let Some(v) = self.get_mut(id) {
            v.draw_guard_3572 = 2;
        }
        let u = net_veh_in_get(hdr, packed)?;
        self.car_set_flag_1204(id, (u.flags_10164 & 1) as i32, fleet, cabs);
        let body_id = if let Some(v) = self.get_mut(id) {
            v.net_flags_10164 = u.flags_10164;
            v.net_mode_10168 = u.mode_10168;
            v.net_steer_10180 = u.steer_10180;
            v.net_wheel_ids_10181 = u.wheel_ids_10181;
            v.net_wheel_angles_10192 = u.wheel_angles_10192;
            v.dust_rumble_10224 = u.dust_rumble_10224;
            v.lamp_flag_10274 = u.lamp_flag_10274;
            for j in 0..4 {
                v.lamp_pos_10284[j].z = u.lamp_pos_z_10284[j];
                v.lamp_dir_10332[j] = u.lamp_dir_10332[j];
            }
            v.lamp_mask_10273 = u.lamp_mask_10273;
            let t = f64::from(u.steer_10180) / QUARTER_PI_F64;
            v.speed_20960 = (t * INV_127_F64_LOCAL) as f32;
            v.gear_20996 = i32::from(u.gear_10272);
            v.wear_20992 = v.net_wear_10416;
            if u.has_player_tail {
                v.launch_speed_20964 = u.speed_10260;
                v.rpm_20968 = u.rpm_10264;
                v.rpm2_20972 = u.rpm_10264;
                v.odo_20980 = u.odo_10256;
                v.throttle_20984 = u.throttle_10268;
                v.fuel_20988 = u.fuel_10380;
                v.random_step_21004 = u.random_step_10384;
                v.puncture_21008 = u.puncture_10388;
                v.engine_state_21012 = u.engine_state_10392;
                v.auto_21024 = u.auto_gearbox_10396;
                v.gearbox_wear_21016 = u.gearbox_wear_10400;
                v.flag_21020 = u.brake_active_10404;
                v.skid_21032 = u.skid_10408;
                v.skid_21036 = u.skid_10412;
            }
            let fl = u.flags_10164;
            v.flag_21000 = (fl & 2) as i32;
            v.sync_lights_night_20916 = ((fl >> 3) & 1) as i32;
            v.sync.flags_20920 = (((fl >> 2) & 1) + ((fl >> 3) & 2)) as i32;
            v.sync_light_20856 = ((fl >> 5) & 1) as i32;
            v.sync_light_20860 = ((fl >> 6) & 1) as i32;
            v.flag_21028 = ((fl >> 17) & 1) as i32;
            v.sync_flag_20928 = ((fl >> 18) & 1) as i32;
            Some(v.body)
        } else {
            None
        };
        if let Some(bid) = body_id {
            fleet.frame_moving_item(bid, host);
        }
        self.car_546ad0(id, host);
        if let Some(v) = self.get_mut(id) {
            v.draw_guard_3572 = 0;
        }
        Ok(u)
    }

    // --- High-Level Factory Configuration Helpers (`Vehicle_Construct*`) ---

    /// Applies retail model/type construction metadata (`cab.engine.game_mode_10092` for
    /// `mass < 4000.0` / `bmwM5`, cluster refcount acquisition, `weights_10432`, `cargo_hold`).
    #[allow(clippy::too_many_arguments)]
    pub fn configure_vehicle_from_model<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        car_type: i32,
        sub_model: i32,
        is_copter: bool,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        let (is_bmw, mass, wheel_cnt) = {
            let rec = car_type_record(catalog, car_type);
            let cm = usize::try_from(car_type)
                .ok()
                .and_then(|i| self.car_models.get(i));
            (
                cm.is_some_and(|c| c.body_node_is_bmw_m5),
                rec.map_or(2000.0, |r| r.mass_96),
                rec.map_or(4, |r| r.wheel_count_2144.clamp(0, MAX_WHEELS as i32)),
            )
        };
        let cab_id = if let Some(v) = self.get_mut(id) {
            v.car_type = car_type;
            v.sub_model_20396 = sub_model;
            v.base_mass_9552 = mass;
            v.wheel_count_10424 = wheel_cnt;
            v.driven_wheels_10428 = wheel_cnt;
            v.weights_10432 = mass_shares(wheel_cnt);
            if is_copter {
                v.i9548 = 5;
                v.sync_flags_20900 &= 0xFFFF_FE7F;
            }
            if let Some(rec) = car_type_record(catalog, car_type) {
                v.cargo_hold.init_from_type(rec);
            }
            // Retail `Car_Reset` (`Cr_Ramps`, `vehicle.cpp`): initialize all 8 vehicle upgrade ramps.
            let ramp_specs: [(f32, f32, f32, f32, f32, f32); VEHICLE_RAMP_COUNT] = [
                (1.0, 1.0, 1.0, 0.3, 0.3, 1.0),
                (1.0, 1.0, 1.0, 0.3, 0.3, 1.0),
                (2.0, 1.0, 1.0, 1.0, 0.2, 1.0),
                (0.0, 1.0, 1.0, 0.0, 1.0, 1.0),
                (0.0, 0.0, 1.0, 0.0, 4.0, 4.0),
                (0.0, 1.0, 1.0, 0.0, 1.0, 1.0),
                (0.0, 1.0, 1.0, 0.0, 1.0, 1.0),
                (0.0, 1.0, 1.0, 0.0, 1.0, 1.0),
            ];
            for (r, (b0, c0, d0, b1, c1, d1)) in v.ramps_21152.iter_mut().zip(ramp_specs) {
                r.set_range(0, b0, c0, d0);
                r.set_range(1, b1, c1, d1);
            }
            v.cab
        } else {
            None
        };
        if let Some(cid) = cab_id
            && let Some(c) = cabs.get_mut(cid)
        {
            c.engine.game_mode_10092 = if is_bmw {
                2
            } else if mass < 2000.0 {
                1
            } else {
                0
            };
        }
        if !is_copter
            && let Some(cm) = usize::try_from(car_type)
                .ok()
                .and_then(|i| self.car_models.get_mut(i))
            && let Some(si) = usize::try_from(sub_model).ok().filter(|&s| s < 6)
        {
            cm.cluster_ref_counts_1008[si] += 1;
            if cm.cluster_ref_counts_1008[si] == 1 && cm.has_cluster_984[si] {
                host.on_model_cluster_ref(car_type, sub_model, true);
            }
        }
    }

    /// Retail `Car_Set54c880` (`vehicle.cpp:1558`): places body, copter (if any), and cab with `mode = 1`.
    #[allow(clippy::too_many_arguments)]
    pub fn car_set_54c880<H: VehicleHost>(
        &self,
        id: TruckCarId,
        room: HostNodeHandle,
        mat: &Mat3x4,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        copters: &mut CopterManager,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        self.car_place_with_mode(
            id, room, mat, 1, fleet, cabs, copters, catalog, startup, host,
        );
    }

    /// Retail `Car_LookAtSign` (`vehicle.cpp:7405`): casts a sign-detection ray along the car's
    /// forward axis (`SceneQueryKind::LookAtSign`) and toggles `K_HFLAG_%03d` and `K_FLAG_%03d` (1..=4).
    pub fn car_look_at_sign<H: VehicleHost>(
        &self,
        id: TruckCarId,
        fleet: &MoverFleet,
        host: &mut H,
    ) {
        const LK_COS45: f64 = f64::from_bits(0x3fe6_9fbe_76c8_b439);
        let Some(v) = self.get(id) else {
            return;
        };
        if v.look_at_node_10920.is_null() {
            return;
        }
        let Some(body) = fleet.get(v.body) else {
            return;
        };
        let p = body.item.probe_3448;
        let m548 = &body.item.mat548.m;
        let m500 = &body.item.mat500.m;
        let from = Vec3::new(
            (f64::from(m548[3]) * f64::from(p[1])
                + f64::from(m548[6]) * f64::from(p[2])
                + f64::from(p[0]) * f64::from(m548[0])
                + f64::from(m548[9])) as f32,
            (f64::from(m548[1]) * f64::from(p[0])
                + f64::from(m548[4]) * f64::from(p[1])
                + f64::from(m548[7]) * f64::from(p[2])
                + f64::from(m548[10])) as f32,
            (f64::from(m548[2]) * f64::from(p[0])
                + f64::from(m548[5]) * f64::from(p[1])
                + f64::from(m548[8]) * f64::from(p[2])
                + f64::from(m548[11])) as f32,
        );
        let u = Vec3::new(m500[3], m500[4], m500[5]);
        let q = Vec3::new(
            (f64::from(m500[6]) * f64::from(p[2])
                + f64::from(m500[3]) * f64::from(p[1])
                + f64::from(p[0]) * f64::from(m500[0])
                + f64::from(m500[9])) as f32,
            (f64::from(m500[7]) * f64::from(p[2])
                + f64::from(m500[4]) * f64::from(p[1])
                + f64::from(m500[1]) * f64::from(p[0])
                + f64::from(m500[10])) as f32,
            (f64::from(m500[8]) * f64::from(p[2])
                + f64::from(m500[5]) * f64::from(p[1])
                + f64::from(m500[2]) * f64::from(p[0])
                + f64::from(m500[11])) as f32,
        );
        let w = Vec3::new(
            (f64::from(m500[9]) - f64::from(m548[9])) as f32,
            (f64::from(m500[10]) - f64::from(m548[10])) as f32,
            (f64::from(m500[11]) - f64::from(m548[11])) as f32,
        );
        let dot_wu = f64::from(w.z) * f64::from(u.z)
            + f64::from(w.y) * f64::from(u.y)
            + f64::from(w.x) * f64::from(u.x);
        let to = if dot_wu > 0.0 { q + u } else { q - u };
        let Some(hit) = host.query_scene(
            SceneQueryKind::LookAtSign,
            Some(v.body),
            v.look_at_node_10920,
            from,
            to,
            body.item.radius_3284,
        ) else {
            return;
        };
        if (hit.raw_flags & 1) == 0 {
            return;
        }
        let Some(mat) = hit.material else {
            return;
        };
        if v.in_mode_10924 == 1 && mat.kind0 != 77 {
            return;
        }
        let b1 = format!("K_HFLAG_{:03}", mat.kind1);
        let b2 = format!("K_FLAG_{:03}", mat.kind1);
        let a = host.scene_find_node(HostNodeHandle::NULL, &b1);
        let b = host.scene_find_node(HostNodeHandle::NULL, &b2);
        if a.is_null() {
            return;
        }
        host.switch_select(a, 1, true);
        if b.is_null() {
            return;
        }
        let nx = -(f64::from(hit.normal.x)) as f32;
        let ny = -(f64::from(hit.normal.y)) as f32;
        if f64::from(ny) > LK_COS45 {
            host.switch_select(b, 1, true);
        } else if f64::from(nx) > LK_COS45 {
            host.switch_select(b, 2, true);
        } else if f64::from(-ny) > LK_COS45 {
            host.switch_select(b, 3, true);
        } else if f64::from(-nx) > LK_COS45 {
            host.switch_select(b, 4, true);
        }
    }

    /// Retail `Car_OnMessage` (`vehicle.cpp:2392`):
    /// runs `SceneObj_OnMessage` first, validates `packet[0..4] == body.item.net_id_1188` (fatal otherwise),
    /// then dispatches car message kinds `5` (`Car_PlaceByRecord`), `7` (`Car_Restore546480`),
    /// `8` (`Car_Command`), `9` (`Car_SetBytes` bounds check + known-field patch), and `11` (`Car_Restore546300`).
    pub fn car_on_message<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        packet: &[u8],
        fleet: &mut MoverFleet,
        catalog: &CarCatalog,
        host: &mut H,
    ) -> bool {
        let Some(body_id) = self.get(id).map(|v| v.body) else {
            return false;
        };
        if packet.len() < 8 {
            return false;
        }
        let msg_id = i32::from_le_bytes([packet[0], packet[1], packet[2], packet[3]]);
        let msg_kind = i32::from_le_bytes([packet[4], packet[5], packet[6], packet[7]]);
        let expected = fleet.get(body_id).map_or(0, |b| b.item.net_id_1188);
        if msg_id != expected {
            host.on_fatal("Car_OnMessage: target id mismatch");
            return false;
        }
        if fleet.scene_obj_on_message(body_id, packet, host) {
            return true;
        }
        let payload = &packet[8..];
        match msg_kind {
            5 => {
                if payload.len() >= 64 {
                    let rd_f32 = |o: usize| -> f32 {
                        f32::from_le_bytes([
                            payload[o],
                            payload[o + 1],
                            payload[o + 2],
                            payload[o + 3],
                        ])
                    };
                    let mass = rd_f32(0);
                    let inertia = [rd_f32(4), rd_f32(8), rd_f32(12)];
                    let mut m = [0.0f32; 12];
                    for (i, dst) in m.iter_mut().enumerate() {
                        *dst = rd_f32(16 + i * 4);
                    }
                    self.car_place_by_record(
                        id,
                        mass,
                        inertia,
                        Mat3x4::from_array(m),
                        fleet,
                        catalog,
                    );
                }
                true
            }
            7 => {
                if let Ok(arr) = <[u8; 187]>::try_from(&payload[..payload.len().min(187)]) {
                    self.car_restore_546480(id, &arr);
                }
                true
            }
            8 => {
                if payload.len() >= 8 {
                    let k = i32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
                    let val = i32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
                    self.car_command(id, k, val, fleet, host);
                }
                true
            }
            9 => {
                if payload.len() >= 8 {
                    let off = i32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
                    let size = i32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
                    if (off as u32) >= 21_880 {
                        host.on_fatal(&format!("Car_SetBytes: offset {off} >= 21880"));
                        return true;
                    }
                    let bytes = &payload[8..];
                    if size == 4 && bytes.len() >= 4 {
                        let w = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                        let f = f32::from_bits(w as u32);
                        if let Some(v) = self.get_mut(id) {
                            match off {
                                9544 => v.i9544 = w,
                                9596 => v.cargo_hold.state.flag_40 = w,
                                10416 => v.net_wear_10416 = f,
                                20900 => v.sync_flags_20900 = w as u32,
                                20920 => v.sync.flags_20920 = w,
                                20924 => v.sync_siren_20924 = w,
                                20960 => v.speed_20960 = f,
                                20964 => v.launch_speed_20964 = f,
                                20968 => v.rpm_20968 = f,
                                20988 => v.fuel_20988 = f,
                                20996 => v.gear_20996 = w,
                                21020 => v.flag_21020 = w,
                                21024 => v.auto_21024 = w,
                                // shortcut: Car_SetBytes covers the 13 known Cutover-2 vehicle fields; widen if MP traces hit another offset.
                                _ => {}
                            }
                        }
                    }
                }
                true
            }
            11 => {
                if let Ok(arr) = <[u8; 21]>::try_from(&payload[..payload.len().min(21)]) {
                    self.car_restore_546300(id, &arr, fleet);
                }
                true
            }
            _ => false,
        }
    }

    /// Retail `SceneObj_DispatchCommand` (`moving_items.cpp:268`) with unified car/mover dispatch.
    pub fn scene_obj_dispatch_command<H: VehicleHost>(
        &mut self,
        command: i32,
        scene_command_code: i32,
        packet: &[u8],
        fleet: &mut MoverFleet,
        catalog: &CarCatalog,
        host: &mut H,
    ) -> bool {
        if command != scene_command_code || packet.len() < 8 {
            return false;
        }
        let target_key = i32::from_le_bytes([packet[0], packet[1], packet[2], packet[3]]);
        let Some(mover) = fleet.find_by_command_id(target_key) else {
            return false;
        };
        if let Some(car_id) = self.find_by_body(mover) {
            let _ = self.car_on_message(car_id, packet, fleet, catalog, host);
        } else {
            let _ = fleet.scene_obj_on_message(mover, packet, host);
        }
        true
    }

    /// High-level retail `Vehicle_Construct` (`vehicle.cpp:12251`) over an already-spawned
    /// body & cab: links cab, configures model/class/cab `game_mode_10092`, copies cab frame
    /// into `sync.mat_20640`, and calls `car_556040(1)`.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_vehicle_full<H: VehicleHost>(
        &mut self,
        body: MoverId,
        cab: CabId,
        car_type: i32,
        player: Option<PlayerId>,
        resource_id: i32,
        kind: VehicleKind,
        cab_dispatch: CabDispatchKind,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        host: &mut H,
    ) -> TruckCarId {
        let id = self.spawn_vehicle(SpawnVehicleParams {
            kind,
            cab_dispatch,
            body,
            cab: Some(cab),
            car_type,
            resource_id,
        });
        let (cab_room, cab_mat) = cabs
            .get(cab)
            .map_or((HostNodeHandle::NULL, Mat3x4::IDENTITY), |c| {
                (c.pose.room244, c.pose.mat16)
            });
        if let Some(v) = self.get_mut(id) {
            v.player = player;
            v.in_mode_10924 = 1;
            v.sync_room = cab_room;
            v.sync.mat_20640 = cab_mat;
        }
        self.configure_vehicle_from_model(id, car_type, 0, false, cabs, catalog, host);
        id
    }

    /// High-level retail `Truck55eaa0_Construct` (`vehicle.cpp:4337`): spawns vehicle as
    /// `VehicleKind::Trailer`, sets `not_towed_20936 = 1`, puts cab on manual with engine started
    /// and brake held (`brake_key = 1`, `pedal_brake = 1.0`), and applies type vector.
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_trailer_truck<H: VehicleHost>(
        &mut self,
        body: MoverId,
        cab: CabId,
        car_type: i32,
        player: Option<PlayerId>,
        resource_id: i32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        histories: &mut HistoryRegistry,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> TruckCarId {
        let id = self.spawn_vehicle_full(
            body,
            cab,
            car_type,
            player,
            resource_id,
            VehicleKind::Trailer,
            CabDispatchKind::PhysicsOnly,
            cabs,
            catalog,
            host,
        );
        if let Some(v) = self.get_mut(id) {
            v.not_towed_20936 = 1;
        }
        cabs.set_auto_gearbox(cab, 0);
        cabs.start_engine(cab, histories, host);
        if let Some(c) = cabs.get_mut(cab) {
            c.engine.brake_key_10006 = 1;
            c.engine.pedal_brake_10000 = 1.0;
        }
        self.car_apply_type_vec(id, fleet, cabs, catalog, startup, host);
        self.sync_mover_collision_meta(id, fleet);
        id
    }

    /// High-level retail `Tractor_Construct5586f0` (`vehicle.cpp:4356`).
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_tractor_full<H: VehicleHost>(
        &mut self,
        body: MoverId,
        cab: CabId,
        car_type: i32,
        player: Option<PlayerId>,
        resource_id: i32,
        cab_dispatch: CabDispatchKind,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        host: &mut H,
    ) -> TruckCarId {
        let id = self.spawn_vehicle_full(
            body,
            cab,
            car_type,
            player,
            resource_id,
            VehicleKind::Tractor,
            cab_dispatch,
            cabs,
            catalog,
            host,
        );
        if let Some(v) = self.get_mut(id) {
            v.not_towed_20936 = 1;
        }
        id
    }

    /// High-level retail `Vehicle_ConstructCopter` (`vehicle.cpp:12293`).
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_copter_vehicle<H: VehicleHost>(
        &mut self,
        body: MoverId,
        copter: CopterId,
        car_type: i32,
        resource_id: i32,
        fleet: &mut MoverFleet,
        copters: &CopterManager,
        host: &mut H,
    ) -> TruckCarId {
        let id = self.spawn_vehicle(SpawnVehicleParams {
            kind: VehicleKind::Standard,
            cab_dispatch: CabDispatchKind::PhysicsOnly,
            body,
            cab: None,
            car_type,
            resource_id,
        });
        let (room, mat) = copters
            .get(copter)
            .map_or((HostNodeHandle::NULL, Mat3x4::IDENTITY), |c| (c.room, c.m0));
        if let Some(v) = self.get_mut(id) {
            v.copter = Some(copter);
            v.in_mode_10924 = 5;
            v.sync_room = room;
            v.sync.mat_20640 = mat;
            v.i9548 = 5;
            v.sync_flags_20900 &= 0xFFFF_FE7F;
            // Retail `Vehicle_ConstructCopter` calls `Car_Register` -> `Car_Reset` (5 `rand()` draws)
            // before clearing `lamp_flicker_phase_20456`.
            for _ in 0..5 {
                let _ = host.rng_i32();
            }
            v.lamp_flicker_phase_20456 = [0.0; 4];
        }
        if let Some(b) = fleet.get_mut(body) {
            b.item.flags_1196 |= 0x100;
        }
        self.globals.copter_cluster_ref_6ef1f0 += 1;
        if self.globals.copter_cluster_ref_6ef1f0 == 1 {
            host.on_model_cluster_ref(COPTER_CLUSTER_CAR_TYPE, 0, true);
        }
        id
    }

    /// High-level retail `CopCar_Construct` (`effects.cpp:2310`).
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_cop_car<H: VehicleHost>(
        &mut self,
        body: MoverId,
        cab: CabId,
        car_type: i32,
        player: Option<PlayerId>,
        resource_id: i32,
        cop_kind_21880: i32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> TruckCarId {
        let id = self.spawn_vehicle_full(
            body,
            cab,
            car_type,
            player,
            resource_id,
            VehicleKind::Standard,
            CabDispatchKind::AiDriver,
            cabs,
            catalog,
            host,
        );
        self.car_apply_type_vec(id, fleet, cabs, catalog, startup, host);
        if let Some(v) = self.get_mut(id) {
            v.cop_kind_21880 = cop_kind_21880;
            v.sync.cop_timer_21912 = 0.0;
            v.sync.cop_shot_21924 = 0;
        }
        id
    }
}
