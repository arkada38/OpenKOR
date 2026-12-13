use openkor_ai::ids::PlayerId;
use openkor_formats::b3d::B3dInts3;
use openkor_formats::wire::WireCodec;
use openkor_formats::wire::truck::{CopterItemRes76, PlacedObjRes160};
use openkor_math::{Mat3x4, Vec3};
use openkor_road::PositionId;
use openkor_scene::{BoundingSphere, ClusterId, NodeId, SceneNode, SceneNodeKind, SceneShape};

use crate::ai_driver::{AiVehicleId, car_launch};
use crate::host::{HostNodeHandle, SceneQueryKind};
use crate::ids::TruckCarId;
use crate::native_host::{
    NativeWorldHost, SplitNativeAiHost, fresh_vehicle_desc, write_cstr_bytes,
};
use crate::native_scene::NativeSceneAdapter;
use crate::world_math::matrix_from_pos_angles;

use super::{DEG_TO_RAD, HeadlessMenuShell, ScenarioRunner, ScnEntityTracker, TrackedAiTrucker};

const RETAIL_COPTER_PATROL_RADIUS_BITS: i32 = 600.0_f32.to_bits() as i32;

impl ScenarioRunner {
    fn apply_car_velocity(
        car: TruckCarId,
        vel: [f32; 3],
        wake_mode3: bool,
        host: &mut NativeWorldHost,
    ) {
        let Some((body, cab_opt)) = host.world.core.vehicles.get(car).map(|v| (v.body, v.cab))
        else {
            return;
        };
        host.world
            .core
            .fleet
            .set_velocity(body, vel, "scenario_set_vel", &mut host.env);
        if wake_mode3 {
            if let Some(v) = host.world.core.vehicles.get_mut(car) {
                v.in_mode_10924 = 1;
            }
            if let Some(cid) = cab_opt {
                host.world.core.cabs.set_mode(cid, 3);
            }
        }
        if let Some(cid) = cab_opt {
            host.world.core.cabs.set_position(
                cid,
                Vec3::new(vel[0], vel[1], vel[2]),
                &mut host.env,
            );
        }
    }

    pub(super) fn zero_car_velocity(car: TruckCarId, host: &mut NativeWorldHost) {
        Self::apply_car_velocity(car, [0.0; 3], false, host);
        if let Some((body, cab_opt)) = host.world.core.vehicles.get(car).map(|v| (v.body, v.cab)) {
            host.world
                .core
                .fleet
                .set_spin(body, [0.0; 3], "scenario_zero_spin", &mut host.env);
            if let Some(cid) = cab_opt {
                host.world.core.cabs.set_velocity(cid, Vec3::ZERO);
            }
        }
    }

    pub(super) fn set_forward_speed_kmh(
        &self,
        car: TruckCarId,
        kmh: f32,
        add_delta: bool,
        host: &mut NativeWorldHost,
    ) {
        let Some(body) = host.world.core.vehicles.get(car).map(|v| v.body) else {
            return;
        };
        let Some(new_vel) = host.world.core.fleet.get(body).map(|m| {
            let mat = m.active_matrix();
            let fwd = [mat.m[3], mat.m[4], mat.m[5]];
            let mps = kmh / 3.6;
            if add_delta {
                [
                    m.item.vel[0] + fwd[0] * mps,
                    m.item.vel[1] + fwd[1] * mps,
                    m.item.vel[2] + fwd[2] * mps,
                ]
            } else {
                [fwd[0] * mps, fwd[1] * mps, fwd[2] * mps]
            }
        }) else {
            return;
        };
        Self::apply_car_velocity(car, new_vel, true, host);
        if let Some(tr) = host
            .world
            .core
            .vehicles
            .get(car)
            .and_then(|v| v.hitch_partner)
        {
            Self::apply_car_velocity(tr, new_vel, true, host);
        }
    }

    fn place_car_at(
        car: TruckCarId,
        room: HostNodeHandle,
        mat: &Mat3x4,
        host: &mut NativeWorldHost,
    ) {
        let is_hitched_tractor = host.world.core.vehicles.get(car).is_some_and(|v| {
            v.kind == crate::vehicle::VehicleKind::Tractor && v.hitch_partner.is_some()
        });
        if is_hitched_tractor {
            host.world.core.vehicles.truck_place_with_trailer(
                car,
                room,
                mat,
                2,
                &mut host.world.core.fleet,
                &mut host.world.core.cabs,
                &host.world.core.catalog,
                &host.world.core.startup,
                &mut host.env,
            );
        } else {
            host.world.core.vehicles.car_place_with_mode(
                car,
                room,
                mat,
                2,
                &mut host.world.core.fleet,
                &mut host.world.core.cabs,
                &mut host.world.core.copters,
                &host.world.core.catalog,
                &host.world.core.startup,
                &mut host.env,
            );
        }
        Self::zero_car_velocity(car, host);
    }

    fn compute_trailer_hitch_pose(
        tractor: TruckCarId,
        tr: TruckCarId,
        host: &NativeWorldHost,
    ) -> Option<(HostNodeHandle, Mat3x4)> {
        let tv = host.world.core.vehicles.get(tractor)?;
        let trv = host.world.core.vehicles.get(tr)?;
        let tb = host.world.core.fleet.get(tv.body)?;
        let trb = host.world.core.fleet.get(trv.body)?;
        let car_world = tb.active_matrix();
        let mc = tb.item.mat692.m;
        let mt = trb.item.mat692.m;
        let car_room = tb.item.room;
        let c_rec = host
            .world
            .core
            .catalog
            .types
            .get(usize::try_from(tv.car_type).ok()?)?;
        let t_rec = host
            .world
            .core
            .catalog
            .types
            .get(usize::try_from(trv.car_type).ok()?)?;
        let hc = c_rec.tractor_pt;
        let ht = t_rec.trailer_pt;
        let hitch_z = c_rec.hitch_z;

        let hpx = f64::from(mc[0]) * f64::from(hc[0])
            + f64::from(mc[3]) * f64::from(hc[1])
            + f64::from(mc[6]) * f64::from(hc[2])
            + f64::from(mc[9]);
        let hpy = f64::from(mc[1]) * f64::from(hc[0])
            + f64::from(mc[4]) * f64::from(hc[1])
            + f64::from(mc[7]) * f64::from(hc[2])
            + f64::from(mc[10]);
        let hpz = f64::from(mc[2]) * f64::from(hc[0])
            + f64::from(mc[5]) * f64::from(hc[1])
            + f64::from(mc[8]) * f64::from(hc[2])
            + f64::from(mc[11]);

        let px = f64::from(ht[0]);
        let py = f64::from(ht[1]) + f64::from(hitch_z);
        let pz = f64::from(ht[2]);
        let tpx = f64::from(mt[0]) * px
            + f64::from(mt[3]) * py
            + f64::from(mt[6]) * pz
            + f64::from(mt[9]);
        let tpy = f64::from(mt[1]) * px
            + f64::from(mt[4]) * py
            + f64::from(mt[7]) * pz
            + f64::from(mt[10]);
        let tpz = f64::from(mt[2]) * px
            + f64::from(mt[5]) * py
            + f64::from(mt[8]) * pz
            + f64::from(mt[11]);

        let gx = hpx - tpx;
        let gy = hpy - tpy;
        let gz = hpz - tpz;

        let cw = car_world.m;
        let mut out = cw;
        out[9] = (f64::from(cw[0]) * gx
            + f64::from(cw[3]) * gy
            + f64::from(cw[6]) * gz
            + f64::from(cw[9])) as f32;
        out[10] = (f64::from(cw[1]) * gx
            + f64::from(cw[4]) * gy
            + f64::from(cw[7]) * gz
            + f64::from(cw[10])) as f32;
        out[11] = (f64::from(cw[2]) * gx
            + f64::from(cw[5]) * gy
            + f64::from(cw[8]) * gz
            + f64::from(cw[11])) as f32;
        let tr_room = host
            .env
            .scene
            .query_room_transition(
                car_room,
                Vec3::new(cw[9], cw[10], cw[11]),
                Vec3::new(out[9], out[10], out[11]),
            )
            .filter(|r| !r.is_null())
            .unwrap_or(car_room);
        Some((tr_room, Mat3x4 { m: out }))
    }

    fn sync_attached_trailer_pose(tractor: TruckCarId, host: &mut NativeWorldHost) {
        let Some(tr) = host
            .world
            .core
            .vehicles
            .get(tractor)
            .and_then(|v| v.hitch_partner)
        else {
            return;
        };
        if let Some((tr_room, tr_mat)) = Self::compute_trailer_hitch_pose(tractor, tr, host) {
            Self::place_car_at(tr, tr_room, &tr_mat, host);
        }
    }

    pub(crate) fn place_player_on_road(&mut self, host: &mut NativeWorldHost) {
        let Some(car) = Self::player_car(host) else {
            return;
        };
        let mut ai_host = SplitNativeAiHost::snapshot(&host.world.core, &host.env);
        let _ = host
            .world
            .car_place_on_road(car, true, &mut ai_host, &mut host.env);
        let deferred = std::mem::take(&mut ai_host.deferred);
        host.env
            .flush_deferred_ai(&mut host.world.core, &mut host.world.ai, deferred);
        Self::zero_car_velocity(car, host);
        Self::sync_attached_trailer_pose(car, host);
        if let Some((cur_mat, cur_room)) = host
            .world
            .core
            .vehicles
            .get(car)
            .and_then(|v| host.world.core.fleet.get(v.body))
            .map(|b| (b.active_matrix(), host.env.scene.node_name(b.item.room)))
        {
            host.world.core.player_view.sync_road_checkpoint(
                &mut host.world.core.vehicles,
                car,
                &cur_mat,
                cur_room.as_deref(),
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn teleport_to_xyz(
        &mut self,
        x: f32,
        y: f32,
        z: f32,
        yaw_rad: f32,
        snap_to_road: bool,
        force_room: Option<&str>,
        force_mod: Option<&str>,
        host: &mut NativeWorldHost,
    ) {
        let Some(car) = Self::player_car(host) else {
            return;
        };
        let (mut tx, mut ty, mut tz, mut yaw) = (x, y, z, yaw_rad);
        let mut mod_name = force_mod.map(str::to_owned).unwrap_or_default();
        let mut room_name = force_room.map(str::to_owned).unwrap_or_default();
        // Retail `DoTeleportToXYZ` (`dev_menu.cpp:1253-1266`): if an explicit `force_room`
        // is already loaded in the scene graph, keep it directly instead of switching to an
        // unrelated road module. Otherwise infer `<mod>` from `room_<mod>_<num>` when needed.
        let forced_room_loaded = !room_name.is_empty()
            && !host
                .env
                .scene
                .find_node(HostNodeHandle::NULL, &room_name)
                .is_null();
        if !forced_room_loaded && mod_name.is_empty() && room_name.starts_with("room_") {
            let rest = &room_name[5..];
            if let Some(us) = rest.find('_')
                && us > 0
            {
                mod_name = rest[..us].to_owned();
            }
        }

        if snap_to_road || (!forced_room_loaded && (room_name.is_empty() || mod_name.is_empty())) {
            let mut ai_host = SplitNativeAiHost::snapshot(&host.world.core, &host.env);
            let pid = host.world.ai.get_position_id_v(tx, ty, tz, &mut ai_host);
            if pid.road >= 0 || pid.node >= 0 {
                let rp = host.world.ai.road_get_parameters(pid, &mut ai_host);
                if mod_name.is_empty()
                    && let Some(m) = rp.module_name
                {
                    mod_name = m.to_owned();
                }
                if room_name.is_empty()
                    && let Some(r) = rp.room_name
                {
                    room_name = r.to_owned();
                }
                if snap_to_road {
                    let pt = host.world.ai.road_coordinates_f32(pid, &mut ai_host);
                    let orient = host.world.ai.road_orientation_f32(pid, &mut ai_host);
                    tx = pt[0];
                    ty = pt[1];
                    tz = pt[2] + 0.6;
                    if yaw == 0.0 {
                        yaw = -orient[3].atan2(orient[4]);
                    }
                }
            }
        }

        // Load target module if not already loaded and different from active camera module.
        if !forced_room_loaded
            && !mod_name.is_empty()
            && !room_name.is_empty()
            && !host.env.scene.camera_module.eq_ignore_ascii_case(&mod_name)
        {
            // Rehome human player car + attached trailer to target module and keep them
            // active across pre-unmount deactivation (target may already be mounted as a neighbor).
            let mut skip_ids = Vec::with_capacity(2);
            if let Some(p_rid) = host.world.core.vehicles.get(car).map(|v| v.resource_id) {
                let _ = host.env.resources.bind_module(p_rid, &mod_name);
                skip_ids.push(p_rid);
            }
            if let Some(tr) = Self::attached_trailer(host)
                && let Some(t_rid) = host.world.core.vehicles.get(tr).map(|v| v.resource_id)
            {
                let _ = host.env.resources.bind_module(t_rid, &mod_name);
                skip_ids.push(t_rid);
            }
            host.reload_room_with_deactivation(&mod_name, &room_name, &skip_ids);
        }

        let target_room = if !room_name.is_empty() {
            let r = host.env.scene.find_node(HostNodeHandle::NULL, &room_name);
            if r.is_null() {
                host.env.scene.camera_room
            } else {
                r
            }
        } else {
            host.env.scene.camera_room
        };

        let place_z = if snap_to_road { tz } else { tz + 1.2 };
        let target_mat = matrix_from_pos_angles([tx, ty, place_z], yaw, 0.0, 0.0);
        Self::place_car_at(car, target_room, &target_mat, host);
        Self::sync_attached_trailer_pose(car, host);
        host.env.scene.camera_room = target_room;
        host.env.scene.camera_matrix = target_mat;
        host.world.core.player_view.sync_road_checkpoint(
            &mut host.world.core.vehicles,
            car,
            &target_mat,
            (!room_name.is_empty()).then_some(room_name.as_str()),
        );
    }

    pub(crate) fn teleport_to_town_approach(
        &mut self,
        town_idx: usize,
        entry_idx: i32,
        approach_m: f32,
        host: &mut NativeWorldHost,
    ) -> bool {
        let entry_opt = usize::try_from(entry_idx).ok();
        let pose = host.world.with_ai(&mut host.env, |ai, ah| {
            ai.town_approach_pose(town_idx, entry_opt, approach_m, ah)
        });
        let Some(p) = pose else {
            return false;
        };
        let room_opt = p.room_name.as_deref().filter(|s| !s.is_empty());
        let mod_opt = p.module_name.as_deref().filter(|s| !s.is_empty());
        self.teleport_to_xyz(
            p.pos[0], p.pos[1], p.pos[2], p.yaw_rad, false, room_opt, mod_opt, host,
        );
        true
    }

    pub(super) fn face_player_toward(&self, tx: f32, ty: f32, host: &mut NativeWorldHost) {
        let Some(car) = Self::player_car(host) else {
            return;
        };
        let Some((room, m)) = host
            .world
            .core
            .vehicles
            .get(car)
            .and_then(|v| host.world.core.fleet.get(v.body))
            .map(|b| (b.item.room, b.active_matrix()))
        else {
            return;
        };
        let dx = tx - m.m[9];
        let dy = ty - m.m[10];
        if dx * dx + dy * dy <= 1e-6 {
            return;
        }
        let yaw = -dx.atan2(dy);
        let target_mat = matrix_from_pos_angles([m.m[9], m.m[10], m.m[11]], yaw, 0.0, 0.0);
        Self::place_car_at(car, room, &target_mat, host);
    }

    pub(super) fn find_town_by_spec(&self, spec: &str, host: &NativeWorldHost) -> Option<usize> {
        let s = spec.trim();
        let count = host.world.ai.town_count();
        if count == 0 {
            return None;
        }
        if let Ok(idx) = s.parse::<usize>() {
            // Retail `EnsureCatalogBuilt` (`dev_menu.cpp:440-461`): `g_dmTowns` includes every
            // town with `Ai_TownFirstNodeId(tid) != -1`.
            let mut base_i = 0usize;
            for tid in 0..count {
                if host.world.ai.town_first_node_id(tid) != -1 {
                    if base_i == idx {
                        return Some(tid);
                    }
                    base_i += 1;
                }
            }
            if idx < count {
                return Some(idx);
            }
        }
        let low = s.to_ascii_lowercase();
        for tid in 0..count {
            if let Some(raw) = host.world.ai.town_raw_name(tid)
                && raw.eq_ignore_ascii_case(s)
            {
                return Some(tid);
            }
            if let Some(title) = host.world.ai.town_title(tid)
                && title.eq_ignore_ascii_case(s)
            {
                return Some(tid);
            }
        }
        for tid in 0..count {
            if let Some(raw) = host.world.ai.town_raw_name(tid)
                && raw.to_ascii_lowercase().contains(&low)
            {
                return Some(tid);
            }
            if let Some(title) = host.world.ai.town_title(tid)
                && title.to_ascii_lowercase().contains(&low)
            {
                return Some(tid);
            }
        }
        None
    }

    pub(crate) fn spawn_player_vehicle(
        &mut self,
        veh_idx: usize,
        skin_slot: i32,
        host: &mut NativeWorldHost,
    ) -> bool {
        self.spawn_player_vehicle_ex(veh_idx, skin_slot, false, host)
    }

    /// Replaces the player vehicle in-place; when `preserve_vel` is `true` (interactive `dev_menu`,
    /// `src/engine/dev_menu.cpp:918-920, 1053-1060`), saves and restores linear/angular velocity
    /// after `car_launch` so the spawned vehicle keeps its current speed and heading instead of
    /// lurching along the AI road tangent.
    pub(crate) fn spawn_player_vehicle_ex(
        &mut self,
        veh_idx: usize,
        skin_slot: i32,
        preserve_vel: bool,
        host: &mut NativeWorldHost,
    ) -> bool {
        let Some((grp, sub, ai_idx)) = self.catalog.as_ref().and_then(|c| {
            let ve = c.vehicles.get(veh_idx)?;
            let slot = usize::try_from(skin_slot)
                .ok()
                .filter(|&s| s < ve.skin_subs.len())
                .unwrap_or(0);
            Some((ve.grp, ve.skin_subs[slot], ve.skin_ai_idx[slot]))
        }) else {
            return false;
        };
        let Some(pid) = Self::player_id(host) else {
            return false;
        };
        let old_car = Self::player_car(host);
        let (old_rid, room, mat, mod_name, saved_vel, saved_spin) = match old_car {
            Some(c) => {
                let rid = host
                    .world
                    .core
                    .vehicles
                    .get(c)
                    .map_or(100_000, |v| v.resource_id);
                let (r, m, vel, spin) = host
                    .world
                    .core
                    .vehicles
                    .get(c)
                    .and_then(|v| host.world.core.fleet.get(v.body))
                    .map_or(
                        (
                            host.env.scene.camera_room,
                            Mat3x4::IDENTITY,
                            [0.0; 3],
                            [0.0; 3],
                        ),
                        |b| {
                            (
                                b.item.room,
                                b.active_matrix(),
                                b.item.vel,
                                b.item.local_spin,
                            )
                        },
                    );
                let mn = host
                    .env
                    .resources
                    .get(rid)
                    .and_then(|e| e.module_name.clone())
                    .unwrap_or_else(|| host.env.scene.camera_module.clone());
                (rid, r, m, mn, vel, spin)
            }
            None => (
                100_000,
                host.env.scene.camera_room,
                host.env.scene.camera_matrix,
                host.env.scene.camera_module.clone(),
                [0.0; 3],
                [0.0; 3],
            ),
        };

        // Detach and unload any attached trailer first (`DoSpawnPlayerVehicle`, `dev_menu.cpp:943-948`).
        let old_tr_rid = self.detach_semi_trailer(host);
        if old_tr_rid > 0 {
            Self::unload_resource_rid(old_tr_rid, host);
            self.tracker.trailer_rids.retain(|&r| r != old_tr_rid);
        }
        if host
            .env
            .resources
            .get(old_rid)
            .is_some_and(|e| e.is_locked())
        {
            host.env
                .unload_resource_entry(&mut host.world.core, &mut host.world.ai, old_rid);
        }
        if ai_idx >= 0 {
            host.world.ai.player_set_vehicle_descr_idx(pid, ai_idx);
        }
        let room_name = host.env.scene.node_name(room).unwrap_or_default();
        let desc = fresh_vehicle_desc(grp + sub * 1000, old_rid % 1000, mat.m, &room_name);
        if host.env.resources.get(old_rid).is_none() {
            let _ = host.env.resources.create_entry(old_rid, &mod_name);
        }
        let _ = host
            .env
            .resources
            .set_data(old_rid, &mod_name, desc.to_bytes());
        let sz = host.env.car_cluster_size(grp, sub);
        if let Some(e) = host.env.resources.get_mut(old_rid) {
            e.size = sz;
        }
        host.env.res_players.insert(old_rid, pid);
        host.env
            .charge_resource_entry(&mut host.world.core, &mut host.world.ai, old_rid);
        if let Some(new_car) = Self::player_car(host) {
            if let Some((body_id, cab_opt, cur_mat, cur_room)) =
                host.world.core.vehicles.get(new_car).and_then(|v| {
                    let b = host.world.core.fleet.get(v.body)?;
                    Some((
                        v.body,
                        v.cab,
                        b.active_matrix(),
                        host.env.scene.node_name(b.item.room),
                    ))
                })
            {
                if preserve_vel {
                    host.world.core.fleet.set_velocity(
                        body_id,
                        saved_vel,
                        "SpawnPlayerVehicle",
                        &mut host.env,
                    );
                    host.world.core.fleet.set_spin(
                        body_id,
                        saved_spin,
                        "SpawnPlayerVehicle",
                        &mut host.env,
                    );
                    if let Some(cid) = cab_opt {
                        host.world.core.cabs.set_position(
                            cid,
                            Vec3::new(saved_vel[0], saved_vel[1], saved_vel[2]),
                            &mut host.env,
                        );
                        let world_spin = Vec3::new(saved_spin[0], saved_spin[1], saved_spin[2])
                            .transform_dir(&cur_mat);
                        host.world.core.cabs.set_velocity(cid, world_spin);
                    }
                }
                host.world.core.player_view.sync_road_checkpoint(
                    &mut host.world.core.vehicles,
                    new_car,
                    &cur_mat,
                    cur_room.as_deref(),
                );
            }
            return true;
        }
        false
    }

    pub(crate) fn detach_semi_trailer(&mut self, host: &mut NativeWorldHost) -> i32 {
        let Some(car) = Self::player_car(host) else {
            return 0;
        };
        let Some(tr) = Self::attached_trailer(host) else {
            return 0;
        };
        let rid = host
            .world
            .core
            .vehicles
            .get(tr)
            .map_or(0, |v| v.resource_id);
        let tr_body = host.world.core.vehicles.get(tr).map(|v| v.body);
        let car_body = host.world.core.vehicles.get(car).map(|v| v.body);
        if let Some(v) = host.world.core.vehicles.get_mut(car) {
            v.hitch_partner = None;
            v.not_towed_20936 = 1;
        }
        if let Some(v) = host.world.core.vehicles.get_mut(tr) {
            v.hitch_partner = None;
        }
        if let Some(b) = car_body.and_then(|id| host.world.core.fleet.get_mut(id)) {
            b.attached_body = None;
        }
        if let Some(b) = tr_body.and_then(|id| host.world.core.fleet.get_mut(id)) {
            b.attached_body = None;
        }
        if let Some(pid) = Self::player_id(host)
            && host.world.ai.player_has_trailer_rec(pid)
        {
            host.world.with_ai(&mut host.env, |ai, ah| {
                let _ = ai.loose_semitrailer(pid, ah);
            });
        }
        rid
    }

    pub(super) fn spawn_loose_trailer_ahead(
        &mut self,
        tr_idx: usize,
        skin_slot: i32,
        dist_ahead: f32,
        lat_offset: f32,
        yaw_offset_deg: f32,
        host: &mut NativeWorldHost,
    ) -> Option<(TruckCarId, i32)> {
        let (grp, sub) = self.catalog.as_ref().and_then(|c| {
            let te = c.trailers.get(tr_idx)?;
            let slot = usize::try_from(skin_slot)
                .ok()
                .filter(|&s| s < te.skin_subs.len())
                .unwrap_or(0);
            Some((te.grp, te.skin_subs[slot]))
        })?;
        let car = Self::player_car(host)?;
        let (room, car_mat) = host
            .world
            .core
            .vehicles
            .get(car)
            .and_then(|v| host.world.core.fleet.get(v.body))
            .map(|b| (b.item.room, b.active_matrix()))?;

        let tx = car_mat.m[9] + car_mat.m[3] * dist_ahead + car_mat.m[0] * lat_offset;
        let ty = car_mat.m[10] + car_mat.m[4] * dist_ahead + car_mat.m[1] * lat_offset;
        let mut tz = car_mat.m[11] + car_mat.m[5] * dist_ahead + car_mat.m[2] * lat_offset;
        let mut yaw = -car_mat.m[3].atan2(car_mat.m[4]);

        {
            let mut ai_host = SplitNativeAiHost::snapshot(&host.world.core, &host.env);
            let pid = host.world.ai.get_position_id_v(tx, ty, tz, &mut ai_host);
            if pid.road >= 0 || pid.node >= 0 {
                let pt = host.world.ai.road_coordinates_f32(pid, &mut ai_host);
                let orient = host.world.ai.road_orientation_f32(pid, &mut ai_host);
                let dx = pt[0] - tx;
                let dy = pt[1] - ty;
                if dx * dx + dy * dy < 625.0 {
                    tz = pt[2];
                }
                if orient[3] * orient[3] + orient[4] * orient[4] > 1e-6 {
                    yaw = -orient[3].atan2(orient[4]);
                }
            }
        }
        yaw += yaw_offset_deg * DEG_TO_RAD;

        let tr_mat = matrix_from_pos_angles([tx, ty, tz + 0.6], yaw, 0.0, 0.0);
        let spawn_room = host
            .env
            .scene
            .query_room_transition(
                room,
                Vec3::new(car_mat.m[9], car_mat.m[10], car_mat.m[11]),
                Vec3::new(tr_mat.m[9], tr_mat.m[10], tr_mat.m[11]),
            )
            .filter(|r| !r.is_null())
            .unwrap_or(room);
        let mod_name = host
            .env
            .scene
            .node_name(host.env.scene.node_owner(spawn_room))
            .unwrap_or_else(|| host.env.scene.camera_module.clone());
        let room_name = host.env.scene.node_name(spawn_room).unwrap_or_default();

        let _ = host.env.resources.ensure_row(101);
        let tr_rid = host.env.alloc_free_res_id(101_000);
        let _ = host.env.resources.create_entry(tr_rid, &mod_name);
        let desc = fresh_vehicle_desc(grp + sub * 1000, tr_rid % 1000, tr_mat.m, &room_name);
        let _ = host
            .env
            .resources
            .set_data(tr_rid, &mod_name, desc.to_bytes());
        let sz = host.env.car_cluster_size(grp, sub);
        if let Some(e) = host.env.resources.get_mut(tr_rid) {
            e.size = sz;
        }
        host.env
            .charge_resource_entry(&mut host.world.core, &mut host.world.ai, tr_rid);
        let Some(&tr_car) = host.env.res_to_car.get(&tr_rid) else {
            Self::unload_resource_rid(tr_rid, host);
            return None;
        };
        Self::zero_car_velocity(tr_car, host);
        Some((tr_car, tr_rid))
    }

    pub(crate) fn attach_semi_trailer(
        &mut self,
        tr_idx: usize,
        skin_slot: i32,
        host: &mut NativeWorldHost,
    ) -> bool {
        let Some(car) = Self::player_car(host) else {
            return false;
        };
        // Retail `AttachTrailerInternal` (`dev_menu.cpp:814-820`): detach and unload any old trailer.
        let old_tr_rid = self.detach_semi_trailer(host);
        if old_tr_rid > 0 {
            Self::unload_resource_rid(old_tr_rid, host);
            self.tracker.trailer_rids.retain(|&r| r != old_tr_rid);
        }
        let Some((tr_car, tr_rid)) =
            self.spawn_loose_trailer_ahead(tr_idx, skin_slot, -11.5, 0.0, 0.0, host)
        else {
            return false;
        };
        if let Some((tr_room, tr_mat)) = Self::compute_trailer_hitch_pose(car, tr_car, host) {
            Self::place_car_at(tr_car, tr_room, &tr_mat, host);
        }
        Self::zero_car_velocity(car, host);
        Self::zero_car_velocity(tr_car, host);
        let mut ok = host.world.core.vehicles.truck_hitch_trailer(
            car,
            tr_car,
            true,
            &mut host.world.core.fleet,
            &mut host.world.core.cabs,
            &host.world.core.catalog,
            &host.world.core.startup,
            &mut host.env,
        );
        if !ok {
            // Retail `HitchTrailerGuaranteed` (`dev_menu.cpp:711-726`): temporarily align
            // `rest_height_21048` when cross-model pairs exceed `Trailer_HitchCheck`'s 0.30m cap.
            if let (Some(tv), Some(trv)) = (
                host.world.core.vehicles.get(car),
                host.world.core.vehicles.get(tr_car),
            ) && let (Some(tb), Some(trb)) = (
                host.world.core.fleet.get(tv.body),
                host.world.core.fleet.get(trv.body),
            ) && let (Some(c_rec), Some(t_rec)) = (
                host.world
                    .core
                    .catalog
                    .types
                    .get(usize::try_from(tv.car_type).unwrap_or(0)),
                host.world
                    .core
                    .catalog
                    .types
                    .get(usize::try_from(trv.car_type).unwrap_or(0)),
            ) {
                let mc = tb.item.mat692.m;
                let mt = trb.item.mat692.m;
                let hc = c_rec.tractor_pt;
                let ht = t_rec.trailer_pt;
                let zc = mc[2] * hc[0] + mc[5] * hc[1] + mc[8] * hc[2] + mc[11];
                let zt = mt[2] * ht[0] + mt[5] * ht[1] + mt[8] * ht[2] + mt[11];
                let z2 = zc - tv.rest_height_21048;
                let saved_21048 = trv.rest_height_21048;
                if let Some(v) = host.world.core.vehicles.get_mut(tr_car) {
                    v.rest_height_21048 = zt - z2;
                }
                ok = host.world.core.vehicles.truck_hitch_trailer(
                    car,
                    tr_car,
                    true,
                    &mut host.world.core.fleet,
                    &mut host.world.core.cabs,
                    &host.world.core.catalog,
                    &host.world.core.startup,
                    &mut host.env,
                );
                if let Some(v) = host.world.core.vehicles.get_mut(tr_car) {
                    v.rest_height_21048 = saved_21048;
                }
            }
        }
        Self::zero_car_velocity(car, host);
        Self::zero_car_velocity(tr_car, host);
        if !ok {
            Self::unload_resource_rid(tr_rid, host);
            return false;
        }
        if let Some(pid) = Self::player_id(host)
            && let Some(ai_idx) = self.catalog.as_ref().and_then(|c| {
                let te = c.trailers.get(tr_idx)?;
                let slot = usize::try_from(skin_slot)
                    .ok()
                    .filter(|&s| s < te.skin_ai_idx.len())
                    .unwrap_or(0);
                Some(te.skin_ai_idx[slot])
            })
            && ai_idx >= 0
        {
            host.world
                .ai
                .player_attach_trailer_rec(pid, tr_rid, ai_idx, true);
        }
        true
    }

    pub(crate) fn full_repair(&self, host: &mut NativeWorldHost) {
        if let Some(car) = Self::player_car(host) {
            for btn in 0..7 {
                let mut one = 1.0_f32;
                host.world.core.vehicles.service_repair(
                    car,
                    btn,
                    &mut one,
                    &mut host.world.core.fleet,
                    &mut host.world.core.cabs,
                    &host.world.core.catalog,
                );
            }
            host.world.core.vehicles.clear_cab_damage_and_punctures(
                car,
                true,
                &mut host.world.core.cabs,
            );
            host.world.core.vehicles.set_repair_ramp4_full(car);
            host.world
                .core
                .vehicles
                .car_ramp_a(car, &mut host.world.core.cabs);
            host.world
                .core
                .vehicles
                .car_ramp_b(car, &mut host.world.core.cabs);
            if let Some(v) = host.world.core.vehicles.get_mut(car)
                && (v.effect_21568.active_0 != 0 || v.effect_21568.state_10176 != 0)
            {
                v.effect_21568 = Default::default();
            }
        }
    }

    pub(crate) fn full_refuel(&self, host: &mut NativeWorldHost) {
        if let Some(car) = Self::player_car(host) {
            host.world
                .core
                .vehicles
                .refuel_full(car, &mut host.world.core.cabs);
        }
    }

    pub(crate) fn install_all_upgrades(&self, host: &mut NativeWorldHost) {
        let Some(pid) = Self::player_id(host) else {
            return;
        };
        let mut slots = host.world.ai.player_get_state(pid).unwrap_or_default();
        for (k, s) in slots.iter_mut().enumerate() {
            // Retail `DoInstallAllUpgrades` (`dev_menu.cpp:1154-1166`): skip non-service slot 14,
            // keep slot 9 tier if already > 0.
            if k == 14 {
                continue;
            }
            if k == 9 {
                if s.dw0 == 0 {
                    s.dw0 = 1;
                }
            } else {
                s.dw0 = 1;
            }
            s.d8 = 1.0;
        }
        let _ = host.world.ai.player_set_state(pid, &slots);
        host.env
            .handle_apply_cargo(&mut host.world.core, &mut host.world.ai);
        self.full_repair(host);
    }

    pub(crate) fn clear_police_and_mafia(&self, host: &mut NativeWorldHost) {
        if let Some(pid) = Self::player_id(host) {
            host.world.ai.player_clear_law(pid);
        }
        if let Some(car) = Self::player_car(host)
            && let Some(v) = host.world.core.vehicles.get_mut(car)
        {
            v.sync.warn_cnt_20944 = 0;
        }
    }

    pub(crate) fn clear_nearby_traffic(&self, host: &mut NativeWorldHost) {
        let pcar = Self::player_car(host);
        let attached = Self::attached_trailer(host);
        let rids: Vec<i32> = host
            .env
            .res_to_car
            .iter()
            .filter(|&(&rid, &c)| {
                rid >= 100_000 && rid / 1000 != 300 && Some(c) != pcar && Some(c) != attached
            })
            .map(|(&rid, _)| rid)
            .collect();
        for rid in rids {
            if host.env.resources.get(rid).is_some_and(|e| e.is_locked()) {
                host.env
                    .unload_resource_entry(&mut host.world.core, &mut host.world.ai, rid);
            }
        }
    }

    pub(super) fn trigger_wanted(&self, level: i32, host: &mut NativeWorldHost) {
        let Some(car) = Self::player_car(host) else {
            return;
        };
        let Some(pid) = Self::player_id(host) else {
            return;
        };
        let mut law = host.world.ai.player_law(pid);
        law.cglt0.d0 += 3500.0;
        law.cglt0.i8 |= 32;
        law.tail.b0 = 1;
        law.tail.b64 = 1;
        host.world.ai.player_set_law(pid, law);
        let _ = host.world.ai.player_update_flags_get(pid);
        if let Some(v) = host.world.core.vehicles.get_mut(car) {
            v.sync.warn_cnt_20944 = if level > 0 { level } else { 11 };
        }
    }

    pub(super) fn summon_or_spawn_copter(
        &mut self,
        dist_ahead: f32,
        height_above: f32,
        host: &mut NativeWorldHost,
    ) -> bool {
        let Some(car) = Self::player_car(host) else {
            return false;
        };
        let Some((room, pm)) = host
            .world
            .core
            .vehicles
            .get(car)
            .and_then(|v| host.world.core.fleet.get(v.body))
            .map(|b| (b.item.room, b.active_matrix()))
        else {
            return false;
        };
        let cx = pm.m[9] + pm.m[3] * dist_ahead;
        let cy = pm.m[10] + pm.m[4] * dist_ahead;
        let cz = pm.m[11] + height_above.max(15.0);
        let cmat = Mat3x4::translation(Vec3::new(cx, cy, cz));

        // Reuse any active helicopter if already present (`SummonOrSpawnCopter`, `scenario.cpp:492-497`).
        for cid in host.world.core.vehicles.iter_active().collect::<Vec<_>>() {
            if let Some(cp_id) = host.world.core.vehicles.get(cid).and_then(|v| v.copter) {
                host.world.core.vehicles.car_54c8d0(
                    cid,
                    room,
                    &cmat,
                    &mut host.world.core.fleet,
                    &mut host.world.core.cabs,
                    &mut host.world.core.copters,
                    &host.world.core.catalog,
                    &host.world.core.startup,
                    &mut host.env,
                );
                host.world.core.copter_set_matrix(cp_id, room, cmat);
                return true;
            }
        }

        let mod_name = host
            .env
            .scene
            .node_name(host.env.scene.node_owner(room))
            .unwrap_or_else(|| host.env.scene.camera_module.clone());
        let room_name = host.env.scene.node_name(room).unwrap_or_default();
        let _ = host.env.resources.ensure_row(300);
        let free_id = host.env.alloc_free_res_id(300_000);
        let _ = host.env.resources.create_entry(free_id, &mod_name);
        let active_types = host.world.core.catalog.types.active_count() as i32;
        let g6 = host.world.core.catalog.types.type_groups[6];
        let copter_type = if g6 >= 0 && g6 < active_types { g6 } else { 0 };
        let mut desc = PlacedObjRes160 {
            type_idx: copter_type,
            kind: 11,
            mat: cmat.m,
            param92: RETAIL_COPTER_PATROL_RADIUS_BITS,
            ..PlacedObjRes160::default()
        };
        write_cstr_bytes(&mut desc.room_name, &room_name);
        write_cstr_bytes(&mut desc.obj_name, "k50");
        let _ = host
            .env
            .resources
            .set_data(free_id, &mod_name, desc.to_bytes());
        let k50_sz = host
            .env
            .scene
            .graph
            .overlay_size("k50_car_cl")
            .unwrap_or(16_384);
        if let Some(e) = host.env.resources.get_mut(free_id) {
            e.size = k50_sz;
        }
        host.env
            .charge_resource_entry(&mut host.world.core, &mut host.world.ai, free_id);
        if !host.world.core.copters.is_empty() {
            ScnEntityTracker::track_unique(&mut self.tracker.copter_rids, free_id);
            true
        } else {
            Self::unload_resource_rid(free_id, host);
            false
        }
    }

    pub(super) fn command_copter_chase(&self, mode: i32, host: &mut NativeWorldHost) {
        let Some(pcar) = Self::player_car(host) else {
            return;
        };
        let active: Vec<TruckCarId> = host.world.core.vehicles.iter_active().collect();
        for cid in active {
            if let Some(cp_id) = host.world.core.vehicles.get(cid).and_then(|v| v.copter) {
                match mode {
                    10 => host
                        .world
                        .core
                        .copter_chase_10(cp_id, Some(pcar), &mut host.env),
                    7 => host
                        .world
                        .core
                        .copter_chase_7(cp_id, Some(pcar), &mut host.env),
                    _ => host
                        .world
                        .core
                        .copter_chase_6(cp_id, Some(pcar), &mut host.env),
                }
            }
        }
    }

    pub(super) fn summon_ai_role(
        &self,
        want_role: i32,
        max_count: i32,
        dist_ahead: f32,
        host: &mut NativeWorldHost,
    ) {
        let Some(me) = Self::player_id(host) else {
            return;
        };
        let Some(pcar) = Self::player_car(host) else {
            return;
        };
        let Some((room, pm)) = host
            .world
            .core
            .vehicles
            .get(pcar)
            .and_then(|v| host.world.core.fleet.get(v.body))
            .map(|b| (b.item.room, b.active_matrix()))
        else {
            return;
        };
        let candidates: Vec<PlayerId> = host
            .world
            .ai
            .players
            .values()
            .filter(|p| p.kind == want_role)
            .map(|p| p.id)
            .take(max_count as usize)
            .collect();
        for (moved, pid) in candidates.into_iter().enumerate() {
            let offset = dist_ahead + (moved as f32) * 18.0;
            let lat = if moved % 2 == 0 { 3.5 } else { -3.5 };
            let tx = pm.m[9] + pm.m[3] * offset + pm.m[0] * lat;
            let ty = pm.m[10] + pm.m[4] * offset + pm.m[1] * lat;
            let tz = pm.m[11] + pm.m[5] * offset;
            let mut ai_host = SplitNativeAiHost::snapshot(&host.world.core, &host.env);
            let pos = host.world.ai.get_position_id_v(tx, ty, tz, &mut ai_host);
            if pos.road >= 0 || pos.node >= 0 {
                let pt = host.world.ai.road_coordinates_f32(pos, &mut ai_host);
                let orient = host.world.ai.road_orientation_f32(pos, &mut ai_host);
                host.world
                    .ai
                    .player_set_position_by_node(pid, pos, &mut ai_host);
                if want_role == 5 || want_role == 6 {
                    host.world.ai.player_set_chase_target(pid, Some(me));
                }
                let vid = host.world.ai.player_vehicle_id(pid);
                if let Some(&car) = host.env.res_to_car.get(&vid) {
                    let yaw = -orient[3].atan2(orient[4]);
                    let vm = matrix_from_pos_angles([pt[0], pt[1], pt[2] + 0.8], yaw, 0.0, 0.0);
                    Self::place_car_at(car, room, &vm, host);
                }
            }
        }
    }

    pub(super) fn recover_wrecked(
        &mut self,
        pay_repair: bool,
        place_on_road: bool,
        host: &mut NativeWorldHost,
        menu: &mut HeadlessMenuShell,
    ) {
        let in_water = Self::player_car(host).is_some_and(|c| {
            let ws = host.world.vehicle_water_snapshot(c);
            ws.in_water_flag != 0 || ws.dead_flag != 0
        });
        menu.hud.wrecked = false;
        host.env.play_trirr_movie = false;
        if pay_repair && let Some(pid) = Self::player_id(host) {
            let cur = Self::player_money(host);
            host.world.with_ai(&mut host.env, |ai, ah| {
                ai.player_set_money(pid, (cur - 1000.0).max(0.0), ah);
            });
        }
        self.full_repair(host);
        if let Some(car) = Self::player_car(host)
            && let Some(cab_id) = host.world.core.vehicles.get(car).and_then(|v| v.cab)
            && let Some(cab) = host.world.core.cabs.get_mut(cab_id)
        {
            cab.snap.tipped_13124 = 0;
        }
        if place_on_road || in_water {
            self.place_player_on_road(host);
        }
    }

    pub(super) fn take_compatible_cargo(
        &mut self,
        preferred_town_idx: i32,
        host: &mut NativeWorldHost,
    ) -> bool {
        let Some(me) = Self::player_id(host) else {
            return false;
        };
        let Some(pm) = Self::player_car_mat(host) else {
            return false;
        };
        let count = host.world.ai.town_count();
        if count == 0 {
            return false;
        }
        // Match retail `EnsureCatalogBuilt` + `TakeCompatibleCargoOrder` (`dev_menu.cpp:445`,
        // `scenario.cpp:1500-1560`): include every town with `town_first_node_id(tid) != -1`,
        // try preferred index first then closest towns, and pass `tid as i32` to `ai.load_order`.
        let bases: Vec<usize> = (0..count)
            .filter(|&tid| host.world.ai.town_first_node_id(tid) != -1)
            .collect();
        let mut order: Vec<usize> = Vec::new();
        if let Ok(pref) = usize::try_from(preferred_town_idx)
            && let Some(&tid) = bases.get(pref)
        {
            order.push(tid);
        }
        let mut by_dist: Vec<(usize, f32)> = bases
            .iter()
            .copied()
            .map(|tid| {
                let pt = host
                    .world
                    .with_ai(&mut host.env, |ai, ah| ai.town_coordinates(tid, ah));
                let dx = pt[0] - pm.m[9];
                let dy = pt[1] - pm.m[10];
                (tid, dx * dx + dy * dy)
            })
            .collect();
        by_dist.sort_by(|a, b| a.1.total_cmp(&b.1));
        for (tid, _) in by_dist {
            if !order.contains(&tid) {
                order.push(tid);
            }
        }
        for tid in order {
            let n_entries = host.world.ai.town_entry_count(tid);
            for oi in 0..n_entries {
                if host.world.ai.town_entry_is_delivery(tid, oi) {
                    continue;
                }
                let mut qty = 100.0;
                let mut pl_order = -1;
                let rc = host.world.with_ai(&mut host.env, |ai, ah| {
                    let rc = ai.load_order(me, tid as i32, oi, &mut qty, &mut pl_order, ah);
                    if rc == 0 {
                        ai.player_check_goods(me);
                        ai.player_check_town_aa(me, ah);
                        ai.account_for_change_in_load_state(me, ah);
                        let _ = ai.player_update_flags_get(me);
                    }
                    rc
                });
                if rc == 0 {
                    host.env
                        .handle_apply_cargo(&mut host.world.core, &mut host.world.ai);
                    return true;
                }
            }
        }
        false
    }

    pub(super) fn deliver_active_cargo(&mut self, host: &mut NativeWorldHost) -> bool {
        let Some(me) = Self::player_id(host) else {
            return false;
        };
        let Some(dest_idx) = host
            .world
            .ai
            .player_first_cargo_dest_town(me)
            .and_then(|t| usize::try_from(t).ok())
        else {
            return self.marked_money > 0.0 && Self::player_money(host) > self.marked_money + 0.5;
        };
        if dest_idx >= host.world.ai.town_count() {
            return false;
        }
        let town_id = host.world.ai.town_world_id(dest_idx);
        let n_entries = host.world.ai.town_entry_count(dest_idx);
        for oi in 0..n_entries {
            if !host.world.ai.town_entry_is_delivery(dest_idx, oi) {
                continue;
            }
            let mut qty = -1.0;
            let mut pl_order = -1;
            let rc = host.world.with_ai(&mut host.env, |ai, ah| {
                let rc = ai.load_order(me, town_id, oi, &mut qty, &mut pl_order, ah);
                if rc == 0 {
                    ai.player_check_goods(me);
                    ai.player_check_town_aa(me, ah);
                    ai.account_for_change_in_load_state(me, ah);
                    let _ = ai.player_update_flags_get(me);
                }
                rc
            });
            if rc == 0 {
                host.env
                    .handle_apply_cargo(&mut host.world.core, &mut host.world.ai);
                return true;
            }
        }
        false
    }

    pub(crate) fn hire_first_free_driver(&self, host: &mut NativeWorldHost) -> bool {
        let Some(me) = Self::player_id(host) else {
            return false;
        };
        let candidates: Vec<PlayerId> = host
            .world
            .ai
            .players
            .values()
            .filter(|p| p.id != me && p.kind == 2 && !host.world.ai.player_has_boss(p.id))
            .map(|p| p.id)
            .collect();
        for cand in candidates {
            let rc = host
                .world
                .with_ai(&mut host.env, |ai, ah| ai.player_hire(me, cand, ah));
            if rc == 0 {
                return true;
            }
        }
        false
    }

    pub(crate) fn spawn_road_hazard_ahead(
        &mut self,
        kind: i32,
        dist_ahead: f32,
        lat_offset: f32,
        host: &mut NativeWorldHost,
    ) -> bool {
        let Some(pcar) = Self::player_car(host) else {
            return false;
        };
        let Some((room, pm)) = host
            .world
            .core
            .vehicles
            .get(pcar)
            .and_then(|v| host.world.core.fleet.get(v.body))
            .map(|b| (b.item.room, b.active_matrix()))
        else {
            return false;
        };
        let tx = pm.m[9] + pm.m[3] * dist_ahead + pm.m[0] * lat_offset;
        let ty = pm.m[10] + pm.m[4] * dist_ahead + pm.m[1] * lat_offset;
        let mut tz = pm.m[11] + pm.m[5] * dist_ahead;

        let target_room = host
            .env
            .scene
            .query_room_transition(
                room,
                Vec3::new(pm.m[9], pm.m[10], pm.m[11]),
                Vec3::new(tx, ty, tz),
            )
            .filter(|r| !r.is_null())
            .unwrap_or(room);
        if let Some(hit) = host.env.scene.query_scene(
            SceneQueryKind::WheelGroundParts2,
            None,
            target_room,
            Vec3::new(tx, ty, tz + 5.0),
            Vec3::new(tx, ty, tz - 5.0),
            0.0,
        ) {
            tz = hit.point.z;
        }
        let mod_name = host
            .env
            .scene
            .node_name(host.env.scene.node_owner(target_room))
            .unwrap_or_else(|| host.env.scene.camera_module.clone());
        let row = if kind == 1 { 1 } else { 2 };
        let base = row * 1000;
        let _ = host.env.resources.ensure_row(row as usize);
        let free_id = (1..500)
            .map(|n| base + n)
            .find(|&id| host.env.resources.get(id).is_none());
        let Some(free_id) = free_id else {
            return false;
        };
        let _ = host.env.resources.create_entry(free_id, &mod_name);
        let mut desc = CopterItemRes76 {
            id: free_id,
            extra: 1,
            is_local_or_net: 1,
            ..CopterItemRes76::default()
        };
        write_cstr_bytes(&mut desc.mod_name, &mod_name);
        write_cstr_bytes(
            &mut desc.item_name,
            if kind == 1 { "mine" } else { "spikes" },
        );
        let _ = host
            .env
            .resources
            .set_data(free_id, &mod_name, desc.to_bytes());
        host.env
            .charge_resource_entry(&mut host.world.core, &mut host.world.ai, free_id);
        ScnEntityTracker::track_unique(&mut self.tracker.hazard_rids, free_id);

        if kind == 1 {
            // Retail `SpawnRoadHazard(kind=1)` (`helicopter.cpp:2656-2720`): mount `"AnmObj0001"`
            // (`"MineKey"` slot 1, surface material `kind1 == 8`) under `<room>/dynamical` so
            // `Query_Parts2` hits it BEFORE road asphalt and fires `on_mine_explode` + `car_hit`.
            let yaw = -pm.m[3].atan2(pm.m[4]);
            let mine_mat = matrix_from_pos_angles([tx, ty, tz + 0.02], yaw, 0.0, 0.0);
            if let Some((inst_id, xform_id)) = host.env.scene.spawn_road_hazard_instance(
                target_room,
                mine_mat,
                "AnmObj0001",
                "MineKey",
                format!("scn_mine_{free_id}"),
                Some(free_id),
            ) {
                self.tracker.spike_trigger_nodes.push(inst_id);
                self.tracker.spike_trigger_nodes.push(xform_id);
            }
            host.env.mine_explosion_count = 0;
            self.tracker.mine_exploded = false;
        } else if let Some(room_nid) = NativeSceneAdapter::decode_node(target_room) {
            // Attach dynamic event-31 (spike strip) trigger node into room.
            let side_x = pm.m[0];
            let side_y = pm.m[1];
            let sl = (side_x * side_x + side_y * side_y).sqrt();
            let (sx, sy) = if sl > 1e-4 {
                (side_x / sl, side_y / sl)
            } else {
                (1.0, 0.0)
            };
            let half = 2.0f32;
            let values = vec![
                (tx - sx * half).to_bits() as i32,
                (ty - sy * half).to_bits() as i32,
                tz.to_bits() as i32,
                (tx + sx * half).to_bits() as i32,
                (ty + sy * half).to_bits() as i32,
                tz.to_bits() as i32,
                1.0_f32.to_bits() as i32,
            ];
            let cid = host
                .env
                .scene
                .graph
                .node(room_nid)
                .map_or(ClusterId(0), |n| n.cluster);
            let trig_nid = host.env.scene.graph.insert_node(SceneNode {
                id: NodeId(0),
                cluster: cid,
                alive: true,
                name: format!("scn_hazard_{free_id}"),
                raw_kind: 20,
                parent: None,
                flags: 0,
                sphere: BoundingSphere::new(Vec3::new(tx, ty, tz), 4.0),
                slots: Vec::new(),
                kind: SceneNodeKind::Trigger {
                    shape: SceneShape::SphereInside {
                        center: Vec3::new(tx, ty, tz),
                        radius: 4.0,
                    },
                    info: B3dInts3 {
                        a: 31,
                        b: free_id,
                        values,
                    },
                },
            });
            host.env.scene.graph.attach_child(room_nid, 0, trig_nid);
            self.tracker.spike_trigger_nodes.push(trig_nid);
        }
        true
    }

    pub(super) fn spawn_ai_trucker_ahead(
        &mut self,
        combined_spec: &str,
        dist_ahead: f32,
        lat_offset: f32,
        role_kind: i32,
        host: &mut NativeWorldHost,
    ) -> bool {
        self.ensure_catalog(host);
        let Some((tractor_spec, trailer_spec)) = combined_spec.split_once('|') else {
            return false;
        };
        let (veh_grp, veh_sub, veh_ai_idx, tr_grp, tr_sub, tr_ai_idx) = {
            let Some(cat) = self.catalog.as_ref() else {
                return false;
            };
            let Some(vi) = cat.find_vehicle(tractor_spec) else {
                return false;
            };
            let Some(ti) = cat.find_trailer(trailer_spec) else {
                return false;
            };
            let ve = &cat.vehicles[vi];
            let te = &cat.trailers[ti];
            let va = *ve.skin_ai_idx.first().unwrap_or(&-1);
            let ta = *te.skin_ai_idx.first().unwrap_or(&-1);
            if va < 0 || ta < 0 {
                return false;
            }
            (ve.grp, ve.skin_subs[0], va, te.grp, te.skin_subs[0], ta)
        };
        let Some(pcar) = Self::player_car(host) else {
            return false;
        };
        let Some((room, pm)) = host
            .world
            .core
            .vehicles
            .get(pcar)
            .and_then(|v| host.world.core.fleet.get(v.body))
            .map(|b| (b.item.room, b.active_matrix()))
        else {
            return false;
        };

        let tx = pm.m[9] + pm.m[3] * dist_ahead + pm.m[0] * lat_offset;
        let ty = pm.m[10] + pm.m[4] * dist_ahead + pm.m[1] * lat_offset;
        let tz = pm.m[11] + pm.m[5] * dist_ahead;

        let mut ai_host = SplitNativeAiHost::snapshot(&host.world.core, &host.env);
        let mut pos: PositionId = host.world.ai.get_position_id_v(tx, ty, tz, &mut ai_host);
        if pos.road < 0 && pos.node < 0 {
            return false;
        }
        let mut road_pt = [tx, ty, tz];
        let mut road_tg = [pm.m[3], pm.m[4], 0.0];
        if pos.road >= 0 {
            road_pt = host.world.ai.road_coordinates_f32(pos, &mut ai_host);
            let o = host.world.ai.road_orientation_f32(pos, &mut ai_host);
            road_tg = [o[3], o[4], 0.0];
        } else {
            let np = host.world.ai.road_coordinates_f32(pos, &mut ai_host);
            road_pt[2] = np[2];
        }
        let tl = (road_tg[0] * road_tg[0] + road_tg[1] * road_tg[1]).sqrt();
        if tl > 1e-4 {
            road_tg[0] /= tl;
            road_tg[1] /= tl;
            if road_tg[0] * pm.m[3] + road_tg[1] * pm.m[4] < 0.0 {
                road_tg[0] = -road_tg[0];
                road_tg[1] = -road_tg[1];
                if pos.road >= 0 {
                    pos.m_28 ^= 1;
                }
            }
            if pos.road >= 0 && lat_offset.abs() > 1e-4 {
                road_pt[0] += road_tg[1] * lat_offset;
                road_pt[1] -= road_tg[0] * lat_offset;
            }
        }
        let yaw = -road_tg[0].atan2(road_tg[1]);
        let eff_kind = if role_kind == 5 || role_kind == 6 {
            role_kind
        } else {
            8
        };
        let Some(ai_player) = host.world.with_ai(&mut host.env, |ai, ah| {
            ai.spawn_scenario_trucker(
                pos,
                veh_ai_idx,
                (tr_ai_idx >= 0).then_some(tr_ai_idx),
                eff_kind,
                ah,
            )
        }) else {
            return false;
        };

        let _ = host.env.resources.ensure_row(100);
        let _ = host.env.resources.ensure_row(101);
        let tractor_rid = (40..490)
            .map(|n| 100_000 + n)
            .find(|&id| host.env.resources.get(id).is_none());
        let trailer_rid = (40..490)
            .map(|n| 101_000 + n)
            .find(|&id| host.env.resources.get(id).is_none());
        let (Some(tractor_rid), Some(trailer_rid)) = (tractor_rid, trailer_rid) else {
            host.world.with_ai(&mut host.env, |ai, ah| {
                let _ = ai.remove_scenario_player(ai_player, ah);
            });
            return false;
        };

        let target_room = host
            .env
            .scene
            .query_room_transition(
                room,
                Vec3::new(pm.m[9], pm.m[10], pm.m[11]),
                Vec3::new(road_pt[0], road_pt[1], road_pt[2]),
            )
            .filter(|r| !r.is_null())
            .unwrap_or(room);
        let mod_name = host
            .env
            .scene
            .node_name(host.env.scene.node_owner(target_room))
            .unwrap_or_else(|| host.env.scene.camera_module.clone());
        let room_name = host.env.scene.node_name(target_room).unwrap_or_default();

        if let Some(p) = host.world.ai.players.get_mut(&ai_player) {
            p.vr_id = tractor_rid;
        }
        host.world
            .ai
            .player_attach_trailer_rec(ai_player, trailer_rid, tr_ai_idx, true);
        let _ = host.world.ai.player_update_flags_get(ai_player);

        let veh_mat =
            matrix_from_pos_angles([road_pt[0], road_pt[1], road_pt[2] + 0.8], yaw, 0.0, 0.0);
        let _ = host.env.resources.create_entry(tractor_rid, &mod_name);
        let vdesc = fresh_vehicle_desc(
            veh_grp + 1000 * veh_sub,
            tractor_rid % 1000,
            veh_mat.m,
            &room_name,
        );
        let _ = host
            .env
            .resources
            .set_data(tractor_rid, &mod_name, vdesc.to_bytes());
        let vsz = host.env.car_cluster_size(veh_grp, veh_sub);
        if let Some(e) = host.env.resources.get_mut(tractor_rid) {
            e.size = vsz;
            e.flags |= 1;
        }
        host.env.res_players.insert(tractor_rid, ai_player);
        host.env
            .charge_resource_entry(&mut host.world.core, &mut host.world.ai, tractor_rid);
        let Some(&tractor_car) = host.env.res_to_car.get(&tractor_rid) else {
            Self::unload_resource_rid(tractor_rid, host);
            host.world.with_ai(&mut host.env, |ai, ah| {
                let _ = ai.remove_scenario_player(ai_player, ah);
            });
            return false;
        };

        let tr_mat = matrix_from_pos_angles(
            [
                road_pt[0] - road_tg[0] * 11.5,
                road_pt[1] - road_tg[1] * 11.5,
                road_pt[2] + 0.8,
            ],
            yaw,
            0.0,
            0.0,
        );
        let _ = host.env.resources.create_entry(trailer_rid, &mod_name);
        let tdesc = fresh_vehicle_desc(
            tr_grp + 1000 * tr_sub,
            trailer_rid % 1000,
            tr_mat.m,
            &room_name,
        );
        let _ = host
            .env
            .resources
            .set_data(trailer_rid, &mod_name, tdesc.to_bytes());
        let tsz = host.env.car_cluster_size(tr_grp, tr_sub);
        if let Some(e) = host.env.resources.get_mut(trailer_rid) {
            e.size = tsz;
            e.flags |= 1;
        }
        host.env
            .charge_resource_entry(&mut host.world.core, &mut host.world.ai, trailer_rid);
        let Some(&trailer_car) = host.env.res_to_car.get(&trailer_rid) else {
            Self::unload_resource_rid(trailer_rid, host);
            Self::unload_resource_rid(tractor_rid, host);
            host.world.with_ai(&mut host.env, |ai, ah| {
                let _ = ai.remove_scenario_player(ai_player, ah);
            });
            return false;
        };

        let mut fl = host.world.ai.player_raw_flags(ai_player);
        let mut ai_host2 = SplitNativeAiHost::snapshot(&host.world.core, &host.env);
        car_launch(
            &mut host.world.core,
            &mut host.world.ai,
            AiVehicleId::from(tractor_car),
            Some(ai_player),
            &mut fl,
            true,
            &mut ai_host2,
            &mut host.env,
        );
        let deferred = std::mem::take(&mut ai_host2.deferred);
        host.env
            .flush_deferred_ai(&mut host.world.core, &mut host.world.ai, deferred);

        let _ = host.world.core.vehicles.truck_hitch_trailer(
            tractor_car,
            trailer_car,
            true,
            &mut host.world.core.fleet,
            &mut host.world.core.cabs,
            &host.world.core.catalog,
            &host.world.core.startup,
            &mut host.env,
        );
        self.set_forward_speed_kmh(tractor_car, 35.0, false, host);

        self.tracker.ai_truckers.push(TrackedAiTrucker {
            player: ai_player,
            tractor_rid,
            trailer_rid,
        });
        true
    }
}
