use crate::catalog::CarCatalog;
use crate::host::SceneHost;
use crate::ids::CabId;
use crate::truck_world::{HistoryRegistry, StartupRuntime};
use crate::v3;
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::chassis_step::{MAX_BODY_CONTACTS, MAX_BODY_PUSHES};
use openkor_physics::hitch::{
    ExactJointRequest, ExactJointResponse, HitchBody, HitchConfig, HitchHost, solve_hitch,
};
use openkor_physics::vehicle_engine::{TowedSyncState, copy_to_towed};

use super::lifecycle::CabFleet;
use super::types::{
    AXIS_Y, AXIS_Z, GRAVITY_9_8_F32, HitchBridge, HitchPairParams, TowedSyncOutput, car_type_record,
};

const GRAVITY_9_8_F64: f64 = f64::from_bits(0x4023_9999_9999_999a); // 9.8

impl CabFleet {
    // -----------------------------------------------------------------------
    // Fifth-wheel hitch solving (`Trailer_SaddleLoad`, `Hitch_Solve`) & towed sync

    /// Semitrailer load on the tractor saddle (`Trailer_SaddleLoad`, `src/truck/vehicle.cpp:13108`).
    pub fn trailer_saddle_load<H: SceneHost>(
        &self,
        id: CabId,
        dir: Vec3,
        catalog: &CarCatalog,
        host: &mut H,
    ) -> f64 {
        let _ = dir.normalized();
        let Some(cab) = self.get(id) else {
            return 0.0;
        };
        let h = car_type_record(catalog, cab.pose.car_type_2252)
            .map_or(Vec3::ZERO, |r| v3(r.trailer_pt));
        let m = &cab.engine.inv_frame_10128.m;
        let hy = (f64::from(m[1]) * f64::from(h.x)
            + f64::from(m[4]) * f64::from(h.y)
            + f64::from(m[7]) * f64::from(h.z)
            + f64::from(m[10])) as f32;
        let k = cab.wheels.wheel_count_3540;
        if k == 3 {
            let r = f64::from(cab.wheels.hubs_7356[0].y);
            return r * f64::from(cab.pose.mass_9792) * f64::from(GRAVITY_9_8_F32)
                / (r - f64::from(hy));
        }
        if k == 5 {
            let a = f64::from(cab.wheels.hubs_7356[0].y) + f64::from(cab.wheels.hubs_7356[2].y);
            let b = f64::from(cab.wheels.hubs_7356[4].y) + f64::from(cab.wheels.hubs_7356[4].y);
            return 1.0 / (a - b) * a * f64::from(cab.pose.mass_9792) * GRAVITY_9_8_F64;
        }
        host.on_fatal(&format!(
            "Trailer_SaddleLoad: unsupported trailer wheel count {} (not 3 or 5)",
            k
        ));
        0.0
    }

    /// Executes the fifth-wheel hitch constraint solver over two distinct owned cabs (`Hitch_Solve`).
    ///
    /// Rejects `tractor_cab == trailer_cab` and invalid handles without mutating state.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_hitch<H: SceneHost, B: HitchBridge<H>>(
        &mut self,
        tractor_cab: CabId,
        trailer_cab: CabId,
        pair: &HitchPairParams,
        hitch_state: &mut i64,
        catalog: &CarCatalog,
        histories: &mut HistoryRegistry,
        startup: &StartupRuntime,
        host: &mut H,
        bridge: &mut B,
    ) -> bool {
        if tractor_cab == trailer_cab {
            return false;
        }
        let (Some(tr_type), Some(tl_type)) = (
            self.get(tractor_cab).map(|c| c.pose.car_type_2252),
            self.get(trailer_cab).map(|c| c.pose.car_type_2252),
        ) else {
            return false;
        };
        let (tr_hitch, tr_hitch_len) = car_type_record(catalog, tr_type)
            .map_or((Vec3::ZERO, 0.0), |r| {
                (v3(r.tractor_pt), r.tractor_hitch_len())
            });
        let tl_hitch = car_type_record(catalog, tl_type).map_or(Vec3::ZERO, |r| v3(r.trailer_pt));

        let cfg = HitchConfig {
            hitch_state: *hitch_state,
            tractor_body_mat: pair.tractor_body_mat,
            trailer_body_mat: pair.trailer_body_mat,
            tractor_hitch_local: tr_hitch,
            tractor_hitch_len: tr_hitch_len,
            trailer_hitch_local: tl_hitch,
            tractor_mass: pair.tractor_mass,
            trailer_mass: pair.trailer_mass,
            tractor_inertia: pair.tractor_inertia,
            trailer_inertia: pair.trailer_inertia,
            enable_exact_joint: self.globals.enable_exact_joint,
            axis_y: AXIS_Y,
            axis_z: AXIS_Z,
        };

        let mut hitch_host = FleetHitchHost {
            fleet: self,
            tractor_cab,
            trailer_cab,
            hitch_state,
            catalog,
            histories,
            startup,
            host,
            bridge,
        };
        solve_hitch(&cfg, &mut hitch_host)
    }

    /// Copies tractor engine control fields to its towed trailer (`Car_CopyToTowed`, `vehicle_engine.cpp:231`).
    ///
    /// Preserves bit-exact `f32::to_bits() as i32` / `f32::from_bits(v as u32)` round-tripping
    /// for `manual_throttle_9996` (`ctrl12`) and `pedal_brake_10000` (`ctrl16`).
    pub fn copy_to_towed(
        &mut self,
        tractor_cab: CabId,
        trailer_cab: CabId,
        hitch_nonzero: bool,
        sync_20860: i32,
        sync_20916: i32,
    ) -> Option<TowedSyncOutput> {
        let src = {
            let cab = self.get(tractor_cab)?;
            TowedSyncState {
                active: cab.engine.b9984,
                ctrl12: cab.engine.manual_throttle_9996.to_bits() as i32,
                ctrl16: cab.engine.pedal_brake_10000.to_bits() as i32,
                gear20: cab.engine.manual_gas_10004,
                gear22: cab.engine.brake_key_10006,
                aux24: cab.engine.rev_state_10008,
                aux26: cab.engine.rev_key_10010 as i16,
                flags92: cab.engine.pass_obj_10076,
                sync_20860,
                sync_20916,
            }
        };
        let dst = copy_to_towed(src, hitch_nonzero);
        let towed = self.get_mut(trailer_cab)?;
        towed.engine.pass_obj_10076 = dst.flags92;
        towed.engine.pedal_brake_10000 = f32::from_bits(dst.ctrl16 as u32);
        towed.engine.manual_throttle_9996 = f32::from_bits(dst.ctrl12 as u32);
        towed.engine.manual_gas_10004 = dst.gear20;
        towed.engine.brake_key_10006 = dst.gear22;
        towed.engine.b9984 = dst.active;
        towed.engine.rev_key_10010 = dst.aux26 as u16;
        towed.engine.rev_state_10008 = dst.aux24;
        Some(TowedSyncOutput {
            sync_20860: dst.sync_20860,
            sync_20916: dst.sync_20916,
        })
    }

    /// Cab-side tractor unhitch transition (`Car_558930`, `vehicle_engine.cpp:48-59, 106-110`).
    pub fn unhitch_tractor_cab<H: SceneHost>(
        &mut self,
        id: CabId,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        if let Some(cab) = self.get_mut(id) {
            cab.engine.contact_forces_a_10244[0] = Vec3::ZERO;
            cab.engine.towed_flag_10096 = 0;
        } else {
            return;
        }
        self.engine_clear_mode(id, catalog, host);
    }

    /// Cab-side trailer unhitch transition (`Car_55ed50`, `vehicle_engine.cpp:61-72, 106-110`).
    pub fn unhitch_trailer_cab<H: SceneHost>(
        &mut self,
        id: CabId,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        if let Some(cab) = self.get_mut(id) {
            cab.engine.contact_forces_a_10244[0] = Vec3::ZERO;
            cab.engine.pedal_brake_10000 = 1.0;
            cab.engine.brake_key_10006 = 1;
        } else {
            return;
        }
        self.engine_clear_mode(id, catalog, host);
    }

    /// Cab-side pre-`count_type` attach transition (`Vehicle_Attach55ec70`, `vehicle_engine.cpp:80-93`).
    pub fn attach_cab_pre(&mut self, id: CabId, attach_vec: Vec3) {
        if let Some(cab) = self.get_mut(id) {
            cab.engine.contact_forces_a_10244[0] = attach_vec;
            cab.engine.towed_flag_10096 = 1;
            cab.engine.engine_on_10100 = 0;
        }
    }

    /// Cab-side post-`count_type` attach transition (`Vehicle_Attach55ec70`, `vehicle_engine.cpp:95-104`).
    pub fn attach_cab_post(&mut self, id: CabId) {
        if let Some(cab) = self.get_mut(id) {
            cab.engine.pedal_brake_10000 = 0.0;
            cab.engine.brake_key_10006 = 0;
            cab.engine.rev_state_10008 = 0;
            cab.engine.rev_key_10010 = 0;
        }
    }
}

struct FleetHitchHost<'a, H: SceneHost, B: HitchBridge<H>> {
    fleet: &'a mut CabFleet,
    tractor_cab: CabId,
    trailer_cab: CabId,
    hitch_state: &'a mut i64,
    catalog: &'a CarCatalog,
    histories: &'a mut HistoryRegistry,
    startup: &'a StartupRuntime,
    host: &'a mut H,
    bridge: &'a mut B,
}

impl<H: SceneHost, B: HitchBridge<H>> FleetHitchHost<'_, H, B> {
    #[inline]
    fn cab_id(&self, body: HitchBody) -> CabId {
        match body {
            HitchBody::Tractor => self.tractor_cab,
            HitchBody::Trailer => self.trailer_cab,
        }
    }
}

impl<H: SceneHost, B: HitchBridge<H>> HitchHost for FleetHitchHost<'_, H, B> {
    fn is_body_inactive(&self, body: HitchBody) -> bool {
        self.fleet
            .get(self.cab_id(body))
            .is_some_and(|c| c.snap.tipped_13124 != 0)
    }

    fn set_hitch_state(&mut self, value: i64) {
        *self.hitch_state = value;
    }

    fn saddle_load(&mut self, down_dir: Vec3) -> f32 {
        self.fleet
            .trailer_saddle_load(self.trailer_cab, down_dir, self.catalog, self.host) as f32
    }

    fn add_contact(&mut self, body: HitchBody, anchor: Vec3) -> i32 {
        self.fleet
            .engine_add_contact(self.cab_id(body), anchor, Vec3::ZERO, Vec3::ZERO)
    }

    fn add_push(&mut self, body: HitchBody) -> i32 {
        self.fleet
            .engine_add_push(self.cab_id(body), Vec3::ZERO, Vec3::ZERO)
    }

    fn body_matrix(&mut self, body: HitchBody) -> Mat3x4 {
        self.fleet.matrix_22a4(self.cab_id(body))
    }

    fn body_inv_matrix(&mut self, body: HitchBody) -> Mat3x4 {
        self.fleet.matrix_2274(self.cab_id(body))
    }

    fn body_lin_vel(&mut self, body: HitchBody) -> Vec3 {
        self.fleet.get_vel_9012(self.cab_id(body))
    }

    fn body_world_spin(&mut self, body: HitchBody) -> Vec3 {
        self.fleet.get_world_spin_9024(self.cab_id(body))
    }

    fn body_local_spin(&mut self, body: HitchBody) -> Vec3 {
        self.fleet.get_local_spin_9048(self.cab_id(body))
    }

    fn body_lin_force(&mut self, body: HitchBody) -> Vec3 {
        self.fleet.get_lin_force_9084(self.cab_id(body))
    }

    fn body_ang_torque(&mut self, body: HitchBody) -> Vec3 {
        self.fleet.get_ang_torque_9144(self.cab_id(body))
    }

    fn write_contact_force(&mut self, body: HitchBody, slot: i32, force: Vec3) {
        if let Ok(idx) = usize::try_from(slot)
            && idx < MAX_BODY_CONTACTS
            && let Some(cab) = self.fleet.get_mut(self.cab_id(body))
        {
            cab.engine.contact_forces_a_10244[idx] = force;
        }
    }

    fn write_contact_damp(&mut self, body: HitchBody, slot: i32, damp: Vec3) {
        if let Ok(idx) = usize::try_from(slot)
            && idx < MAX_BODY_CONTACTS
            && let Some(cab) = self.fleet.get_mut(self.cab_id(body))
        {
            cab.engine.contact_forces_b_10304[idx] = damp;
        }
    }

    fn write_push_torque(&mut self, body: HitchBody, slot: i32, torque: Vec3) {
        if let Ok(idx) = usize::try_from(slot)
            && idx < MAX_BODY_PUSHES
            && let Some(cab) = self.fleet.get_mut(self.cab_id(body))
        {
            cab.engine.push_a_10364[idx] = torque;
        }
    }

    fn write_push_aux(&mut self, body: HitchBody, slot: i32, aux: Vec3) {
        if let Ok(idx) = usize::try_from(slot)
            && idx < MAX_BODY_PUSHES
            && let Some(cab) = self.fleet.get_mut(self.cab_id(body))
        {
            cab.engine.push_b_10424[idx] = aux;
        }
    }

    fn body_state_step(&mut self, body: HitchBody) -> i32 {
        self.fleet.state_step(
            self.cab_id(body),
            self.catalog,
            self.histories,
            self.startup,
            self.host,
        )
    }

    fn body_frame_integrate(&mut self, target: HitchBody, dt_source: HitchBody) {
        let dt = self.fleet.get_rot_dt_9508(self.cab_id(dt_source));
        self.fleet
            .frame_integrate(self.cab_id(target), dt, self.catalog, self.host);
    }

    fn body_integrate(&mut self, body: HitchBody, lin_acc: Vec3, ang_acc: Vec3) {
        self.fleet.integrate(self.cab_id(body), lin_acc, ang_acc);
    }

    fn solve_exact_joint(&mut self, req: &ExactJointRequest) -> ExactJointResponse {
        self.bridge.solve_exact_joint(req)
    }

    fn set_body_vel_and_spin(&mut self, body: HitchBody, vel: Vec3, spin: Vec3) {
        let cid = self.cab_id(body);
        self.fleet.set_vel_9012(cid, vel);
        self.fleet.set_spin(cid, spin);
    }

    fn align_and_place(&mut self, mat_t: Mat3x4, mat_r: Mat3x4) -> bool {
        self.bridge
            .align_and_place(self.fleet, self.catalog, self.host, mat_t, mat_r)
    }
}
