use openkor_math::{Mat3x4, Vec3};
use openkor_scene::DynamicPoseSlot;
use openkor_world::ids::TruckCarId;
use openkor_world::native_host::NativeWorldHost;
use std::collections::BTreeMap;

/// Maximum per-tick world translation jump (m) before pose interpolation snaps instead of blending.
const INTERP_TELEPORT_SNAP_DIST_SQ: f64 = 25.0 * 25.0;

#[inline]
fn mat_translation_dist_sq(a: &Mat3x4, b: &Mat3x4) -> f64 {
    let dx = f64::from(b.m[9] - a.m[9]);
    let dy = f64::from(b.m[10] - a.m[10]);
    let dz = f64::from(b.m[11] - a.m[11]);
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn lerp_f32(prev: f32, curr: f32, alpha: f32) -> f32 {
    prev + (curr - prev) * alpha
}

#[inline]
fn lerp_mat3x4(prev: Mat3x4, curr: Mat3x4, alpha: f32) -> Mat3x4 {
    DynamicPoseSlot { prev, curr }.interpolate(alpha)
}

/// Forward modular `[0, TAU)` blend for police roof flasher phase (snaps if delta > PI).
#[inline]
pub(super) fn lerp_siren_phase(prev: f32, curr: f32, alpha: f32) -> f32 {
    let a = alpha.clamp(0.0, 1.0);
    if a >= 1.0 {
        return curr;
    }
    let tau = core::f32::consts::TAU;
    let delta = (curr - prev).rem_euclid(tau);
    if delta > core::f32::consts::PI {
        curr
    } else {
        (prev + delta * a).rem_euclid(tau)
    }
}

/// Maps `[0, TAU)` siren phase to retail `(-PI, PI]` rotating beacon angle (`vehicle.rs:4849-4853`).
#[inline]
pub(super) fn beacon_angle_from_phase(phase: f32) -> f32 {
    if phase > core::f32::consts::PI {
        phase - core::f32::consts::TAU
    } else {
        phase
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PrevVehiclePose {
    pub(super) car_type: i32,
    pub(super) hidden: bool,
    pub(super) visual_world_mat: Mat3x4,
    pub(super) wheel_count: usize,
    pub(super) wheel_mats: [Mat3x4; 8],
    pub(super) rock_x: f32,
    pub(super) rock_y: f32,
    pub(super) siren_phase: f32,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PrevCabState {
    pub(super) car_id: TruckCarId,
    pub(super) speed_mps: f32,
    pub(super) fwd_speed_mps: f32,
    pub(super) rpm: f32,
    pub(super) fuel: f32,
    pub(super) steer_pedal: f32,
    pub(super) wiper_rot_y: f32,
}

/// Render-only start-of-tick `prev` snapshot cache blended against live `host` `curr` in `render()`.
///
/// Storing `prev`-only avoids duplicating `curr` matrices, leaves `openkor-world` / Oracle 100%
/// untouched, and guarantees paused `dev_menu` teleports/swaps appear immediately on screen.
#[derive(Debug, Default)]
pub(super) struct InterpPoseCache {
    pub(super) valid: bool,
    pub(super) camera_matrix: Mat3x4,
    pub(super) eye_frame_mat: Mat3x4,
    pub(super) camera_mode: i32,
    pub(super) look_dir: i32,
    pub(super) player_car: Option<TruckCarId>,
    pub(super) game_time: f64,
    pub(super) cab: Option<PrevCabState>,
    pub(super) vehicles: BTreeMap<TruckCarId, PrevVehiclePose>,
}

impl InterpPoseCache {
    pub(super) fn clear(&mut self) {
        self.valid = false;
        self.cab = None;
        self.vehicles.clear();
    }

    pub(super) fn capture_from_host(&mut self, host: &NativeWorldHost, wiper_rot_y: f32) {
        let pv = &host.world.core.player_view;
        let player_car = pv.validated_player_car(&host.world.core.vehicles);
        self.camera_matrix = host.env.scene.camera_matrix;
        self.eye_frame_mat = pv.eye_frame_mat_1568;
        self.camera_mode = pv.camera_mode_1400;
        self.look_dir = pv.look_dir_1396;
        self.player_car = player_car;
        self.game_time = host.env.clock.game_time;

        self.cab = player_car.and_then(|pcar| {
            let v = host.world.core.vehicles.get(pcar)?;
            let dash = host.world.core.vehicles.dash_snapshot(
                pcar,
                &host.world.core.fleet,
                &host.world.core.cabs,
            );
            let fwd_speed_mps = host
                .world
                .vehicle_sound_snapshot(pcar)
                .map_or(0.0, |ss| ss.cab_fwd_speed_13104);
            let steer_pedal = v
                .cab
                .and_then(|cid| host.world.core.cabs.get(cid))
                .map_or(0.0, |c| c.engine.pedal_10720);
            Some(PrevCabState {
                car_id: pcar,
                speed_mps: Vec3::new(dash.vel[0], dash.vel[1], dash.vel[2]).length() as f32,
                fwd_speed_mps,
                rpm: v.rpm2_20972,
                fuel: v.fuel_20988,
                steer_pedal,
                wiper_rot_y,
            })
        });

        self.vehicles.clear();
        for car_id in host.world.core.vehicles.iter_active() {
            let Some(v) = host.world.core.vehicles.get(car_id) else {
                continue;
            };
            let Some(body) = host.world.core.fleet.get(v.body) else {
                continue;
            };
            let wheel_count = usize::try_from(v.wheel_count_10424).unwrap_or(0).min(8);
            self.vehicles.insert(
                car_id,
                PrevVehiclePose {
                    car_type: v.car_type,
                    hidden: v.hidden_flag_9616 != 0,
                    visual_world_mat: body.item.mat692.mul_mat(&body.item.mat500),
                    wheel_count,
                    wheel_mats: v.wheel_mats_9652,
                    rock_x: v.rock_x_20308,
                    rock_y: v.rock_y_20312,
                    siren_phase: v.siren_phase_20512,
                },
            );
        }
        self.valid = true;
    }

    fn camera_snapped(&self, host: &NativeWorldHost) -> bool {
        if !self.valid {
            return true;
        }
        let pv = &host.world.core.player_view;
        let curr_player = pv.validated_player_car(&host.world.core.vehicles);
        if self.camera_mode != pv.camera_mode_1400
            || self.look_dir != pv.look_dir_1396
            || self.player_car != curr_player
        {
            return true;
        }
        mat_translation_dist_sq(&self.camera_matrix, &host.env.scene.camera_matrix)
            > INTERP_TELEPORT_SNAP_DIST_SQ
    }

    pub(super) fn interpolate_camera(&self, host: &NativeWorldHost, alpha: f32) -> Mat3x4 {
        let curr = host.env.scene.camera_matrix;
        if alpha >= 1.0 || self.camera_snapped(host) {
            return curr;
        }
        lerp_mat3x4(self.camera_matrix, curr, alpha)
    }

    pub(super) fn interpolate_eye_frame(&self, host: &NativeWorldHost, alpha: f32) -> Mat3x4 {
        let curr = host.world.core.player_view.eye_frame_mat_1568;
        if alpha >= 1.0 || self.camera_snapped(host) {
            return curr;
        }
        lerp_mat3x4(self.eye_frame_mat, curr, alpha)
    }

    pub(super) fn interpolate_game_time(&self, curr_time: f64, alpha: f32) -> f64 {
        if !self.valid
            || alpha >= 1.0
            || curr_time < self.game_time
            || (curr_time - self.game_time) > 0.25
        {
            return curr_time;
        }
        self.game_time + (curr_time - self.game_time) * f64::from(alpha.clamp(0.0, 1.0))
    }

    pub(super) fn interpolate_vehicle_pos(
        &self,
        car_id: TruckCarId,
        curr_world_mat: Mat3x4,
        alpha: f32,
    ) -> Vec3 {
        let cur_p = Vec3::new(
            curr_world_mat.m[9],
            curr_world_mat.m[10],
            curr_world_mat.m[11],
        );
        if !self.valid || alpha >= 1.0 {
            return cur_p;
        }
        let Some(prev) = self.vehicles.get(&car_id) else {
            return cur_p;
        };
        if mat_translation_dist_sq(&prev.visual_world_mat, &curr_world_mat)
            > INTERP_TELEPORT_SNAP_DIST_SQ
        {
            return cur_p;
        }
        let prev_p = Vec3::new(
            prev.visual_world_mat.m[9],
            prev.visual_world_mat.m[10],
            prev.visual_world_mat.m[11],
        );
        let a = alpha.clamp(0.0, 1.0);
        prev_p + (cur_p - prev_p) * a
    }

    pub(super) fn interpolate_vehicle(
        &self,
        car_id: TruckCarId,
        curr: PrevVehiclePose,
        alpha: f32,
    ) -> (Mat3x4, [Mat3x4; 8], f32, f32, f32) {
        let raw = (
            curr.visual_world_mat,
            curr.wheel_mats,
            curr.rock_x,
            curr.rock_y,
            curr.siren_phase,
        );
        if !self.valid || alpha >= 1.0 {
            return raw;
        }
        let Some(prev) = self.vehicles.get(&car_id) else {
            return raw;
        };
        if prev.car_type != curr.car_type
            || (prev.hidden && !curr.hidden)
            || mat_translation_dist_sq(&prev.visual_world_mat, &curr.visual_world_mat)
                > INTERP_TELEPORT_SNAP_DIST_SQ
        {
            return raw;
        }
        let a = alpha.clamp(0.0, 1.0);
        let world = lerp_mat3x4(prev.visual_world_mat, curr.visual_world_mat, a);
        let mut wheels = curr.wheel_mats;
        let n = curr.wheel_count.min(prev.wheel_count).min(8);
        for (dst, (&pw, &cw)) in wheels[..n]
            .iter_mut()
            .zip(prev.wheel_mats[..n].iter().zip(curr.wheel_mats[..n].iter()))
        {
            *dst = lerp_mat3x4(pw, cw, a);
        }
        let rx = lerp_f32(prev.rock_x, curr.rock_x, a);
        let ry = lerp_f32(prev.rock_y, curr.rock_y, a);
        let sp = lerp_siren_phase(prev.siren_phase, curr.siren_phase, a);
        (world, wheels, rx, ry, sp)
    }

    pub(super) fn interpolate_cab(
        &self,
        curr: PrevCabState,
        alpha: f32,
    ) -> (f32, f32, f32, f32, f32, f32) {
        let raw = (
            curr.speed_mps,
            curr.fwd_speed_mps,
            curr.rpm,
            curr.fuel,
            curr.steer_pedal,
            curr.wiper_rot_y,
        );
        if !self.valid || alpha >= 1.0 {
            return raw;
        }
        let Some(prev) = self.cab.filter(|c| c.car_id == curr.car_id) else {
            return raw;
        };
        let a = alpha.clamp(0.0, 1.0);
        (
            lerp_f32(prev.speed_mps, curr.speed_mps, a),
            lerp_f32(prev.fwd_speed_mps, curr.fwd_speed_mps, a),
            lerp_f32(prev.rpm, curr.rpm, a),
            lerp_f32(prev.fuel, curr.fuel, a),
            lerp_f32(prev.steer_pedal, curr.steer_pedal, a),
            lerp_f32(prev.wiper_rot_y, curr.wiper_rot_y, a),
        )
    }
}
