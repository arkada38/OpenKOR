use crate::catalog::CarCatalog;
use crate::history::FilterWindow;
use crate::host::{HostNodeHandle, SceneHost, SceneQueryKind};
use crate::ids::{CabId, MoverId};
use crate::object_ids::{matrix_from_pose, matrix_to_angles};
use crate::startup::DEFAULT_CAR_FLAG_SHORT;
use crate::truck_world::{HistoryRegistry, StartupRuntime};
use crate::{gt_or_unordered, lt_or_unordered, v3};
use openkor_math::{Mat3x4, Vec3, safe_sqrt};
use openkor_physics::chassis_step::{MAX_BODY_CONTACTS, MAX_BODY_PUSHES};
use openkor_physics::drivetrain::GEAR_SLOT_COUNT;
use openkor_physics::vehicle_physics::MAX_WHEELS;
use openkor_physics::vehicle_setup::{WEAR_RAMP_COUNT, WearRamp};
use std::collections::BTreeMap;

use super::types::{
    AXIS_Y, AXIS_Z, CabAiDriverState, CabNoiseTrigger, CabPhysicsGlobals, DEFAULT_THROTTLE_IDLE,
    GRAVITY_9_8_F32, NOISE_TRIGGER_COUNT, PB_0_1_F32, PB_0_5_F32, PB_0_5_F64, PB_4_0_F32,
    SENTINEL_3516, SHIFT_TIME_AUTO_DEFAULT, SLIDE_RADIUS_INIT, UNIT_INERTIA, VehicleCabState,
    car_type_record, clamp_wheels,
};

const TWO_PI_NOISE: f64 = std::f64::consts::TAU;

const PB_THIRD_F64: f64 = f64::from_bits(0x3fd5_5555_5555_5555);
const PB_0_2_F64: f64 = f64::from_bits(0x3fc9_9999_9999_999a);
const PB_0_15_F64: f64 = f64::from_bits(0x3fc3_3333_3333_3333);
const PB_1_4_F64: f64 = f64::from_bits(0x3ff6_6666_6666_6666);
const PB_0_25_F64: f64 = f64::from_bits(0x3fd0_0000_0000_0000);
const PB_NEG_100_F32: f32 = f32::from_bits(0xc2c8_0000);
const PB_1_2_F64: f64 = f64::from_bits(0x3ff3_3333_3333_3333);
const PB_THIRD_F32: f32 = f32::from_bits(0x3eaa_aaab);
const PB_3_0_F32: f32 = f32::from_bits(0x4040_0000);
const PB_1_5_F64: f64 = f64::from_bits(0x3ff8_0000_0000_0000);
const PB_RAND_ANGLE_SCALE: f64 = f64::from_bits(0x3f19_bc65_af2d_ebd1);
const WEAR_RATE_DEFAULT: f32 = f32::from_bits(0x3c8e_fa89);
const WEAR_RATE_GEARBOX: f32 = f32::from_bits(1_010_174_817);
const COSINE_FILTER_LEN: f32 = f32::from_bits(0x3f33_3333);

/// Retail Box-Muller Gaussian noise (`Veh_GaussianNoise`).
fn veh_gaussian_noise(mean: f32, stddev: f32, rng: &mut impl FnMut() -> i32) -> f64 {
    let mut u1 = (rng() as f32) / 32767.0_f32;
    let u2 = (rng() as f32) / 32767.0_f32;
    if u1 <= 0.0 {
        u1 = 0.000_01_f32;
    }
    let s = safe_sqrt(-2.0 * f64::from(u1).ln()) * f64::from(stddev);
    (f64::from(u2) * TWO_PI_NOISE).cos() * s + f64::from(mean)
}

#[inline]
fn startup_car_flag_short(startup: &StartupRuntime) -> i16 {
    startup
        .config
        .as_ref()
        .map_or(DEFAULT_CAR_FLAG_SHORT, |c| c.car.car_flag_short)
}

#[derive(Debug, Clone)]
struct CabSlot {
    generation: u32,
    cab: Option<VehicleCabState>,
}

/// Deterministic `BTreeMap`-backed registry of owned [`VehicleCabState`] instances
/// keyed by generational [`CabId`] handles.
#[derive(Debug, Clone, Default)]
pub struct CabFleet {
    slots: BTreeMap<u32, CabSlot>,
    free_indices: Vec<u32>,
    next_index: u32,
    live_count: usize,
    pub globals: CabPhysicsGlobals,
}

impl CabFleet {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.live_count
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.live_count == 0
    }

    #[must_use]
    pub fn get(&self, id: CabId) -> Option<&VehicleCabState> {
        let slot = self.slots.get(&id.index())?;
        if slot.generation != id.generation() {
            return None;
        }
        slot.cab.as_ref()
    }

    #[must_use]
    pub fn get_mut(&mut self, id: CabId) -> Option<&mut VehicleCabState> {
        let slot = self.slots.get_mut(&id.index())?;
        if slot.generation != id.generation() {
            return None;
        }
        slot.cab.as_mut()
    }

    pub(super) fn get_mut_with_globals(
        &mut self,
        id: CabId,
    ) -> Option<(&CabPhysicsGlobals, &mut VehicleCabState)> {
        let globals = &self.globals;
        let slot = self.slots.get_mut(&id.index())?;
        if slot.generation != id.generation() {
            return None;
        }
        Some((globals, slot.cab.as_mut()?))
    }

    /// Deterministic ascending iteration over all live [`CabId`] handles.
    pub fn ids(&self) -> impl Iterator<Item = CabId> + '_ {
        self.slots.iter().filter_map(|(&index, slot)| {
            slot.cab
                .as_ref()
                .and_then(|_| CabId::new(index, slot.generation))
        })
    }

    fn insert_cab(&mut self, cab: VehicleCabState) -> CabId {
        if let Some(index) = self.free_indices.pop() {
            let slot = self
                .slots
                .get_mut(&index)
                .expect("free index must exist in slots");
            slot.cab = Some(cab);
            self.live_count += 1;
            CabId::new(index, slot.generation).expect("slot generation is always >= 1")
        } else {
            let index = self.next_index;
            self.next_index = self.next_index.wrapping_add(1);
            self.slots.insert(
                index,
                CabSlot {
                    generation: 1,
                    cab: Some(cab),
                },
            );
            self.live_count += 1;
            CabId::new(index, 1).expect("generation 1 is valid")
        }
    }

    /// Destroys a live cab and frees its owned `HistoryRegistry` handles (`hist_force`, `hist_rpm`).
    pub fn destroy_cab(&mut self, id: CabId, histories: &mut HistoryRegistry) -> bool {
        let Some(slot) = self.slots.get_mut(&id.index()) else {
            return false;
        };
        if slot.generation != id.generation() {
            return false;
        }
        let Some(cab) = slot.cab.take() else {
            return false;
        };
        if cab.drivetrain.hist_force != 0 {
            histories.destroy(cab.drivetrain.hist_force);
        }
        if cab.drivetrain.hist_rpm != 0 {
            histories.destroy(cab.drivetrain.hist_rpm);
        }
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free_indices.push(id.index());
        self.live_count -= 1;
        true
    }

    /// Destroys all live cabs and frees every owned `HistoryRegistry` handle.
    pub fn clear(&mut self, histories: &mut HistoryRegistry) {
        let ids: Vec<CabId> = self.ids().collect();
        for id in ids {
            self.destroy_cab(id, histories);
        }
    }

    /// Constructs and initializes a vehicle cab from `catalog.types[car_type]` (`PhysBody_Construct`).
    ///
    /// `body_frame` is the vehicle type's model body frame (`Car_GetModels()[car_type].bodyFrame704`,
    /// defaulting to `Mat3x4::IDENTITY` when not yet populated from B3D nodes).
    #[allow(clippy::too_many_arguments)]
    pub fn spawn_cab<H: SceneHost>(
        &mut self,
        owner_room: HostNodeHandle,
        init_mat: Mat3x4,
        car_type: i32,
        body_frame: Mat3x4,
        body_owner: Option<MoverId>,
        catalog: &CarCatalog,
        histories: &mut HistoryRegistry,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> CabId {
        let mut cab = VehicleCabState::default();
        cab.pose.body_owner = body_owner;
        cab.engine.parts_query_9992 = startup_car_flag_short(startup);

        // Allocate history filters & pre-fill via `Arrays_FillLongAgo` at `main_view_time`.
        let mv_time = host.main_view_time();
        let long_ago_bits = ((mv_time - 1e10) as f32).to_bits();
        let hist_force = histories
            .create(FilterWindow::Parabola, 0.5, None, 0)
            .unwrap_or_else(|| {
                host.on_fatal("History_Construct failed for cab force filter");
                0
            });
        if hist_force != 0 {
            histories.fill(hist_force, long_ago_bits, 0);
        }
        let hist_rpm = histories
            .create(FilterWindow::Cosine, COSINE_FILTER_LEN, None, 0)
            .unwrap_or_else(|| {
                host.on_fatal("History_Construct failed for cab rpm filter");
                0
            });
        if hist_rpm != 0 {
            histories.fill(hist_rpm, long_ago_bits, 0);
        }
        cab.drivetrain.hist_force = hist_force;
        cab.drivetrain.hist_rpm = hist_rpm;

        // `Engine_Reset` inside `Engine_Construct`.
        let gt_init = host.game_time();
        cab.engine.time_up_10032 = gt_init;
        cab.engine.time_down_10040 = gt_init;

        let rec = car_type_record(catalog, car_type);
        if owner_room.is_null() {
            let name = rec.map_or("", |r| r.name_698166.as_str());
            host.on_fatal(&format!(
                "PhysBody_Construct: null owner room for '{name}' at ({}, {}, {})",
                init_mat.m[9], init_mat.m[10], init_mat.m[11]
            ));
        }

        let Some(rec) = rec.cloned() else {
            host.on_fatal(&format!("PhysBody_Construct: invalid car_type {car_type}"));
            return self.insert_cab(cab);
        };

        cab.pose.spawn_time_8 = host.game_time() as f32;
        cab.pose.elapsed_12 = 0.0;
        cab.pose.car_type_2252 = car_type;
        cab.pose.mass_9792 = rec.mass_96;
        cab.pose.inertia_8008 = v3(rec.inertia_412);
        cab.pose.inv_inertia_8020 = UNIT_INERTIA.div_components(cab.pose.inertia_8008);
        cab.pose.mat16 = Mat3x4::IDENTITY;
        cab.pose.mat2304 = Mat3x4::IDENTITY;

        let mt = body_frame.inverse();
        let mut wheel_count = rec.wheel_count_2144;
        if car_type >= catalog.types.type_groups[4] && car_type < catalog.types.type_groups[5] {
            wheel_count += 1;
            if wheel_count >= 8 {
                host.on_fatal(&format!(
                    "PhysBody_Construct: too many wheels ({wheel_count} >= 8)"
                ));
            }
        }
        cab.wheels.wheel_count_3540 = wheel_count;
        cab.snap.wheel_count_copy_13120 = wheel_count;

        let spring_scale = self.globals.spring_scale;
        for i in 0..MAX_WHEELS {
            let p0 = rec.susp_travel_748[i];
            let v = v3(rec.wheel_mounts_424[i]);
            cab.wheels.spring_rest_8060[i] =
                (f64::from(p0) * f64::from(PB_4_0_F32) * PB_THIRD_F64) as f32;
            cab.wheels.spring_max_8092[i] = p0;
            cab.wheels.stiffness_8124[i] = rec.wheel_stiffness_780[i];
            let w = Vec3::new(
                (f64::from(mt.m[6]) * f64::from(v.z)
                    + f64::from(mt.m[3]) * f64::from(v.y)
                    + f64::from(mt.m[0]) * f64::from(v.x)
                    + f64::from(mt.m[9])) as f32,
                (f64::from(mt.m[7]) * f64::from(v.z)
                    + f64::from(mt.m[4]) * f64::from(v.y)
                    + f64::from(mt.m[1]) * f64::from(v.x)
                    + f64::from(mt.m[10])) as f32,
                (f64::from(mt.m[8]) * f64::from(v.z)
                    + f64::from(mt.m[5]) * f64::from(v.y)
                    + f64::from(mt.m[2]) * f64::from(v.x)
                    + f64::from(mt.m[11])) as f32,
            );
            cab.wheels.hubs_7356[i] = w;
            let t = f64::from(spring_scale) * f64::from(p0) + f64::from(rec.wheel_radius);
            let ax = (t * f64::from(AXIS_Z.x)) as f32;
            let ay = (t * f64::from(AXIS_Z.y)) as f32;
            cab.wheels.body_contacts_6212[i] = Vec3::new(
                (f64::from(w.x) - f64::from(ax)) as f32,
                (f64::from(w.y) - f64::from(ay)) as f32,
                (f64::from(w.z) - t * f64::from(AXIS_Z.z)) as f32,
            );
            cab.wheels.rest_load_7484[i] = rec.wheel_damping_812[i];
        }

        // 6-wheel symmetry validation (`vehicle_physics.cpp:2349-2359`).
        if wheel_count == 6 {
            let h = &cab.wheels.hubs_7356;
            if h[0].y < 0.0
                || h[1].y < 0.0
                || h[2].y > 0.0
                || h[3].y > 0.0
                || h[4].y > 0.0
                || h[5].y > 0.0
                || h[0].x > 0.0
                || h[1].x < 0.0
                || h[2].x > 0.0
                || h[3].x < 0.0
                || h[4].x > 0.0
                || h[5].x < 0.0
                || f64::from(h[0].y).abs() * PB_0_2_F64
                    < (f64::from(h[1].y) - f64::from(h[0].y)).abs()
                || f64::from(h[2].y).abs() * PB_0_2_F64
                    < (f64::from(h[3].y) - f64::from(h[2].y)).abs()
                || f64::from(h[4].y).abs() * PB_0_2_F64
                    < (f64::from(h[5].y) - f64::from(h[4].y)).abs()
            {
                host.on_fatal("PhysBody_Construct: bad 6-wheel layout");
            }
        }

        // Gravity and weight.
        let grav = Vec3::new(
            (-f64::from(AXIS_Z.x) * f64::from(GRAVITY_9_8_F32)) as f32,
            (f64::from(-AXIS_Z.y) * f64::from(GRAVITY_9_8_F32)) as f32,
            (f64::from(-AXIS_Z.z) * f64::from(GRAVITY_9_8_F32)) as f32,
        );
        cab.pose.gravity_3392 = grav;
        let mass_d = f64::from(cab.pose.mass_9792);
        cab.pose.weight_3156 = Vec3::new(
            (mass_d * f64::from(grav.x)) as f32,
            (mass_d * f64::from(grav.y)) as f32,
            (mass_d * f64::from(grav.z)) as f32,
        );
        let grav_z_abs = f64::from(grav.z).abs() as f32;
        cab.pose.accel_mag_3452 = grav_z_abs;
        cab.pose.normal_accel_9788 = grav_z_abs;

        // Control ramps 0 (torque) & 1 (fuel).
        let l192 = rec.max_torque;
        cab.wear.ramps[0].flags_48 = 3;
        cab.wear.ramps[0].set_range(0, (f64::from(l192) * PB_0_15_F64) as f32, l192, 1.0);
        cab.wear.ramps[0].set_range(
            1,
            (f64::from(l192) * PB_0_25_F64) as f32,
            (f64::from(l192) * PB_1_4_F64) as f32,
            1.0,
        );
        let l108 = rec.fuel_coeff_12;
        let l112 = rec.fuel_coeff_16;
        cab.wear.ramps[1].flags_48 = 2;
        cab.wear.ramps[1].set_range(0, 0.0, l108, l112);
        cab.wear.ramps[1].set_range(
            1,
            0.0,
            (f64::from(l108) + f64::from(l108)) as f32,
            (f64::from(l112) + f64::from(l112)) as f32,
        );
        cab.snap.saved_fuel_max_15480 = cab.wear.ramps[1].value() as f32;
        cab.drivetrain.no_fuel_15484 = 0;

        // 4 noise triggers (`Phys4eb3c0_NewPart`, k = 0..4, mean = 300.0f).
        for (k, trig) in cab
            .wear
            .triggers
            .iter_mut()
            .enumerate()
            .take(NOISE_TRIGGER_COUNT)
        {
            let t = host.game_time() as f32;
            let mean = 300.0_f32;
            let mut sample =
                veh_gaussian_noise(mean, (f64::from(mean) * 0.1) as f32, &mut || host.rng_i32());
            let bound = f64::from(mean) * 2.0;
            if sample > bound {
                sample = bound - (sample - bound);
            }
            *trig = CabNoiseTrigger {
                last_time: t,
                next_time: (sample + f64::from(t)) as f32,
                mean_interval: mean,
                kind: k as i32,
                done: false,
            };
        }

        // Insert early so we can reuse `set_mass`, `wheels_load_shares`, `put_down`, etc.
        let id = self.insert_cab(cab);
        self.set_mass(
            id,
            rec.mass_96,
            &body_frame,
            v3(rec.inertia_412),
            catalog,
            host,
        );

        {
            let cab = self.get_mut(id).expect("just inserted");
            cab.pose.downforce_9796 = rec.roll_speed_factor;
            cab.pose.drag_front_9800 = rec.air_drag;
            cab.pose.drag_side_9804 = rec.drag_param_180;
            cab.pose.aero_arm_9908 = AXIS_Z;

            let mut minx = 100.0_f32;
            let mut maxx = -100.0_f32;
            let mut miny = 100.0_f32;
            let mut maxy = f64::from(PB_NEG_100_F32);
            for &w in &cab.wheels.hubs_7356 {
                if w.x < minx {
                    minx = w.x;
                }
                if gt_or_unordered(w.x, maxx) {
                    maxx = w.x;
                }
                if w.y < miny {
                    miny = w.y;
                }
                if maxy < f64::from(w.y) {
                    maxy = f64::from(w.y);
                }
            }
            let wd = f64::from(maxx) - f64::from(minx);
            let wf = wd as f32;
            let qd = wd * wd * PB_0_5_F64 * PB_1_2_F64;
            let qf = qd as f32;
            cab.pose.drag_front_9800 = (qd * f64::from(cab.pose.drag_front_9800)) as f32;
            let h = maxy - f64::from(miny);
            cab.pose.drag_side_9804 =
                (h * f64::from(qf) / f64::from(wf) * f64::from(cab.pose.drag_side_9804)) as f32;
            let c = h * f64::from(PB_0_1_F32) + f64::from(wf) * f64::from(PB_THIRD_F32);
            cab.pose.aero_arm_9908 = Vec3::new(
                (c * f64::from(AXIS_Z.x)) as f32,
                (c * f64::from(AXIS_Z.y)) as f32,
                (c * f64::from(AXIS_Z.z)) as f32,
            );

            cab.pose.slide_radius_6668 = SLIDE_RADIUS_INIT;
            cab.wheels.wheel_radius_7024 = rec.wheel_radius;
            for i in 0..MAX_WHEELS {
                cab.wheels.wheel_radii_7028[i] = rec.wheel_radius;
                cab.wheels.flat_radii_7060[i] = rec.wheel_param_104;
                let len = cab.wheels.hubs_7356[i].length() as f32;
                cab.wheels.hub_lens_7452[i] = len;
                if gt_or_unordered(len, cab.pose.slide_radius_6668) {
                    cab.pose.slide_radius_6668 = len;
                }
            }

            let h0 = cab.wheels.hubs_7356[0];
            let h1 = cab.wheels.hubs_7356[1];
            let h2 = cab.wheels.hubs_7356[2];
            let h3 = cab.wheels.hubs_7356[3];
            let pb_len = |a: Vec3, b: Vec3| -> f32 {
                Vec3::new(
                    (f64::from(a.x) - f64::from(b.x)) as f32,
                    (f64::from(a.y) - f64::from(b.y)) as f32,
                    (f64::from(a.z) - f64::from(b.z)) as f32,
                )
                .length() as f32
            };
            if wheel_count >= 4 {
                cab.pose.axle_tols_8036[0] = pb_len(h2, h0);
                cab.pose.axle_tols_8036[1] = pb_len(h0, h1);
                cab.pose.axle_tols_8036[2] = pb_len(h1, h3);
                cab.pose.axle_tols_8036[3] = pb_len(h3, h2);
                let b = pb_len(h1, h3);
                cab.pose.wheelbase_8032 =
                    ((f64::from(pb_len(h0, h2)) + f64::from(b)) * f64::from(PB_0_5_F32)) as f32;
                cab.pose.track_front_8052 = f64::from(h0.y).abs() as f32;
                cab.pose.track_rear_8056 = f64::from(h2.y).abs() as f32;
                if wheel_count == 6 {
                    let h4 = cab.wheels.hubs_7356[4];
                    let h5 = cab.wheels.hubs_7356[5];
                    let b6 = pb_len(h1, h5);
                    cab.pose.wheelbase_8032 = ((f64::from(pb_len(h0, h4)) + f64::from(b6))
                        * f64::from(PB_0_5_F32))
                        as f32;
                    cab.pose.track_rear_8056 = f64::from(h4.y).abs() as f32;
                }
            } else {
                let d = pb_len(h0, h1);
                cab.pose.wheelbase_8032 = d;
                cab.pose.axle_tols_8036 = [d; 4];
            }

            cab.wheels.driving_7092 = rec.wheel_drive_flags;
            cab.wheels.brake_enabled_7156 = rec.wheel_brake_flags;
            cab.wheels.steered_7124 = rec.wheel_steer_flags;

            cab.drivetrain.gear_7196 = 1;
            cab.drivetrain.target_gear_7200 = -1;
            cab.drivetrain.auto_gearbox_7188 = 1;
            cab.drivetrain.gear_max_7192 = rec.gear_count;
            cab.snap.saved_gear_max_15324 = rec.gear_count;
            cab.drivetrain.final_drive_7296 = rec.final_drive;
            let max_g = rec.gear_count.clamp(-1, (GEAR_SLOT_COUNT - 1) as i32);
            if max_g >= 0 {
                for i in 0..=(max_g as usize) {
                    cab.drivetrain.cab_gear_ratios_7236[i] =
                        (f64::from(rec.gear_ratio[i]) * f64::from(rec.final_drive)) as f32;
                }
            }
            cab.drivetrain.rpm_7300 = 0.0;
            cab.drivetrain.torque_rpm_7304 = rec.torque_rpm;
            cab.drivetrain.engine_brake_7308 = rec.engine_brake;
            let eb = cab.drivetrain.engine_brake_7308;
            cab.wear.ramps[6].set_range(0, 0.0, 0.0, 0.0);
            cab.wear.ramps[6].set_range(
                1,
                (f64::from(eb) * PB_0_25_F64) as f32,
                (f64::from(eb) + f64::from(eb)) as f32,
                0.0,
            );
            cab.wear.ramps[5].set_range(0, 1.0, 1.0, 1.0);
            cab.wear.ramps[5].set_range(1, 0.8, 0.8, 1.0);
            cab.drivetrain.drive_force_7316 = 0.0;
            cab.drivetrain.slip_scale_7352 = 1.0;
            cab.drivetrain.shift_times_7216 = [0.5, SHIFT_TIME_AUTO_DEFAULT, PB_0_1_F32];
            cab.drivetrain.start_time_7228 = host.game_time() as f32;
            cab.drivetrain.stall_delay_7232 = 0.5;
            cab.drivetrain.shift_start_7212 = 0.0;
            cab.drivetrain.shifting_7204 = 0;

            cab.wear.ramps[3].set_range(0, 0.1, 1.0, 60.0);
            cab.wear.ramps[3].set_range(1, 0.5, 1.0, 120.0);
            cab.wear.ramps[4].set_range(0, 0.0, 1.0, 10.0);
            cab.wear.ramps[4].set_range(1, 0.0, 1.0, 20.0);
            cab.wear.ramps[2].set_range(0, 0.6, 1.0, 30000.0);
            cab.wear.ramps[2].set_range(1, 0.8, 1.0, 60000.0);
            cab.wear.ramps[2].set_range(2, 0.8, 1.0, 60000.0);

            cab.snap.room_replaced_15444 = 0;
            cab.pose.room6884 = owner_room;
            cab.pose.room244 = owner_room;
            cab.pose.room6672 = owner_room;
            cab.pose.mat16 = init_mat;

            // Ground ray probe directly below `init_mat.pos` (`vehicle_physics.cpp:2505-2544`).
            let p52 = Vec3::new(
                cab.pose.mat16.m[9],
                cab.pose.mat16.m[10],
                cab.pose.mat16.m[11],
            );
            let ux = f64::from(AXIS_Z.x) + f64::from(AXIS_Z.x);
            let uy = (f64::from(AXIS_Z.y) + f64::from(AXIS_Z.y)) as f32;
            let uz = (f64::from(AXIS_Z.z) + f64::from(AXIS_Z.z)) as f32;
            let start = Vec3::new(
                (ux + f64::from(p52.x)) as f32,
                (f64::from(uy) + f64::from(p52.y)) as f32,
                (f64::from(uz) + f64::from(p52.z)) as f32,
            );
            let dx = f64::from(AXIS_Z.x) * f64::from(PB_3_0_F32);
            let dy = (f64::from(AXIS_Z.y) * f64::from(PB_3_0_F32)) as f32;
            let dz = (f64::from(AXIS_Z.z) * f64::from(PB_3_0_F32)) as f32;
            let end = Vec3::new(
                (f64::from(p52.x) - dx) as f32,
                (f64::from(p52.y) - f64::from(dy)) as f32,
                (f64::from(p52.z) - f64::from(dz)) as f32,
            );
            let hit = if cab.engine.parts_query_9992 != 0 {
                host.query_scene(
                    SceneQueryKind::WheelGroundParts2,
                    None,
                    owner_room,
                    start,
                    end,
                    0.0,
                )
            } else {
                let res = host.query_scene(
                    SceneQueryKind::WheelGroundDefault,
                    None,
                    owner_room,
                    start,
                    end,
                    0.0,
                );
                if let Some(h) = res
                    && (h.raw_flags & 2) != 0
                    && h.hit_node.is_null()
                {
                    cab.snap.room_replaced_15444 = 1;
                    host.on_fatal("PhysBody_Construct: no ground room below spawn point");
                }
                res
            };
            if let Some(h) = hit
                && (h.raw_flags & 1) != 0
            {
                let t = (f64::from(cab.wheels.wheel_radius_7024)
                    - f64::from(cab.wheels.hubs_7356[0].z))
                    + f64::from(spring_scale) * f64::from(cab.wheels.spring_max_8092[0]);
                let ax = (f64::from(h.normal.x) * t) as f32;
                let ay = (f64::from(h.normal.y) * t) as f32;
                let az = f64::from(h.normal.z) * t;
                cab.pose.mat16.m[9] = (f64::from(h.point.x) + f64::from(ax)) as f32;
                cab.pose.mat16.m[10] = (f64::from(ay) + f64::from(h.point.y)) as f32;
                cab.pose.mat16.m[11] = (az + f64::from(h.point.z)) as f32;
            }

            cab.pose.mat6888 = cab.pose.mat16;
            cab.pose.mat2256 = cab.pose.mat16;
            let inv = cab.pose.mat16.inverse();
            cab.pose.mat2304 = inv;
            cab.pose.mat2352 = inv;
            cab.pose.mean_normal_196 = Vec3::ZERO;
            let m = &cab.pose.mat16.m;
            for i in 0..MAX_WHEELS {
                let nrm = Vec3::new(0.0, 0.0, 1.0);
                cab.pose.mean_normal_196 += nrm;
                let c0 =
                    (f64::from(spring_scale) * f64::from(cab.wheels.spring_max_8092[i])) as f32;
                cab.wheels.spring_3544[i] = c0;
                cab.wheels.prev_travel_3576[i] = c0;
                cab.wheels.wheel_comp_3608[i] = c0;

                let w = cab.wheels.hubs_7356[i];
                let t = f64::from(c0) + f64::from(cab.wheels.wheel_radius_7024);
                let ax = (t * f64::from(AXIS_Z.x)) as f32;
                let ay = (t * f64::from(AXIS_Z.y)) as f32;
                let az = t * f64::from(AXIS_Z.z);
                let x = f64::from(m[3]) * f64::from(w.y)
                    + f64::from(m[6]) * f64::from(w.z)
                    + f64::from(w.x) * f64::from(m[0])
                    + f64::from(m[9]);
                let y = (f64::from(m[4]) * f64::from(w.y)
                    + f64::from(m[1]) * f64::from(w.x)
                    + f64::from(m[7]) * f64::from(w.z)
                    + f64::from(m[10])) as f32;
                let z = (f64::from(m[5]) * f64::from(w.y)
                    + f64::from(m[2]) * f64::from(w.x)
                    + f64::from(m[8]) * f64::from(w.z)
                    + f64::from(m[11])) as f32;
                let pt = Vec3::new(
                    (x - f64::from(ax)) as f32,
                    (f64::from(y) - f64::from(ay)) as f32,
                    (f64::from(z) - az) as f32,
                );
                cab.wheels.wheels[i].normal = nrm;
                cab.wheels.wheels[i].point = pt;
                cab.wheels.wheels[i].touching = 1;
                cab.wheels.wheels[i].flags26 = 0;
                cab.wheels.prev_wheels[i] = cab.wheels.wheels[i];

                let u = f64::from(cab.wheels.wheel_radii_7028[i]) + f64::from(c0);
                let cx = (u * f64::from(AXIS_Z.x)) as f32;
                let cy = (u * f64::from(AXIS_Z.y)) as f32;
                let r0 = (f64::from(w.x) - f64::from(cx)) as f32;
                let r1 = (f64::from(w.y) - f64::from(cy)) as f32;
                let r2 = f64::from(w.z) - u * f64::from(AXIS_Z.z);
                let g = Vec3::new(
                    (r2 * f64::from(m[6])
                        + f64::from(r1) * f64::from(m[3])
                        + f64::from(r0) * f64::from(m[0])
                        + f64::from(m[9])) as f32,
                    (f64::from(r0) * f64::from(m[1])
                        + r2 * f64::from(m[7])
                        + f64::from(r1) * f64::from(m[4])
                        + f64::from(m[10])) as f32,
                    (f64::from(r0) * f64::from(m[2])
                        + r2 * f64::from(m[8])
                        + f64::from(r1) * f64::from(m[5])
                        + f64::from(m[11])) as f32,
                );
                cab.wheels.wheel_hubs_100[i] = g;
                cab.wheels.prev_hubs_6116[i] = g;
                cab.wheels.airborne_6564[i] = 0;
                cab.wheels.aux_3708[i] = 0.0;
                cab.wheels.shake_vel_3676[i] = 0.0;
                cab.wheels.shake_3644[i] = 0.0;
                cab.wheels.wheel_loads_15248[i] = 0.0;
                cab.wheels.aux_4040[i] = 0.0;
                cab.wheels.aux_3976[i] = 0.0;
                cab.wheels.wheel_queries[i].material = None;
            }
            let a = if cab.wheels.wheel_comp_3608[2] < cab.wheels.wheel_comp_3608[3] {
                cab.wheels.wheel_comp_3608[3]
            } else {
                cab.wheels.wheel_comp_3608[2]
            };
            let b = if cab.wheels.wheel_comp_3608[0] < cab.wheels.wheel_comp_3608[1] {
                cab.wheels.wheel_comp_3608[1]
            } else {
                cab.wheels.wheel_comp_3608[0]
            };
            cab.wheels.max_comp_3640 = if b < a { a } else { b };
            cab.pose.mean_normal_196.normalize_in_place();
            cab.pose.ground_normal_208 = cab.pose.mean_normal_196;

            // Backup `[7024..7516)` -> `[7516..8008)` (`memcpy(7516, 7024, 492)`).
            cab.wheels.base_wheel_radii_7520 = cab.wheels.wheel_radii_7028;
            cab.wheels.base_flat_radii_7552 = cab.wheels.flat_radii_7060;
            cab.drivetrain.base_gear_max_7684 = cab.drivetrain.gear_max_7192;
            cab.drivetrain.base_shift_times_7708 = cab.drivetrain.shift_times_7216;
            cab.wheels.base_drive_load_7812 = cab.wheels.drive_load_7320;
            cab.wheels.base_hubs_7848 = cab.wheels.hubs_7356;
        }

        self.wheels_load_shares(id, catalog, host);

        {
            let cab = self.get_mut(id).expect("live cab");
            let nc = clamp_wheels(cab.wheels.wheel_count_3540);
            for i in 0..nc {
                let v = -(f64::from(cab.pose.gravity_3392.z)
                    * f64::from(cab.wheels.load_shares_9808[i])
                    * f64::from(cab.pose.mass_9792));
                cab.wheels.normal_load_3360[i] = v as f32;
                let w = (v * PB_1_5_F64) as f32;
                cab.wheels.drive_load_7320[i] = w;
                cab.wheels.base_drive_load_7812[i] = w;
            }
            for i in 0..nc {
                let a = f64::from(cab.wheels.spring_max_8092[i])
                    - (f64::from(cab.wheels.normal_load_3360[i])
                        / f64::from(cab.wheels.stiffness_8124[i]))
                    .abs();
                cab.wheels.spring_3544[i] = if a < 0.0 {
                    0.0
                } else if gt_or_unordered(a, f64::from(cab.wheels.spring_max_8092[i])) {
                    cab.wheels.spring_max_8092[i]
                } else {
                    a as f32
                };
            }

            cab.pose.vel_64 = Vec3::ZERO;
            cab.pose.lean_vel_220 = Vec3::ZERO;
            cab.pose.body_spin_88 = Vec3::ZERO;
            cab.pose.lean_spin_232 = Vec3::ZERO;
            cab.pose.world_spin_76 = Vec3::ZERO;
            cab.pose.zero_3120 = Vec3::ZERO;
            cab.pose.zero_3108 = Vec3::ZERO;
            cab.pose.tyre_force_3192 = Vec3::ZERO;
            cab.pose.zero_3468 = Vec3::ZERO;
            cab.pose.sentinel_3516 = SENTINEL_3516;
            cab.pose.zero_3404 = Vec3::ZERO;
            cab.pose.speed_rear_3536 = 0.0;
            cab.pose.speed_front_3532 = 0.0;
            cab.pose.speed_3520 = 0.0;
            cab.pose.proj_speed_3524 = 0.0;
            let m = &cab.pose.mat16.m;
            cab.pose.forward_2604 = Vec3::new(
                (f64::from(AXIS_Y.z) * f64::from(m[6])
                    + f64::from(AXIS_Y.y) * f64::from(m[3])
                    + f64::from(AXIS_Y.x) * f64::from(m[0])) as f32,
                (f64::from(AXIS_Y.z) * f64::from(m[7])
                    + f64::from(AXIS_Y.y) * f64::from(m[4])
                    + f64::from(AXIS_Y.x) * f64::from(m[1])) as f32,
                (f64::from(AXIS_Y.z) * f64::from(m[8])
                    + f64::from(AXIS_Y.y) * f64::from(m[5])
                    + f64::from(AXIS_Y.x) * f64::from(m[2])) as f32,
            );
            // `Body_SetPosition(0)` & `Body_SetVec88(0)` follow right below.
            cab.pose.odometer_3808 = 0.0;
        }
        self.set_position(id, Vec3::ZERO, host);
        self.set_vec88(id, Vec3::ZERO);
        self.reset_engine(id, host);

        let dec = {
            let cab = self.get_mut(id).expect("live cab");
            cab.drivetrain.saved_down_6940 = 0.0;
            cab.drivetrain.saved_up_6936 = 0.0;
            cab.drivetrain.prev_hold_6944 = 0;
            cab.drivetrain.throttle_time_6104 = host.game_time() as f32;
            cab.drivetrain.brake_time_6108 = host.game_time() as f32;
            cab.drivetrain.fuel_ref_time_6112 = host.game_time() as f32;
            cab.engine.pedal_10720 = 0.0;
            cab.engine.brake_10716 = 0.0;
            cab.engine.throttle_10712 = DEFAULT_THROTTLE_IDLE;
            cab.engine.cruise_easing_10728 = 0;
            cab.snap.water_drag_coeff_13492 = cab.wheels.wheel_radius_7024;
            cab.snap.tipped_13124 = 0;
            cab.snap.launch_flag_13516 = 0;
            cab.snap.skid_flag_15384 = 0;
            cab.snap.saved_odo_13112 = 0.0;
            for i in 0..MAX_WHEELS {
                cab.wheels.slip_mark_13520[i] = 0;
                cab.wheels.susp_track_13552[i] = if i / 2 != 0 {
                    rec.susp_188
                } else {
                    rec.susp_184
                };
            }
            cab.snap.saved_target_15332 = 1;
            cab.snap.saved_shift_start_15376 = 0.0;
            cab.snap.saved_start_time_15380 = 0.0;
            cab.snap.shift_out_15412 = 0;
            cab.snap.saved_throttle_15416 = 0.0;
            cab.snap.saved_rpm_15420 = 0.0;
            cab.snap.saved_rpm_clamped_15424 = 0.0;
            cab.snap.saved_gear_15320 = 1;
            cab.drivetrain.fuel_15316 = 0.0;
            cab.snap.saved_brake_15312 = 0.0;
            cab.snap.brake_active_15440 = 0;
            cab.snap.saved_clutch_15488 = 0;
            cab.drivetrain.clutch_state_6948 = 0;
            cab.snap.saved_gearbox_wear_15504 = 0;
            cab.snap.wear_mask_15508 = 0;
            cab.snap.steer_wear_15512 = 0;
            cab.drivetrain.starter_time_6952 = 0.5;
            cab.drivetrain.slip_time_6956 = 0.0;
            cab.wheels.surface_grip_9840 = [0.5; MAX_WHEELS];
            cab.wheels.saved_surface_grip_15280 = [0.5; MAX_WHEELS];
            cab.pose.mean_grip_9904 = 0.5;
            cab.pose.steer_tan_6676 = 0.0;
            cab.pose.i6680 = 0;
            cab.pose.steer_angle_6688 = 0.0;
            cab.pose.inner_angle_6692 = 0.0;
            cab.pose.mean_slip_front_6696 = 0.0;
            cab.pose.sin_diff_6744 = 0.0;
            cab.pose.sin_inner_6740 = 0.0;
            cab.pose.sin_outer_6736 = 0.0;
            for i in 0..MAX_WHEELS {
                let rr = host.rng_i32();
                let f = (f64::from(rr) * PB_RAND_ANGLE_SCALE) as f32;
                cab.wheels.wheel_angle_3740[i] = f;
                cab.wheels.wheel_spin_3772[i] = 0.0;
                cab.snap.saved_wheel_angle_13164[i] = f;
                cab.wheels.slip_angle_6704[i] = 0.0;
                cab.snap.saved_slip_angle_13196[i] = 0.0;
                cab.wheels.slip_cos_6780[i] = 1.0;
                cab.wheels.slip_sin_6748[i] = 0.0;
            }
            let n = cab.pose.ground_normal_208;
            for i in 0..MAX_WHEELS {
                cab.wheels.contact_vel_6308[i] = cab.pose.proj_vel_2544;
                cab.wheels.speed_6500[i] = cab.pose.fwd_speed_3528;
                cab.wheels.slope_speed_6532[i] = cab.pose.fwd_speed_3528;
                cab.wheels.contact_dir_6404[i] = cab.pose.ground_forward_2616;
                cab.wheels.roll_dir_2628[i] = cab.pose.ground_forward_2616;
                cab.wheels.wheel_fwd_2724[i] = cab.pose.ground_forward_2616;
                let v = cab.wheels.roll_dir_2628[i];
                let c = Vec3::new(
                    (f64::from(n.y) * f64::from(v.z) - f64::from(n.z) * f64::from(v.y)) as f32,
                    (f64::from(v.x) * f64::from(n.z) - f64::from(v.z) * f64::from(n.x)) as f32,
                    (f64::from(n.x) * f64::from(v.y) - f64::from(n.y) * f64::from(v.x)) as f32,
                );
                cab.wheels.slip_side_2820[i] = c;
                cab.wheels.wheel_side_2916[i] = c;
                cab.wheels.slip_sin_6748[i] = 0.0;
                cab.wheels.slip_cos_6780[i] = 1.0;
                cab.wheels.slip_angle_6704[i] = 0.0;
                cab.wheels.grip_limit_3328[i] = (f64::from(cab.wheels.surface_grip_9840[i])
                    * f64::from(cab.wheels.normal_load_3360[i]))
                    as f32;
            }
            let dec = matrix_to_angles(&cab.pose.mat16);
            cab.pose.mat16 = matrix_from_pose(dec[0], dec[1], dec[2], dec[3], dec[4], dec[5]);
            cab.pose.mat8196 = Mat3x4::IDENTITY;

            cab.wear.wear_ramps.fill(WearRamp {
                level: 0,
                max_level: 1,
                kind: 0,
                frac: 0.0,
                rate: WEAR_RATE_DEFAULT,
            });
            for i in 0..MAX_WHEELS {
                cab.wear.wear_ramps[11 + i].max_level = 2;
                cab.wear.wear_ramps[11 + i].kind = -2;
                cab.wear.wear_ramps[3 + i].max_level = 3;
                cab.wear.wear_ramps[3 + i].rate = DEFAULT_THROTTLE_IDLE;
                cab.wear.wear_ramps[19 + i].max_level = 1;
            }
            cab.wear.wear_ramps[1].rate = WEAR_RATE_GEARBOX;
            cab.wear.wear_ramps[1].max_level = 2;
            cab.wear.wear_ramps[0].rate = WEAR_RATE_DEFAULT;
            cab.wear.wear_ramps[0].max_level = 3;
            cab.wear.wear_ramps[2].max_level = 3;
            cab.wear.wear_ramps[2].kind = -3;
            dec
        };

        self.axis_restart(id);
        self.set_position(id, Vec3::ZERO, host);
        self.set_vec88(id, Vec3::ZERO);
        let (r6884, m6888) = {
            let cab = self.get(id).expect("live cab");
            (cab.pose.room6884, cab.pose.mat6888)
        };
        self.put_down(id, 2, r6884, &m6888, catalog, startup, host);

        {
            let cab = self.get_mut(id).expect("live cab");
            if cab.wheels.wheels[0].touching != 0 {
                let w0 = cab.wheels.wheels[0];
                let a = f64::from(cab.pose.mat16.m[9]) - f64::from(w0.point.x);
                let b = f64::from(cab.pose.mat16.m[10]) - f64::from(w0.point.y);
                let c = f64::from(cab.pose.mat16.m[11]) - f64::from(w0.point.z);
                cab.pose.ground_height_8736 = (a * f64::from(w0.normal.x)
                    + (c * f64::from(w0.normal.z) + b * f64::from(w0.normal.y)))
                    as f32;
            }
            let nc = clamp_wheels(cab.wheels.wheel_count_3540);
            let mut gp = Vec3::ZERO;
            for w in cab.wheels.wheels.iter().take(nc) {
                gp += w.point;
            }
            cab.pose.ground_point_8724 = gp.scale(0.25);
            cab.pose.i3312 = 0;
            cab.pose.i3316 = 0;
            cab.pose.damp_vel_3320 = 1000.0;
            cab.pose.damp_spin_3324 = 100.0;
            cab.pose.water_damp_3216 = Vec3::ZERO;
            cab.pose.water_spin_damp_3288 = Vec3::ZERO;
            cab.pose.contact_force_3228 = Vec3::ZERO;
            cab.pose.contact_torque_3300 = Vec3::ZERO;
            cab.substep.mode_9784 = 1;
            cab.substep.i9780 = -1;
            cab.substep.state_step_9776 = 0;
        }

        self.prepare_steps(id, 1, host);
        self.body_step(id, &dec, catalog, host);

        {
            let cab = self.get_mut(id).expect("live cab");
            cab.snap.gravel_hit_15448 = 0;
            cab.snap.gravel_impulse_15452 = Vec3::ZERO;
            cab.snap.puncture_flag_15492 = 0;
            cab.snap.random_step_flag_15496 = 0;
            cab.wheels.punctured_9920 = [0; MAX_WHEELS];
            cab.wheels.puncture_time_9952 = [0.0; MAX_WHEELS];
            cab.snap.pending_mode_15500 = 0;
        }
        id
    }

    // -----------------------------------------------------------------------
    // Engine control & trigger helpers (`vehicle_physics.cpp:184-258, 639-710, 873-890`)

    /// Resets transient engine control inputs (`Engine_Reset`, `vehicle_physics.cpp:184`).
    pub fn reset_engine<H: SceneHost>(&mut self, id: CabId, host: &mut H) {
        let t = host.game_time();
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        cab.engine.manual_throttle_9996 = 0.0;
        cab.engine.pedal_brake_10000 = 1.0;
        cab.engine.rev_state_10008 = 0;
        cab.engine.rev_key_10010 = 0;
        cab.engine.manual_gas_10004 = 0;
        cab.engine.brake_key_10006 = 0;
        cab.engine.i10016 = 0;
        cab.engine.cruise_target_10012 = 0.0;
        cab.engine.upright_reset_10056 = 0;
        cab.engine.gear_req_10054 = 0;
        // Retail `Engine_Reset` writes `1.0f` to `self + 44` (`cab + 10028`), NOT `grip_ease_10024` (`+10024`).
        cab.engine.f10028 = 1.0;
        cab.engine.time_down_10040 = t;
        cab.engine.time_up_10032 = t;
        cab.engine.key_down_9987 = 0;
        cab.engine.key_up_9986 = 0;
        cab.engine.key_hold_9985 = 0;
        cab.engine.s10052 = 0;
        cab.engine.contact_forces_a_10244 = [Vec3::ZERO; MAX_BODY_CONTACTS];
        cab.engine.contact_count_10176 = 0;
        cab.engine.push_count_10180 = 0;
        cab.engine.starter_req_10108 = 0;
    }

    /// Sets key flags (`Engine_SetKeys`, `vehicle_physics.cpp:211`).
    pub fn engine_set_keys(&mut self, id: CabId, a: bool, b: bool) {
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        cab.engine.auto_pedal_9988 = i16::from(a);
        cab.engine.cruise_9990 = u16::from(b);
    }

    /// Initializes the AI driver cab tail matching retail `Effect4d2790_Construct`
    /// (`src/truck/effects.cpp:2331-2355`).
    pub fn init_ai_driver_defaults<H: SceneHost>(
        &mut self,
        id: CabId,
        is_multiplayer_slave: bool,
        host: &mut H,
    ) {
        if self.get(id).is_none() {
            return;
        }
        let r = host.rng_i32() % 4;
        self.engine_set_keys(id, true, true);
        let Some(cab) = self.get_mut(id) else {
            return;
        };
        cab.engine.full_sim_10088 = i32::from(!is_multiplayer_slave);
        cab.ai_driver = CabAiDriverState {
            max_lane_16508: r,
            lane_slot_16476: r * 2,
            ..CabAiDriverState::default()
        };
    }

    /// Appends one contact slot (`Engine_AddContact`, `vehicle_physics.cpp:217`).
    ///
    /// Note retail argument mapping: `pt -> +10184`, `force_a -> +10244`, `force_b -> +10304`.
    pub fn engine_add_contact(&mut self, id: CabId, pt: Vec3, force_a: Vec3, force_b: Vec3) -> i32 {
        let Some(cab) = self.get_mut(id) else {
            return 0;
        };
        let n = cab.engine.contact_count_10176;
        if !(0..MAX_BODY_CONTACTS as i32).contains(&n) {
            return 0;
        }
        let idx = n as usize;
        cab.engine.contact_forces_a_10244[idx] = force_a;
        cab.engine.contact_forces_b_10304[idx] = force_b;
        cab.engine.contact_pts_10184[idx] = pt;
        cab.engine.contact_count_10176 = n + 1;
        n
    }

    /// Appends one push torque slot (`Engine_AddPush`, `vehicle_physics.cpp:229`).
    pub fn engine_add_push(&mut self, id: CabId, a: Vec3, b: Vec3) -> i32 {
        let Some(cab) = self.get_mut(id) else {
            return 0;
        };
        let n = cab.engine.push_count_10180;
        if !(0..MAX_BODY_PUSHES as i32).contains(&n) {
            return 0;
        }
        let idx = n as usize;
        cab.engine.push_a_10364[idx] = a;
        cab.engine.push_b_10424[idx] = b;
        cab.engine.push_count_10180 = n + 1;
        n
    }

    /// Sets hitch load mode `1` and applies `load` (`Engine_4eead0`, `vehicle_physics.cpp:240`).
    pub fn engine_set_load_mode<H: SceneHost>(
        &mut self,
        id: CabId,
        load: f32,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        if let Some(cab) = self.get_mut(id) {
            cab.engine.hitch_mode_10104 = 1;
        }
        self.set_load(id, load, catalog, host);
    }

    /// Clears hitch/load mode (`Engine_4eec20`, `vehicle_physics.cpp:245`).
    pub fn engine_clear_mode<H: SceneHost>(
        &mut self,
        id: CabId,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        let Some(mode) = self.get_mut(id).map(|cab| {
            let m = cab.engine.hitch_mode_10104;
            cab.engine.fixed_load_10120 = 0.0;
            m
        }) else {
            return;
        };
        if mode == 1 {
            self.set_load(id, 0.0, catalog, host);
        } else if mode == 2 || mode == 4 {
            if mode == 2 {
                self.update_hitch(id, catalog, 1);
            }
            if let Some(cab) = self.get_mut(id) {
                cab.engine.brake_key_10006 = 1;
                cab.engine.pedal_brake_10000 = 1.0;
            }
        }
        if let Some(cab) = self.get_mut(id) {
            cab.engine.hitch_mode_10104 = 0;
            cab.engine.inv_frame_10128 = Mat3x4::IDENTITY;
        }
    }

    /// Marks trailer attachment mode `2` and increments wheel count by 1 (`Car_CountType`, `vehicle_physics.cpp:639`).
    pub fn count_type<H: SceneHost>(&mut self, id: CabId, catalog: &CarCatalog, host: &mut H) {
        let Some(car_type) = self.get(id).map(|c| c.pose.car_type_2252) else {
            return;
        };
        let base_wheels = car_type_record(catalog, car_type).map_or(0, |r| r.wheel_count_2144);
        let n = base_wheels + 1;
        if let Some(cab) = self.get_mut(id) {
            cab.engine.hitch_mode_10104 = 2;
            cab.wheels.wheel_count_3540 = n;
            cab.snap.wheel_count_copy_13120 = n;
        }
        if n >= 8 {
            host.on_fatal(&format!(
                "Car_CountType: too many wheels ({base_wheels} + 1 >= 8)"
            ));
        }
        self.update_hitch(id, catalog, 0);
    }

    /// Steps one random wear slot by `kind` (`Car_RandomStep`, `vehicle_physics.cpp:882`).
    pub fn random_step<H: SceneHost>(&mut self, id: CabId, kind: i32, host: &mut H) -> i32 {
        let Some(cab) = self.get_mut(id) else {
            return 0;
        };
        let (slot, last) = match kind {
            0 => ((host.rng_i32().rem_euclid(2) + 3) as usize, 1),
            1 => (0, 0),
            2 => (1, 0),
            3 => {
                let nw = cab.wheels.wheel_count_3540;
                if nw <= 0 {
                    return 0;
                }
                let offset = host.rng_i32().rem_euclid(nw) as usize;
                let idx = 19 + offset;
                if idx >= WEAR_RAMP_COUNT {
                    return 0;
                }
                (idx, 0)
            }
            _ => return 0,
        };
        let r = &cab.wear.wear_ramps[slot];
        if r.level >= r.max_level - last {
            return 2;
        }
        let enabled = cab.engine.wear_enabled_10058 != 0;
        openkor_physics::vehicle_setup::wear_ramp_step(&mut cab.wear.wear_ramps[slot], enabled);
        1
    }

    /// Steps all 4 noise triggers in forward `0..4` order (`Items_StepAll` + `Trigger_Check`).
    pub fn step_noise_triggers<H: SceneHost>(&mut self, id: CabId, host: &mut H) {
        let now = host.game_time() as f32;
        for idx in 0..NOISE_TRIGGER_COUNT {
            let Some((due, kind, mean)) = self.get(id).map(|cab| {
                let tr = cab.wear.triggers[idx];
                (
                    !tr.done && !lt_or_unordered(now, tr.next_time),
                    tr.kind,
                    tr.mean_interval,
                )
            }) else {
                return;
            };
            if !due {
                continue;
            }
            let r = self.random_step(id, kind, host);
            if r != 0 {
                let t = host.game_time() as f32;
                let mut sample =
                    veh_gaussian_noise(mean, (f64::from(mean) * 0.1) as f32, &mut || {
                        host.rng_i32()
                    });
                let bound = f64::from(mean) * 2.0;
                if sample > bound {
                    sample = bound - (sample - bound);
                }
                if let Some(cab) = self.get_mut(id) {
                    cab.wear.triggers[idx].last_time = t;
                    cab.wear.triggers[idx].next_time = (sample + f64::from(t)) as f32;
                    if r == 1 {
                        cab.snap.random_step_flag_15496 = 1;
                    }
                }
            } else if let Some(cab) = self.get_mut(id) {
                cab.wear.triggers[idx].done = true;
            }
        }
    }
}
