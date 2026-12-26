use crate::cab::{AXIS_Y, CabFleet};
use crate::catalog::CarCatalog;
use crate::copter::CopterManager;
use crate::fleet::MoverFleet;
use crate::host::{SceneHost, SceneQueryHit, SceneQueryKind};
use crate::ids::{CabId, MoverId, TruckCarId};
use crate::moving_bodies::body_level_step;
use crate::player_view::VehicleHost;
use crate::truck_world::{HistoryRegistry, StartupRuntime, WeatherRuntime};
use crate::{arr3, v3};
use openkor_ai::host::AiHost;
use openkor_ai::ids::PlayerId;
use openkor_ai::world::AiWorld;
use openkor_math::Vec3;
use openkor_physics::vehicle_physics::MAX_WHEELS;
use openkor_physics::vehicle_state::{
    car_control_sum4, car_control_sum9, car_wheel_loads, car_wheel_sum,
};

use super::registry::VehicleFleet;
use super::types::{VEHICLE_HISTORY_LEN, VehicleKind, car_type_record};

impl VehicleFleet {
    // --- CargoHold vcalls (`Car_Get9596`/`Set9596`, `Car_5565d0`, `HoldValue`/`Load`/`Value2`,
    //     `LoadCargo`/`UnloadCargo`/`TakeCargo`, scaled `41..44`, tractor `Car_PullCab`) ---

    /// Retail `Car_Get9596` (`vehicle.cpp:1671`, vcall 46) & tractor `Car_Trailer184` (`1736`):
    /// bit-casts `CargoHoldState::flag_40` to `f32` (`0.0` for unhitched tractor).
    #[must_use]
    pub fn car_get_9596(&self, id: TruckCarId) -> f64 {
        let Some(v) = self.get(id) else {
            return 0.0;
        };
        if v.kind == VehicleKind::Tractor {
            return v.hitch_partner.map_or(0.0, |tid| self.car_get_9596(tid));
        }
        f64::from(f32::from_bits(v.cargo_hold.state.flag_40 as u32))
    }

    /// Retail `Car_Set9596` (`vehicle.cpp:1673`, vcall 47 — NOT overridden on `Tractor`):
    /// stores raw `f32` bit pattern into `CargoHoldState::flag_40`.
    pub fn car_set_9596(&mut self, id: TruckCarId, bits: u32) {
        if let Some(v) = self.get_mut(id) {
            v.cargo_hold.state.flag_40 = bits as i32;
        }
    }

    /// Retail `Car_5565d0` (vcall 34) / tractor `Car_Trailer136`: `0.0` unhitched tractor, `-1.0` no hold.
    #[must_use]
    pub fn car_5565d0(&self, id: TruckCarId) -> f64 {
        let Some(v) = self.get(id) else {
            return 0.0;
        };
        if v.kind == VehicleKind::Tractor {
            return v.hitch_partner.map_or(0.0, |tid| self.car_5565d0(tid));
        }
        if v.cargo_hold.active_44 != 0 {
            f64::from(v.cargo_hold.state.cap2_16)
        } else {
            -1.0
        }
    }

    /// Retail `Car_HoldValue` (vcall 35) / tractor `Car_Trailer140`.
    #[must_use]
    pub fn car_hold_value(&self, id: TruckCarId) -> f64 {
        let Some(v) = self.get(id) else {
            return 0.0;
        };
        if v.kind == VehicleKind::Tractor {
            return v.hitch_partner.map_or(0.0, |tid| self.car_hold_value(tid));
        }
        if v.cargo_hold.active_44 != 0 {
            f64::from(v.cargo_hold.state.cap1_20)
        } else {
            -1.0
        }
    }

    /// Retail `Car_HoldLoad` (vcall 36) / tractor `Car_Trailer144`.
    #[must_use]
    pub fn car_hold_load(&self, id: TruckCarId) -> f64 {
        let Some(v) = self.get(id) else {
            return 0.0;
        };
        if v.kind == VehicleKind::Tractor {
            return v.hitch_partner.map_or(0.0, |tid| self.car_hold_load(tid));
        }
        if v.cargo_hold.active_44 != 0 {
            f64::from(v.cargo_hold.state.level2_24)
        } else {
            0.0
        }
    }

    /// Retail `Car_HoldValue2` (vcall 37) / tractor `Car_Trailer148`.
    #[must_use]
    pub fn car_hold_value2(&self, id: TruckCarId) -> f64 {
        let Some(v) = self.get(id) else {
            return 0.0;
        };
        if v.kind == VehicleKind::Tractor {
            return v.hitch_partner.map_or(0.0, |tid| self.car_hold_value2(tid));
        }
        if v.cargo_hold.active_44 != 0 {
            f64::from(v.cargo_hold.state.level1_36)
        } else {
            0.0
        }
    }

    /// Retail slot 41: standard `Thunk556540 -> Car_HoldLoad`, tractor `Car_Trailer144x2 -> 2.0 * trailer.car_hold_load()` (`vcall 36`).
    #[must_use]
    pub fn car_hold_load_slot41(&self, id: TruckCarId) -> f64 {
        let Some(v) = self.get(id) else {
            return 0.0;
        };
        if v.kind == VehicleKind::Tractor {
            return v.hitch_partner.map_or(0.0, |tid| {
                let x = self.car_hold_load(tid);
                x + x
            });
        }
        self.car_hold_load(id)
    }

    /// Retail `Car_PullCab` (`vehicle.cpp:1934`): copies trailer saddle load onto tractor cab.
    pub fn car_pull_cab<H: SceneHost>(
        &self,
        tractor_id: TruckCarId,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        let Some((tractor_cab, trailer_id)) = self
            .get(tractor_id)
            .and_then(|v| Some((v.cab?, v.hitch_partner?)))
        else {
            return;
        };
        let Some(trailer_cab) = self.get(trailer_id).and_then(|t| t.cab) else {
            return;
        };
        let load =
            cabs.trailer_saddle_load(trailer_cab, Vec3::new(0.0, 0.0, -1.0), catalog, host) as f32;
        cabs.set_load(tractor_cab, load, catalog, host);
    }

    /// Retail `Veh184_ApplyLoad` (`vehicle.cpp:2601`).
    fn apply_cargo_load<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let Some((pos, m)) = self.get(id).map(|v| {
            let st = v.cargo_hold.state;
            let p = v.cargo_hold.pos_0;
            let m = st.buf2_32 + v.cargo_hold.param_a_48 + st.level2_24;
            let k1 = f64::from(st.buf2_32) + f64::from(st.level2_24);
            let k2 = f64::from(v.cargo_hold.param_a_48);
            let ax = (f64::from(p.x) * k1) as f32;
            let ay = (f64::from(p.y) * k1) as f32;
            let az = k1 * f64::from(p.z);
            let bx = (f64::from(p.x) * k2) as f32;
            let by = (f64::from(p.y) * k2) as f32;
            let bz = k2 * f64::from(p.z);
            let sx = (f64::from(bx) + f64::from(ax)) as f32;
            let sy = (f64::from(ay) + f64::from(by)) as f32;
            let sz = az + bz;
            let c = if m != 0.0 {
                Vec3::new(
                    (f64::from(sx) / f64::from(m)) as f32,
                    (f64::from(sy) / f64::from(m)) as f32,
                    (sz / f64::from(m)) as f32,
                )
            } else {
                Vec3::ZERO
            };
            (c, m)
        }) else {
            return;
        };
        self.car_add_mass(id, m, pos, fleet, cabs, catalog, startup, host);
    }

    /// Retail `Car_ApplyZero` (vcall 33) & tractor `Car_55e720` (clears trailer first, then tractor).
    pub fn car_apply_zero<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let (is_tractor, trailer) = match self.get(id) {
            Some(v) => (v.kind == VehicleKind::Tractor, v.hitch_partner),
            None => return,
        };
        if is_tractor && let Some(tid) = trailer {
            self.car_apply_zero(tid, fleet, cabs, catalog, startup, host);
        }
        let active = self.get(id).is_some_and(|v| v.cargo_hold.active_44 != 0);
        if active {
            if let Some(v) = self.get_mut(id) {
                v.cargo_hold.stop();
            }
            self.car_add_mass(id, 0.0, Vec3::ZERO, fleet, cabs, catalog, startup, host);
        }
    }

    /// Retail `Car_556150` (vcall 32) & tractor `Car_55e5f0`.
    #[allow(clippy::too_many_arguments)]
    pub fn car_start_cargo_hold<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        a: f32,
        b: f32,
        c: f32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let (is_tractor, trailer) = match self.get(id) {
            Some(v) => (v.kind == VehicleKind::Tractor, v.hitch_partner),
            None => return,
        };
        self.car_apply_zero(id, fleet, cabs, catalog, startup, host);
        if is_tractor {
            if let Some(tid) = trailer {
                self.car_start_cargo_hold(tid, a, b, c, fleet, cabs, catalog, startup, host);
                self.car_pull_cab(id, cabs, catalog, host);
            }
            return;
        }
        let (param_a, pos) = {
            let Some(v) = self.get_mut(id) else {
                return;
            };
            v.cargo_hold.start(a, b, c);
            (v.cargo_hold.param_a_48, v.cargo_hold.pos_0)
        };
        self.car_add_mass(id, param_a, pos, fleet, cabs, catalog, startup, host);
    }

    /// Retail `Car_ApplyTypeVec` (vcall 31) & tractor `Car_55e690`.
    pub fn car_apply_type_vec<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let Some((is_tractor, trailer, car_type)) = self
            .get(id)
            .map(|v| (v.kind == VehicleKind::Tractor, v.hitch_partner, v.car_type))
        else {
            return;
        };
        if is_tractor {
            self.car_apply_zero(id, fleet, cabs, catalog, startup, host);
            if let Some(tid) = trailer {
                self.car_apply_type_vec(tid, fleet, cabs, catalog, startup, host);
                self.car_pull_cab(id, cabs, catalog, host);
            }
            return;
        }
        let Some(rec) = car_type_record(catalog, car_type) else {
            return;
        };
        // `CarTypes` offsets +104/+108/+112 relative to `0x697914` = `+276/+280/+284` in 2416-byte record:
        // `cargo_mass_276`, `capacity`, `price_per_cap`.
        self.car_start_cargo_hold(
            id,
            rec.cargo_mass_276,
            rec.capacity,
            rec.price_per_cap,
            fleet,
            cabs,
            catalog,
            startup,
            host,
        );
    }

    /// Retail `Car_LoadCargo` (vcall 38) & tractor `Car_55e7c0`.
    #[allow(clippy::too_many_arguments)]
    pub fn car_load_cargo<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        a1: &mut f32,
        a2: &mut f32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> i32 {
        let Some((is_tractor, trailer)) = self
            .get(id)
            .map(|v| (v.kind == VehicleKind::Tractor, v.hitch_partner))
        else {
            return 0;
        };
        if is_tractor {
            let Some(tid) = trailer else {
                return 0;
            };
            let r = self.car_load_cargo(tid, a1, a2, fleet, cabs, catalog, startup, host);
            self.car_pull_cab(id, cabs, catalog, host);
            return r;
        }
        let r = {
            let Some(v) = self.get_mut(id) else {
                return -2;
            };
            if v.cargo_hold.active_44 == 0 {
                return -2;
            }
            v.cargo_hold.limit_share(a1, a2)
        };
        self.apply_cargo_load(id, fleet, cabs, catalog, startup, host);
        r
    }

    /// Retail `Car_UnloadCargo` (vcall 39) & tractor `Car_55e870`.
    #[allow(clippy::too_many_arguments)]
    pub fn car_unload_cargo<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        a1: &mut f32,
        a2: &mut f32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> i32 {
        let Some((is_tractor, trailer)) = self
            .get(id)
            .map(|v| (v.kind == VehicleKind::Tractor, v.hitch_partner))
        else {
            return 0;
        };
        if is_tractor {
            let Some(tid) = trailer else {
                return 0;
            };
            let r = self.car_unload_cargo(tid, a1, a2, fleet, cabs, catalog, startup, host);
            self.car_pull_cab(id, cabs, catalog, host);
            return r;
        }
        let r = {
            let Some(v) = self.get_mut(id) else {
                return -2;
            };
            if v.cargo_hold.active_44 == 0 {
                return -2;
            }
            v.cargo_hold.tanks_fill(a1, a2)
        };
        self.apply_cargo_load(id, fleet, cabs, catalog, startup, host);
        r
    }

    /// Retail `Car_TakeCargo` (vcall 40) & tractor `Car_55e920`.
    #[allow(clippy::too_many_arguments)]
    pub fn car_take_cargo<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        t: f32,
        a2: &mut f32,
        a3: &mut f32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        let Some((is_tractor, trailer)) = self
            .get(id)
            .map(|v| (v.kind == VehicleKind::Tractor, v.hitch_partner))
        else {
            return;
        };
        if is_tractor {
            if let Some(tid) = trailer {
                self.car_take_cargo(tid, t, a2, a3, fleet, cabs, catalog, startup, host);
                self.car_pull_cab(id, cabs, catalog, host);
            }
            return;
        }
        let ok = {
            let Some(v) = self.get_mut(id) else {
                return;
            };
            if v.cargo_hold.active_44 == 0 {
                false
            } else {
                v.cargo_hold.take(t, a2, a3);
                true
            }
        };
        if ok {
            self.apply_cargo_load(id, fleet, cabs, catalog, startup, host);
        }
    }

    /// Retail scaled slot 42 (`Car_Scaled152` on tractor: `*p *= 0.5`, call slot 38, `*p = v + v`).
    #[allow(clippy::too_many_arguments)]
    pub fn car_load_cargo_slot42<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        a1: &mut f32,
        p: &mut f32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> i32 {
        if self.get(id).is_some_and(|v| v.kind == VehicleKind::Tractor) {
            let mut v = (f64::from(*p) * 0.5) as f32;
            let r = self.car_load_cargo(id, a1, &mut v, fleet, cabs, catalog, startup, host);
            *p = (f64::from(v) + f64::from(v)) as f32;
            r
        } else {
            self.car_load_cargo(id, a1, p, fleet, cabs, catalog, startup, host)
        }
    }

    /// Retail scaled slot 43 (`Car_Scaled156` on tractor).
    #[allow(clippy::too_many_arguments)]
    pub fn car_unload_cargo_slot43<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        a1: &mut f32,
        p: &mut f32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) -> i32 {
        if self.get(id).is_some_and(|v| v.kind == VehicleKind::Tractor) {
            let mut v = (f64::from(*p) * 0.5) as f32;
            let r = self.car_unload_cargo(id, a1, &mut v, fleet, cabs, catalog, startup, host);
            *p = (f64::from(v) + f64::from(v)) as f32;
            r
        } else {
            self.car_unload_cargo(id, a1, p, fleet, cabs, catalog, startup, host)
        }
    }

    /// Retail scaled slot 44 (`Car_Scaled160` on tractor).
    #[allow(clippy::too_many_arguments)]
    pub fn car_take_cargo_slot44<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        t: f32,
        a2: &mut f32,
        p: &mut f32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        if self.get(id).is_some_and(|v| v.kind == VehicleKind::Tractor) {
            let mut v = (f64::from(*p) * 0.5) as f32;
            self.car_take_cargo(id, t, a2, &mut v, fleet, cabs, catalog, startup, host);
            *p = (f64::from(v) + f64::from(v)) as f32;
        } else {
            self.car_take_cargo(id, t, a2, p, fleet, cabs, catalog, startup, host);
        }
    }

    // --- `.pl1` Setup Restore (`Car_ApplySetup`) ---

    /// Retail `Car_ApplySetup` (`vehicle.cpp:1384-1399`):
    /// restores 9 `DamageProgress` parts, 4 car ramps, `car_set_9596(vals[13].to_bits())`,
    /// and (when cab present) 35 cab settings via `CabFleet::write_settings_35`.
    /// Returns `14` if no cab, else `49`.
    pub fn car_apply_setup(
        &mut self,
        id: TruckCarId,
        vals: &[f32; 49],
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
    ) -> usize {
        let Some((body_id, cab_id)) = self.get(id).map(|v| (v.body, v.cab)) else {
            return 0;
        };
        if let Some(body) = fleet.get_mut(body_id) {
            for (k, slot) in body.damage_slots.iter_mut().take(9).enumerate() {
                slot.progress.set_part(vals[k]);
            }
        }
        if let Some(v) = self.get_mut(id) {
            for k in 0..4 {
                v.ramps_21152[k].set_position(vals[9 + k]);
            }
        }
        self.car_set_9596(id, vals[13].to_bits());
        let Some(cid) = cab_id else {
            return 14;
        };
        let mut s35 = [0.0_f32; 35];
        s35.copy_from_slice(&vals[14..49]);
        cabs.write_settings_35(cid, &s35) + 14
    }

    // --- ServiceScreen 7-Button (`0..=6`) Queries & Repairs (`k_ssRefill` / `k_sbRefill`) ---

    fn service_query_single(
        &self,
        id: TruckCarId,
        button: usize,
        fleet: &MoverFleet,
        cabs: &CabFleet,
        catalog: &CarCatalog,
    ) -> f64 {
        let Some(v) = self.get(id) else {
            return 0.0;
        };
        let wheel_n = car_type_record(catalog, v.car_type)
            .map_or(v.driven_wheels_10428, |r| r.wheel_count_2144)
            .clamp(0, MAX_WHEELS as i32) as usize;
        match button {
            // 0: vcall 14 `Car_Level1` (|wear_ramps[0].frac| * weights[9])
            0 => v.cab.and_then(|c| cabs.get(c)).map_or(0.0, |cab| {
                f64::from(cab.wear.wear_ramps[0].frac).abs() * f64::from(v.weights_10432[9])
            }),
            // 1: vcall 10 `Car_Level3` (|wear_ramps[2].frac| * weights[11])
            1 => v.cab.and_then(|c| cabs.get(c)).map_or(0.0, |cab| {
                f64::from(cab.wear.wear_ramps[2].frac).abs() * f64::from(v.weights_10432[11])
            }),
            // 2: vcall 13 `Car_Level2` (|wear_ramps[1].frac| * weights[10])
            2 => v.cab.and_then(|c| cabs.get(c)).map_or(0.0, |cab| {
                f64::from(cab.wear.wear_ramps[1].frac).abs() * f64::from(v.weights_10432[10])
            }),
            // 3: vcall 12 `Car_WheelLoads` (wear_ramps[11..19] & [19..27], weights[20..28] & [28..36])
            3 => {
                if wheel_n == 0 {
                    return 0.0;
                }
                let Some(cab) = v.cab.and_then(|c| cabs.get(c)) else {
                    return 0.0;
                };
                let mut la = [0.0_f32; MAX_WHEELS];
                let mut lb = [0.0_f32; MAX_WHEELS];
                for i in 0..wheel_n {
                    la[i] = cab.wear.wear_ramps[11 + i].frac;
                    lb[i] = cab.wear.wear_ramps[19 + i].frac;
                }
                car_wheel_loads(
                    wheel_n,
                    &la[..wheel_n],
                    &lb[..wheel_n],
                    &v.weights_10432[20..20 + wheel_n],
                    &v.weights_10432[28..28 + wheel_n],
                )
            }
            // 4: vcall 9 `Car_ControlSum4` (damage_slots[0..4], weights[0..4])
            4 => {
                let mut parts = [0.0_f32; 4];
                if let Some(body) = fleet.get(v.body) {
                    for (k, slot) in body.damage_slots.iter().take(4).enumerate() {
                        parts[k] = slot.progress.part;
                    }
                }
                let w = [
                    v.weights_10432[0],
                    v.weights_10432[1],
                    v.weights_10432[2],
                    v.weights_10432[3],
                ];
                car_control_sum4(parts, w)
            }
            // 5: vcall 15 `Car_ControlSum9` (damage_slots[0..9], weights[0..9])
            5 => {
                let mut parts = [0.0_f32; 9];
                if let Some(body) = fleet.get(v.body) {
                    for (k, slot) in body.damage_slots.iter().take(9).enumerate() {
                        parts[k] = slot.progress.part;
                    }
                }
                let mut w = [0.0_f32; 9];
                w.copy_from_slice(&v.weights_10432[0..9]);
                car_control_sum9(parts, w)
            }
            // 6: vcall 11 `Car_WheelSum` (wear_ramps[3..11], weights[12..20])
            6 => {
                if wheel_n == 0 {
                    return 0.0;
                }
                let Some(cab) = v.cab.and_then(|c| cabs.get(c)) else {
                    return 0.0;
                };
                let mut vals = [0.0_f32; MAX_WHEELS];
                for i in 0..wheel_n {
                    vals[i] = cab.wear.wear_ramps[3 + i].frac;
                }
                car_wheel_sum(
                    wheel_n,
                    &vals[..wheel_n],
                    &v.weights_10432[12..12 + wheel_n],
                )
            }
            _ => 0.0,
        }
    }

    /// Retail ServiceScreen query (`game_shell.cpp:7003`, `k_ssRefill[0..=6]`),
    /// preserving `Car_PlusTrailer` (`f32` truncation of tractor value before adding trailer in `f64`).
    #[must_use]
    pub fn service_query(
        &self,
        id: TruckCarId,
        button: usize,
        fleet: &MoverFleet,
        cabs: &CabFleet,
        catalog: &CarCatalog,
    ) -> f64 {
        let Some(v) = self.get(id) else {
            return 0.0;
        };
        let own = self.service_query_single(id, button, fleet, cabs, catalog);
        if v.kind == VehicleKind::Tractor {
            let own_f = own as f32;
            if let Some(tid) = v.hitch_partner {
                return self.service_query_single(tid, button, fleet, cabs, catalog)
                    + f64::from(own_f);
            }
            return f64::from(own_f);
        }
        own
    }

    /// Retail `CarEffect_End` (`vehicle.cpp:2575-2593`). Returns `true` when extinguisher stopped an active fire
    /// (and whether extinguisher ramp ran empty so host can show message 100).
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub fn car_effect_end(&mut self, id: TruckCarId, keep: i32) -> (bool, bool) {
        let now = self
            .get(id)
            .map_or(0.0, |v| v.effect_21568.timer_4 + v.effect_21568.elapsed_8);
        self.car_effect_end_at(id, keep, now)
    }

    /// Retail `CarEffect_End` with explicit `now` timestamp so `stop_time_8` drives the 5 s
    /// extinguishing smoke fade (`state_10176 = 4 -> 0`) instead of snapping off on the next tick.
    #[allow(clippy::neg_cmp_op_on_partial_ord)]
    pub fn car_effect_end_at(&mut self, id: TruckCarId, keep: i32, now: f32) -> (bool, bool) {
        let Some(v) = self.get_mut(id) else {
            return (false, false);
        };
        let st = v.effect_21568.state_10176;
        if st != 1 && st != 2 {
            return (false, false);
        }
        let mut ran_empty = false;
        if keep == 0 {
            if v.ramps_21152[4].range == 0 {
                return (false, false);
            }
            if !(v.ramps_21152[4].value() > 0.0) {
                return (false, false);
            }
            v.ramps_21152[4].down(1.0);
            if !(v.ramps_21152[4].value() > 0.0) {
                ran_empty = true;
            }
        }
        v.effect_21568.stop_time_8 = now;
        v.effect_21568.end(4);
        (true, ran_empty)
    }

    fn service_repair_single(
        &mut self,
        id: TruckCarId,
        button: usize,
        amount: &mut f32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
    ) {
        let Some((body_id, cab_id, car_type, weights, driven)) = self.get(id).map(|v| {
            (
                v.body,
                v.cab,
                v.car_type,
                v.weights_10432,
                v.driven_wheels_10428,
            )
        }) else {
            return;
        };
        let wheel_n = car_type_record(catalog, car_type)
            .map_or(driven, |r| r.wheel_count_2144)
            .clamp(0, MAX_WHEELS as i32) as usize;
        match button {
            // 0: vcall 7 `Car_ResetControls`
            0 => {
                if let Some(cid) = cab_id {
                    cabs.control_move(cid, 0, amount, weights[9]);
                    let st = cabs.get(cid).map_or(0, |c| c.wear.wear_ramps[0].level);
                    if st == 0 || st == 1 {
                        cabs.ramp_from_top(cid, 0, 0.0);
                    } else if st == 2 {
                        cabs.ramp_down(cid, 0, f32::from_bits(0xbf19_999a));
                    }
                }
                if self
                    .get(id)
                    .is_some_and(|v| matches!(v.effect_21568.state_10176, 1 | 2))
                {
                    let _ = self.car_effect_end(id, 1);
                }
                if let Some(part1) = fleet
                    .get(body_id)
                    .and_then(|b| b.damage_slots.get(1))
                    .map(|s| s.progress.part)
                    && let Some(v) = self.get_mut(id)
                {
                    v.effect_21568.burn_scale_28 = (f64::from(part1) + 0.2) as f32;
                }
            }
            // 1: vcall 3 `Car_Set501b90b`
            1 => {
                if let Some(cid) = cab_id {
                    cabs.control_move(cid, 2, amount, weights[11]);
                }
            }
            // 2: vcall 6 `Car_Set501b90a`
            2 => {
                if let Some(cid) = cab_id {
                    cabs.control_move(cid, 1, amount, weights[10]);
                }
            }
            // 3: vcall 5 `Car_PassItems11`
            3 => {
                if let Some(cid) = cab_id {
                    for i in 0..wheel_n {
                        cabs.control_move(cid, 11 + i, amount, weights[20 + i]);
                        cabs.control_move(cid, 19 + i, amount, weights[28 + i]);
                    }
                    cabs.ramp_set_position(cid, 3, 1.0);
                    cabs.ramp_set_position(cid, 4, 1.0);
                }
            }
            // 4: vcall 2 `Car_StepLevels` (parts 1, 0, 3, 2)
            4 => {
                if let Some(body) = fleet.get_mut(body_id) {
                    for idx in [1usize, 0, 3, 2] {
                        if let Some(slot) = body.damage_slots.get_mut(idx) {
                            let _ = body_level_step(&mut slot.progress, amount, weights[idx]);
                        }
                    }
                }
            }
            // 5: vcall 8 `Car_StepAllLevels` (caps per-vehicle budget at 1.0, steps parts 0..9,
            //    preserving remaining budget > 1.0 for a hitched trailer in `service_repair`)
            5 => {
                let start = (*amount).min(1.0);
                let mut veh_amt = start;
                if let Some(body) = fleet.get_mut(body_id) {
                    for (i, slot) in body.damage_slots.iter_mut().take(9).enumerate() {
                        let _ = body_level_step(&mut slot.progress, &mut veh_amt, weights[i]);
                    }
                }
                let consumed = (start - veh_amt).max(0.0);
                *amount = (*amount - consumed).max(0.0);
            }
            // 6: vcall 4 `Car_PassItems3`
            6 => {
                if let Some(cid) = cab_id {
                    for i in 0..wheel_n {
                        cabs.control_move(cid, 3 + i, amount, weights[12 + i]);
                    }
                    cabs.ramp_set_position(cid, 2, 1.0);
                }
            }
            _ => {}
        }
    }

    /// Retail ServiceScreen repair (`game_shell.cpp:7330`, `k_sbRefill[0..=6]`):
    /// threads `amount: &mut f32` through tractor first, then hitched trailer (`Car_ThenTrailer`).
    pub fn service_repair(
        &mut self,
        id: TruckCarId,
        button: usize,
        amount: &mut f32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
    ) {
        self.service_repair_single(id, button, amount, fleet, cabs, catalog);
        if let Some((VehicleKind::Tractor, Some(tid))) =
            self.get(id).map(|v| (v.kind, v.hitch_partner))
        {
            self.service_repair_single(tid, button, amount, fleet, cabs, catalog);
        }
    }

    /// Retail `Car_RampA` (`vehicle.cpp:1704`, vcall 29): sets cab `ramps[2]` to `1.0`.
    pub fn car_ramp_a(&self, id: TruckCarId, cabs: &mut CabFleet) {
        if let Some(cid) = self.get(id).and_then(|v| v.cab) {
            cabs.ramp_set_position(cid, 2, 1.0);
        }
    }

    /// Retail `Car_RampB` (`vehicle.cpp:1710`, vcall 30): sets cab `ramps[3]` to `1.0`.
    pub fn car_ramp_b(&self, id: TruckCarId, cabs: &mut CabFleet) {
        if let Some(cid) = self.get(id).and_then(|v| v.cab) {
            cabs.ramp_set_position(cid, 3, 1.0);
        }
    }

    // --- Top-Level Vehicle Frame Step, History Ring & Query (`CarBody_Step`, `Vehicle_RecordHistory`, `Car_Query`) ---

    /// Retail `Car_Query` (`vehicle.cpp:2686-2716`): falls back to `object_query_shape` when
    /// `!cab || cab.tipped_13124 != 0`; otherwise queries `WheelGroundParts1` or `SlideMove`
    /// without inverse-transforming `point`/`normal` by `rel_mat`.
    pub fn car_query<H: SceneHost>(
        &self,
        id: TruckCarId,
        fleet: &MoverFleet,
        cabs: &CabFleet,
        host: &mut H,
    ) -> Option<SceneQueryHit> {
        let v = self.get(id)?;
        let Some(cab) = v.cab.and_then(|c| cabs.get(c)) else {
            return fleet.object_query_shape(v.body, host);
        };
        if cab.snap.tipped_13124 != 0 {
            return fleet.object_query_shape(v.body, host);
        }
        let body = fleet.get(v.body)?;
        let kind = if cab.engine.parts_query_9992 != 0 {
            SceneQueryKind::WheelGroundParts1
        } else {
            SceneQueryKind::SlideMove
        };
        let mut hit = host.query_scene(
            kind,
            Some(v.body),
            body.item.saved_room,
            v3(body.pos584()),
            v3(body.pos536()),
            body.item.scale_f400,
        )?;
        if kind == SceneQueryKind::SlideMove && (hit.raw_flags & 2) != 0 && hit.hit_node.is_null() {
            hit.hit_node = body.item.saved_room;
            host.on_queue_post_event_mover(v.body, 1);
        }
        Some(hit)
    }

    /// Retail `Car_54ef20` (`vehicle.cpp:501-509`): clears 11 hit slots and runs `item_apply_84_with_hit`,
    /// routing every `step_end` contact impulse directly into `car_hit`.
    #[allow(clippy::too_many_arguments)]
    pub fn car_54ef20<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        flags: u32,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        mut copters: Option<&mut CopterManager>,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) {
        let Some(body_id) = self.get_mut(id).map(|v| {
            for slot in &mut v.hit_slots {
                slot.active = 0;
                slot.point = AXIS_Y;
                slot.strength = 0.0;
            }
            v.body
        }) else {
            return;
        };
        self.sync_dirty_cab_kinematics(fleet, cabs, copters.as_deref_mut(), host);
        self.sync_dirty_cab_poses(fleet, cabs, copters.as_deref_mut(), catalog, startup, host);
        let dt = host.frame_time() as f32;
        let _ = fleet.item_apply_84_with_hit(
            body_id,
            dt,
            flags,
            host,
            &mut |fl, hit_body, pt, imp, h| {
                self.sync_dirty_cab_kinematics(fl, cabs, copters.as_deref_mut(), h);
                self.sync_dirty_cab_poses(fl, cabs, copters.as_deref_mut(), catalog, startup, h);
                let target = if hit_body == body_id {
                    Some(id)
                } else {
                    self.find_by_body(hit_body)
                };
                if let Some(target_car) = target {
                    self.car_hit(target_car, pt, imp, fl, cabs, catalog, ai, ai_host, h);
                } else {
                    fl.scenery_hit(hit_body, arr3(pt), arr3(imp), h);
                }
            },
        );
        self.sync_dirty_cab_kinematics(fleet, cabs, copters.as_deref_mut(), host);
        self.sync_dirty_cab_poses(fleet, cabs, copters, catalog, startup, host);
    }

    /// Flushes deferred `Car_54c8d0` (vcall 35) pose updates emitted by `MoverFleet`
    /// settle/contact paths (`MovingBody_Settle`, `Item_Apply84`, `Body_OntoPlane`),
    /// forwarding `Copter_SetMatrix` for helicopters and `Body_PutDown(cab, 1, room, mat)` /
    /// `Body_PlaceAt(cab, body.room, &body.mat500)` for wheeled vehicles.
    pub fn sync_dirty_cab_poses<H: SceneHost>(
        &self,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        mut copters: Option<&mut CopterManager>,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        for (bid, room, mat, flags_892) in fleet.drain_dirty_vehicle_pos() {
            let Some((cab_opt, copter_opt, in_mode)) = self
                .find_by_body(bid)
                .and_then(|v| self.get(v))
                .map(|v| (v.cab, v.copter, v.in_mode_10924))
            else {
                continue;
            };
            if let Some(cid) = copter_opt
                && let Some(c) = copters.as_deref_mut().and_then(|cm| cm.get_mut(cid))
            {
                c.set_matrix(room, mat);
            }
            let Some(cid) = cab_opt else {
                continue;
            };
            if in_mode != 1 {
                continue;
            }
            let overlap_shifted = fleet
                .get_mut(bid)
                .is_some_and(|b| std::mem::take(&mut b.overlap_shifted));
            if flags_892 != 0 || overlap_shifted {
                cabs.put_down(cid, 1, room, &mat, catalog, startup, host);
            } else if cabs.get(cid).is_some_and(|c| c.snap.tipped_13124 != 0)
                && let Some((b_room, b_mat)) = fleet.get(bid).map(|b| (b.item.room, b.item.mat500))
            {
                cabs.place_at(cid, b_room, &b_mat);
            }
        }
    }

    /// Flushes deferred `Car_NamePart` (vcall 36) / `Car_Set54c9d0` (vcall 37) updates
    /// emitted by `MoverFleet` physics (`Bodies_Impulse`, `Box_ReceiveHit`, `MovingItem_Step`).
    pub fn sync_dirty_cab_kinematics<H: SceneHost>(
        &self,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        mut copters: Option<&mut CopterManager>,
        host: &mut H,
    ) {
        for bid in fleet.drain_dirty_vehicle_vel() {
            let Some((cab_opt, copter_opt)) = self
                .find_by_body(bid)
                .and_then(|v| self.get(v))
                .map(|v| (v.cab, v.copter))
            else {
                continue;
            };
            if let Some(vel) = fleet.get(bid).map(|b| v3(b.item.vel)) {
                if let Some(cid) = cab_opt {
                    cabs.set_position(cid, vel, host);
                }
                if let Some(cid) = copter_opt
                    && let Some(c) = copters.as_deref_mut().and_then(|cm| cm.get_mut(cid))
                {
                    c.vel = vel;
                }
            }
        }
        for bid in fleet.drain_dirty_vehicle_spin() {
            let Some((cab_opt, copter_opt)) = self
                .find_by_body(bid)
                .and_then(|v| self.get(v))
                .map(|v| (v.cab, v.copter))
            else {
                continue;
            };
            if let Some((wspin, lspin)) = fleet
                .get(bid)
                .map(|b| (v3(b.item.world_spin), v3(b.item.local_spin)))
            {
                if let Some(cid) = cab_opt {
                    cabs.set_velocity(cid, wspin);
                }
                if let Some(cid) = copter_opt
                    && let Some(c) = copters.as_deref_mut().and_then(|cm| cm.get_mut(cid))
                {
                    c.ang_vel = lspin;
                }
            }
        }
    }

    /// Retail `Car_ApplyFound` (`vehicle.cpp:1530-1537`): `car_step` -> `car_54ef20` -> `car_after_physics`.
    #[allow(clippy::too_many_arguments)]
    pub fn car_apply_found<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        mut copters: Option<&mut CopterManager>,
        catalog: &CarCatalog,
        startup: &StartupRuntime,
        weather: &WeatherRuntime,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) {
        let (ok, flags) = self.car_step(id, fleet, cabs, catalog, ai, ai_host, host);
        if ok {
            self.car_54ef20(
                id,
                flags,
                fleet,
                cabs,
                copters.as_deref_mut(),
                catalog,
                startup,
                ai,
                ai_host,
                host,
            );
            self.car_after_physics(id, fleet, cabs, copters, weather, ai, ai_host, host);
        }
    }

    /// Retail `Vehicle_RecordHistory` (`vehicle.cpp:3560-3613`):
    /// records a sample every `hist_interval_10928` seconds into the 50-slot ring and updates
    /// `(reset_mat_20212, reset_room_20260)` after 5 consecutive stable mode-1 samples (or immediately in modes 2/5).
    pub fn vehicle_record_history<H: SceneHost>(
        &mut self,
        id: TruckCarId,
        fleet: &MoverFleet,
        cabs: &CabFleet,
        host: &mut H,
    ) {
        let now64 = host.game_time();
        let Some((interval, last_t, body_id, cab_id, in_mode, driven_wheels)) =
            self.get(id).map(|v| {
                (
                    v.hist_interval_10928,
                    v.hist_last_time_10932,
                    v.body,
                    v.cab,
                    v.in_mode_10924,
                    v.driven_wheels_10428,
                )
            })
        else {
            return;
        };
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if !(now64 - f64::from(last_t) > f64::from(interval)) {
            return;
        }
        let Some(body) = fleet.get(body_id) else {
            return;
        };
        let room = body.item.room;
        let room_name = host.node_name(room).unwrap_or_default();
        let t = now64 as f32;
        let mat500 = body.item.mat500;
        let vel = body.item.vel;
        let spin = body.item.local_spin;
        let fwd_spd = (f64::from(body.item.mat596.m[7]) * f64::from(vel[2])
            + f64::from(vel[1]) * f64::from(body.item.mat596.m[4])
            + f64::from(body.item.mat596.m[1]) * f64::from(vel[0])) as f32;
        let cab_normal = cab_id
            .and_then(|c| cabs.get(c))
            .map_or(Vec3::ZERO, |cab| cab.snap.saved_ground_normal_11072);

        let Some(v) = self.get_mut(id) else {
            return;
        };
        let idx = (v.history_ring.head_10936 + 1) % VEHICLE_HISTORY_LEN;
        v.hist_last_time_10932 = t;
        v.history_ring.head_10936 = idx;
        if let Some(entry) = v.history_ring.entries.get_mut(idx) {
            entry.a = body.item.object_id.raw();
            entry.b = t.to_bits() as i32;
            entry.d = fwd_spd.to_bits() as i32;
            entry.c = in_mode;
            entry.m1 = mat500;
            entry.m2 = v.sync.mat_20640;
            entry.v1 = v3(vel);
            entry.v2 = v3(spin);
            entry.v3 = cab_normal;
            entry.trail_room = room;
            entry.room_name = room_name.clone();
        }
        match in_mode {
            1 => {
                for k in (1..5).rev() {
                    v.hist_stable_flags_20192[k] = v.hist_stable_flags_20192[k - 1];
                }
                v.hist_stable_flags_20192[0] = 0;
                let Some(cab) = cab_id.and_then(|c| cabs.get(c)) else {
                    return;
                };
                if cab.snap.tipped_13124 != 0 {
                    return;
                }
                let mut ok = true;
                let cnt = driven_wheels.clamp(0, MAX_WHEELS as i32) as usize;
                for wheel in cab.wheels.saved_wheels.iter().take(cnt) {
                    if wheel.touching == 0 {
                        ok = false;
                    }
                }
                if ok && cab.snap.saved_any_airborne_13416 == 0 {
                    v.hist_stable_flags_20192[0] = 1;
                }
                if v.hist_stable_flags_20192.contains(&0) {
                    return;
                }
                let back5 = (idx + VEHICLE_HISTORY_LEN - 5) % VEHICLE_HISTORY_LEN;
                if let Some(e) = v.history_ring.entries.get(back5).cloned() {
                    v.reset_mat_20212 = e.m1;
                    v.reset_room_20260 = e.room_name;
                }
            }
            2 | 5 => {
                v.hist_stable_flags_20192 = [0; 5];
                v.reset_mat_20212 = mat500;
                v.reset_room_20260 = room_name;
            }
            _ => {
                v.hist_stable_flags_20192 = [0; 5];
            }
        }
    }

    /// Retail `CarBody_Step` (`vehicle.cpp:3942-3979`).
    ///
    /// Applies pending first-pass race-gate law bonuses directly to `ai`, and returns
    /// `need_lamp_shadows: bool` so the C++ host invokes `Car_LampShadows` AFTER returning
    /// from Rust with zero re-entrancy.
    #[allow(clippy::too_many_arguments)]
    pub fn car_body_step<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        player_car: Option<TruckCarId>,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        copters: Option<&mut CopterManager>,
        catalog: &CarCatalog,
        weather: &WeatherRuntime,
        histories: &mut HistoryRegistry,
        startup: &StartupRuntime,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> bool {
        let Some((not_towed, body_id, cab_id, player_opt)) = self
            .get(id)
            .map(|v| (v.not_towed_20936, v.body, v.cab, v.player))
        else {
            return false;
        };
        if not_towed == 0 {
            return false;
        }
        let frame_dt = host.frame_time() as f32;
        if self.car_can_sleep(id, fleet, cabs, frame_dt) {
            self.car_body_step_sleep(
                id, body_id, cab_id, fleet, cabs, catalog, histories, startup, host,
            );
        } else {
            self.car_apply_found(
                id, fleet, cabs, copters, catalog, startup, weather, ai, ai_host, host,
            );
            self.car_body_step_post_awake(
                id, player_car, body_id, cab_id, player_opt, fleet, cabs, ai,
            );
        }
        let need_lamp_shadows = self.take_lamp_shadow_dirty(id);
        self.vehicle_record_history(id, fleet, cabs, host);
        need_lamp_shadows
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn car_body_step_sleep<H: VehicleHost>(
        &self,
        _id: TruckCarId,
        body_id: MoverId,
        cab_id: Option<CabId>,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        histories: &mut HistoryRegistry,
        startup: &StartupRuntime,
        host: &mut H,
    ) {
        const SLEEP_LEADER_DIST_SQ: f64 = f64::from_bits(0x40c3_8800_0000_0000);
        if let Some(b) = fleet.get_mut(body_id) {
            b.is_at_rest = true;
        }
        if let Some(cid) = cab_id {
            if let Some(cab) = cabs.get_mut(cid) {
                cab.engine.pending_skip_10112 = 1;
            }
            cabs.take_mode(cid, catalog, histories, startup, host);
        }
        let nb0 = fleet.get(body_id).and_then(|b| b.item.contact_slots[0]);
        if let Some(o_id) = nb0
            && fleet.get(body_id).is_some_and(|b| b.move_mode != 3)
            && let (Some(b), Some(mo)) = (fleet.get(body_id), fleet.get(o_id))
        {
            let x = mo.item.saved_mat_3336.m[9] - b.item.mat500.m[9];
            let y = mo.item.saved_mat_3336.m[10] - b.item.mat500.m[10];
            let z = f64::from(mo.item.saved_mat_3336.m[11]) - f64::from(b.item.mat500.m[11]);
            let d2 = f64::from(x) * f64::from(x) + f64::from(y) * f64::from(y) + z * z;
            if d2 < SLEEP_LEADER_DIST_SQ
                && fleet.find_overlap(body_id).is_none()
                && let Some(bm) = fleet.get_mut(body_id)
            {
                bm.move_mode = 3;
            }
        }
        fleet.item_rest(body_id, host);
    }

    /// Drains queued race-gate time bonuses for the active player vehicle (`Gate_Passed`).
    pub(crate) fn drain_gate_bonus_hits(
        &self,
        id: TruckCarId,
        player_car: Option<TruckCarId>,
        fleet: &mut MoverFleet,
        ai: &mut AiWorld,
    ) {
        const GATE_LAW_BONUS_64FF10: f64 = f64::from_bits(0x40b8_3800_0000_0000);
        let Some((body_id, player_opt)) = self.get(id).map(|v| (v.body, v.player)) else {
            return;
        };
        if let Some(b) = fleet.get_mut(body_id) {
            let hits = std::mem::take(&mut b.item.gate_bonus_hits);
            if hits > 0
                && Some(id) == player_car
                && b.item.body_type_392 == 2
                && b.scenery.slot_3568 == 2
                && let Some(pl) = player_opt
            {
                let mut law = ai.player_law(pl);
                law.cglt0.d0 += GATE_LAW_BONUS_64FF10 * f64::from(hits);
                law.cglt0.i8 |= 32;
                ai.player_set_law(pl, law);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn car_body_step_post_awake(
        &mut self,
        id: TruckCarId,
        player_car: Option<TruckCarId>,
        body_id: MoverId,
        cab_id: Option<CabId>,
        _player_opt: Option<PlayerId>,
        fleet: &mut MoverFleet,
        cabs: &CabFleet,
        ai: &mut AiWorld,
    ) {
        self.drain_gate_bonus_hits(id, player_car, fleet, ai);
        if let Some(cid) = cab_id
            && let Some(cab) = cabs.get(cid)
            && let Some(body) = fleet.get(body_id)
            && let Some(v) = self.get_mut(id)
        {
            v.sleep_cache.throttle_20528 = cab.engine.manual_throttle_9996;
            v.sleep_cache.steer_20532 = cab.engine.cruise_target_10012;
            v.sleep_cache.brake_20536 = cab.engine.pedal_brake_10000;
            v.sleep_cache.gear_20540 = i32::from(cab.engine.manual_gas_10004);
            v.sleep_cache.flag_20544 = i32::from(cab.engine.brake_key_10006);
            v.sleep_cache.sync_pos_20548 = [
                v.sync.mat_20640.m[9],
                v.sync.mat_20640.m[10],
                v.sync.mat_20640.m[11],
            ];
            v.sleep_cache.pos_20560 = body.pos536();
            v.sleep_cache.vel_20572 = body.item.vel;
            v.sleep_cache.spin_20584 = body.item.local_spin;
        }
    }

    /// Retail `Car_55edf0` (`vehicle.cpp:1679`): sets trailer brake hold (`brake_key_10006=1, pedal_brake_10000=1.0`) then `car_body_step`.
    #[allow(clippy::too_many_arguments)]
    pub fn car_55edf0<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        player_car: Option<TruckCarId>,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        copters: Option<&mut CopterManager>,
        catalog: &CarCatalog,
        weather: &WeatherRuntime,
        histories: &mut HistoryRegistry,
        startup: &StartupRuntime,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> bool {
        if let Some(cid) = self.get(id).and_then(|v| v.cab)
            && let Some(cab) = cabs.get_mut(cid)
        {
            cab.engine.brake_key_10006 = 1;
            cab.engine.pedal_brake_10000 = 1.0;
        }
        self.car_body_step(
            id, player_car, fleet, cabs, copters, catalog, weather, histories, startup, ai,
            ai_host, host,
        )
    }
}
