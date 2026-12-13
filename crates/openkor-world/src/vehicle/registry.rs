use crate::ai_driver::{AiHitInfo, AiVehicleId, AiVehicleInfo, AiVehicleSync};
use crate::cab::CabFleet;
use crate::catalog::CAR_TYPE_SLOTS;
use crate::fleet::MoverFleet;
use crate::host::SceneHost;
use crate::ids::{CabId, MoverId, TruckCarId};
use crate::lt_or_unordered;
use crate::player_view::VehicleHost;
use openkor_math::Vec3;
use openkor_physics::vehicle_physics::MAX_WHEELS;
use openkor_physics::vehicle_state::{WorkingOrderInput, car_working_order};
use std::collections::BTreeMap;

use super::types::{
    CabDispatchKind, CarModelRuntime, OraclePlayerCarSnapshot, VEHICLE_HIT_SLOTS,
    VehicleBulletKinematics, VehicleDashSnapshot, VehicleDebugRow, VehicleGlobals,
    VehicleHudLightsSnapshot, VehicleKind, VehicleState, VehicleWaterSnapshot, switch3_set,
    weights_sum,
};

#[derive(Debug, Clone)]
struct VehicleSlot {
    generation: u32,
    vehicle: Option<VehicleState>,
}

/// Parameters for spawning a vehicle in [`VehicleFleet::spawn_vehicle`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpawnVehicleParams {
    pub kind: VehicleKind,
    pub cab_dispatch: CabDispatchKind,
    pub body: MoverId,
    pub cab: Option<CabId>,
    pub car_type: i32,
    pub resource_id: i32,
}

/// Owned deterministic vehicle fleet stored inside [`crate::truck_world::TruckCore`].
#[derive(Debug, Clone)]
pub struct VehicleFleet {
    slots: BTreeMap<u32, VehicleSlot>,
    next_index: u32,
    /// Active vehicles in insertion order; iterated in **reverse** (`active_order.iter().rev()`)
    /// to match `ListItem_FromNode(g_6ef1f8)` / `ListItem_PrevObj`.
    active_order: Vec<TruckCarId>,
    /// 80-slot runtime per-car-type model geometry & switch table (`g_carModels[80]`).
    pub car_models: Vec<CarModelRuntime>,
    pub globals: VehicleGlobals,
    /// Vehicles whose `car_after_physics` ran during the current host step (for post-step `Car_Effects`).
    pending_effects: [Option<TruckCarId>; 2],
}

impl Default for VehicleFleet {
    fn default() -> Self {
        Self::new()
    }
}

impl VehicleFleet {
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: BTreeMap::new(),
            next_index: 0,
            active_order: Vec::new(),
            car_models: vec![CarModelRuntime::default(); CAR_TYPE_SLOTS],
            globals: VehicleGlobals::default(),
            pending_effects: [None; 2],
        }
    }

    /// Ensures `car_models` holds at least `count.max(CAR_TYPE_SLOTS)` runtime slots.
    pub fn ensure_car_model_capacity(&mut self, count: usize) {
        let target = count.max(CAR_TYPE_SLOTS);
        if self.car_models.len() < target {
            self.car_models.resize(target, CarModelRuntime::default());
        }
    }

    /// Clears pending post-`car_after_physics` effect notifications before a step.
    pub fn clear_pending_effects(&mut self) {
        self.pending_effects = [None; 2];
    }

    /// Records `id` for host-side `Car_Effects` dispatch after `car_after_physics`.
    pub fn record_pending_effect(&mut self, id: TruckCarId) {
        if self.pending_effects[0] == Some(id) || self.pending_effects[1] == Some(id) {
            return;
        }
        if self.pending_effects[0].is_none() {
            self.pending_effects[0] = Some(id);
        } else if self.pending_effects[1].is_none() {
            self.pending_effects[1] = Some(id);
        }
    }

    /// Consumes the recorded post-`car_after_physics` effect car IDs in execution order.
    pub fn take_pending_effects(&mut self) -> [Option<TruckCarId>; 2] {
        core::mem::take(&mut self.pending_effects)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.active_order.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.active_order.is_empty()
    }

    /// Resets `g_6ef210..6ef248` (`Cars_ResetGlobals`, `vehicle.cpp:263`).
    pub fn reset_globals(&mut self) {
        self.globals.perf_counters_6ef210 = [0; 12];
    }

    /// Clears all vehicles, preserving generation numbers so stale handles remain rejected.
    pub fn clear(&mut self) {
        for slot in self.slots.values_mut() {
            if slot.vehicle.take().is_some() {
                slot.generation = slot.generation.wrapping_add(1).max(1);
            }
        }
        self.active_order.clear();
        self.pending_effects = [None; 2];
    }

    #[must_use]
    pub fn contains(&self, id: TruckCarId) -> bool {
        self.slots
            .get(&id.index())
            .is_some_and(|s| s.generation == id.generation() && s.vehicle.is_some())
    }

    #[must_use]
    pub fn get(&self, id: TruckCarId) -> Option<&VehicleState> {
        let slot = self.slots.get(&id.index())?;
        if slot.generation == id.generation() {
            slot.vehicle.as_ref()
        } else {
            None
        }
    }

    #[must_use]
    pub fn get_mut(&mut self, id: TruckCarId) -> Option<&mut VehicleState> {
        let slot = self.slots.get_mut(&id.index())?;
        if slot.generation == id.generation() {
            slot.vehicle.as_mut()
        } else {
            None
        }
    }

    /// Returns the runtime model metadata (`g_carModels[car_type]`), if in `0..80`.
    #[must_use]
    pub fn car_model(&self, car_type: i32) -> Option<&CarModelRuntime> {
        usize::try_from(car_type)
            .ok()
            .and_then(|i| self.car_models.get(i))
    }

    /// Mutable access to `g_carModels[car_type]`, if in `0..80`.
    #[must_use]
    pub fn car_model_mut(&mut self, car_type: i32) -> Option<&mut CarModelRuntime> {
        usize::try_from(car_type)
            .ok()
            .and_then(|i| self.car_models.get_mut(i))
    }

    /// Iterates live vehicles in strict reverse-insertion order (`g_6ef1f8` / `ListItem_PrevObj`).
    pub fn iter_active(&self) -> impl Iterator<Item = TruckCarId> + '_ {
        self.active_order.iter().rev().copied()
    }

    /// Finds a live vehicle by world resource ID (`Resources_Get(id)->instance`).
    #[must_use]
    pub fn find_by_resource_id(&self, resource_id: i32) -> Option<TruckCarId> {
        self.iter_active()
            .find(|&id| self.get(id).is_some_and(|v| v.resource_id == resource_id))
    }

    /// Finds a live vehicle owning `body` (`Car_InListFrom16`).
    #[must_use]
    pub fn find_by_body(&self, body: MoverId) -> Option<TruckCarId> {
        self.iter_active()
            .find(|&id| self.get(id).is_some_and(|v| v.body == body))
    }

    /// Spawns a new vehicle in the fleet and appends it to the active list.
    pub fn spawn_vehicle(&mut self, params: SpawnVehicleParams) -> TruckCarId {
        let reuse = self
            .slots
            .iter()
            .find_map(|(&idx, s)| s.vehicle.is_none().then_some(idx));
        let (index, generation) = if let Some(idx) = reuse {
            let slot = self.slots.get_mut(&idx).expect("slot exists");
            slot.generation = slot.generation.wrapping_add(1).max(1);
            let mut v = VehicleState::new(
                params.kind,
                params.body,
                params.car_type,
                params.resource_id,
            );
            v.cab = params.cab;
            v.cab_dispatch = params.cab_dispatch;
            slot.vehicle = Some(v);
            (idx, slot.generation)
        } else {
            let idx = self.next_index;
            self.next_index = self.next_index.wrapping_add(1);
            let mut v = VehicleState::new(
                params.kind,
                params.body,
                params.car_type,
                params.resource_id,
            );
            v.cab = params.cab;
            v.cab_dispatch = params.cab_dispatch;
            self.slots.insert(
                idx,
                VehicleSlot {
                    generation: 1,
                    vehicle: Some(v),
                },
            );
            (idx, 1)
        };
        let id = TruckCarId::new(index, generation).expect("generation >= 1");
        self.active_order.push(id);
        id
    }

    /// Destroys a vehicle, clearing partner hitch back-links and bumping generation.
    pub fn destroy_vehicle(&mut self, id: TruckCarId) -> bool {
        let partner = self.get(id).and_then(|v| v.hitch_partner);
        let Some(slot) = self.slots.get_mut(&id.index()) else {
            return false;
        };
        if slot.generation != id.generation() || slot.vehicle.is_none() {
            return false;
        }
        slot.vehicle = None;
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.active_order.retain(|&x| x != id);
        if let Some(pid) = partner
            && let Some(pv) = self.get_mut(pid)
            && pv.hitch_partner == Some(id)
        {
            pv.hitch_partner = None;
            pv.not_towed_20936 = 1;
        }
        true
    }

    // -----------------------------------------------------------------------
    // AI driver adapters & `vehicle_seam.h` snapshots
    // -----------------------------------------------------------------------

    /// Builds a read-only [`AiVehicleInfo`] snapshot for `ai_driver`.
    /// Includes vehicles without a cab (trailers and police helicopters) so
    /// `fx_vehicle_near` and `gear_choose` observe every active vehicle.
    #[must_use]
    pub fn ai_vehicle_info(&self, id: TruckCarId) -> Option<AiVehicleInfo> {
        let v = self.get(id)?;
        Some(AiVehicleInfo {
            id: AiVehicleId::from(id),
            cab: v.cab,
            body: v.body,
            player: v.player,
            car_type: v.car_type,
            resource_id: v.resource_id,
            anchor_offset_21040: v.anchor_offset_21040,
            launch_speed_20964: v.launch_speed_20964,
            is_tractor: v.kind == VehicleKind::Tractor,
            has_trailer: v.kind == VehicleKind::Tractor && v.hitch_partner.is_some(),
            copter: v.copter,
            cop_kind_21880: v.cop_kind_21880,
            sync: v.sync,
        })
    }

    /// Commits updated [`AiVehicleSync`] back onto a live vehicle.
    pub fn update_ai_vehicle_sync(&mut self, id: TruckCarId, sync: AiVehicleSync) {
        if let Some(v) = self.get_mut(id) {
            v.sync = sync;
            // Retail `Eff_4d24f0` (`effects.cpp:3869-3872`): mirrors cop siren state onto `i20924`.
            if v.cop_kind_21880 == 5 {
                v.sync_siren_20924 = sync.cop_shot_21924;
            }
        }
    }

    /// Retail `Car_54efd0` (`vehicle.cpp:521`): reads `(fault_20596, fault_amount_20628, other_body_20632)`.
    #[must_use]
    pub fn car_54efd0(&self, id: TruckCarId) -> (i32, f32, Option<MoverId>) {
        let Some(v) = self.get(id) else {
            return (0, 0.0, None);
        };
        (
            v.give_way.fault_20596,
            v.give_way.fault_amount_20628,
            v.give_way.other_body_20632,
        )
    }

    /// Retail `Car_54f000` (`vehicle.cpp:527`): **non-mutating** read of pending hit info
    /// (`Car_GiveWay` clears `pending_20600` on entry).
    #[must_use]
    pub fn car_54f000(&self, id: TruckCarId, fleet: &MoverFleet) -> Option<AiHitInfo> {
        let v = self.get(id)?;
        let kind = v.give_way.pending_20600;
        if kind == 0 {
            return None;
        }
        let other_body = v.give_way.other_body_20632;
        let other_vehicle = other_body
            .and_then(|b| self.find_by_body(b))
            .map(AiVehicleId::from);
        let other_resource_id = other_body
            .and_then(|b| fleet.get(b))
            .map(|b| b.item.resource_id_344);
        Some(AiHitInfo {
            kind,
            amount: v.give_way.fault_amount_20628,
            other_vehicle,
            other_resource_id,
        })
    }

    /// Pushes an event-29 record onto the two-slot shift queue (`rec21876 = rec21872; rec21872 = new`).
    pub fn push_event29(&mut self, id: TruckCarId, flag_i4: i32, side: f32) {
        if let Some(v) = self.get_mut(id) {
            v.event29_prev = v.event29_pending;
            v.event29_pending = Some((flag_i4, side));
        }
    }

    /// Consumes pending event-29 speed-cap record (`rec21872`/`rec21876`).
    pub fn consume_event29(&mut self, id: TruckCarId) -> Option<f32> {
        let v = self.get_mut(id)?;
        if v.event29_prev.is_some() {
            return None;
        }
        let (flag_i4, speed) = v.event29_pending.take()?;
        if flag_i4 == 0 && speed > 0.0 {
            Some(speed)
        } else {
            None
        }
    }

    /// Builds `OraclePlayerCarSnapshot` (`vehicle_seam.cpp:284`).
    #[must_use]
    pub fn oracle_player_snapshot(
        &self,
        id: Option<TruckCarId>,
        fleet: &MoverFleet,
        cabs: &CabFleet,
    ) -> OraclePlayerCarSnapshot {
        let Some(car_id) = id else {
            return OraclePlayerCarSnapshot::default();
        };
        let Some(car) = self.get(car_id) else {
            return OraclePlayerCarSnapshot::default();
        };
        let Some(body) = fleet.get(car.body) else {
            return OraclePlayerCarSnapshot::default();
        };
        let m = if body.item.in_step_1440 != 0 {
            &body.item.mat1792
        } else {
            &body.item.mat500
        };
        let fuel = car
            .cab
            .and_then(|cid| cabs.get(cid))
            .map_or(car.fuel_20988, |cab| cab.wear.ramps[1].pos);
        OraclePlayerCarSnapshot {
            has_car: true,
            pos: [m.m[9], m.m[10], m.m[11]],
            vel: body.item.vel,
            angvel: body.item.local_spin,
            fwd: [m.m[3], m.m[4], m.m[5]],
            up: [m.m[6], m.m[7], m.m[8]],
            fuel,
            wear: car.wear_20992,
        }
    }

    /// Builds `VehicleHudLightsSnapshot` (`vehicle_seam.cpp:322`).
    #[must_use]
    pub fn hud_lights_snapshot(&self, id: TruckCarId, cabs: &CabFleet) -> VehicleHudLightsSnapshot {
        let Some(car) = self.get(id) else {
            return VehicleHudLightsSnapshot::default();
        };
        let Some(cab) = car.cab.and_then(|cid| cabs.get(cid)) else {
            return VehicleHudLightsSnapshot::default();
        };
        VehicleHudLightsSnapshot {
            has_cab: true,
            cab_type: cab.pose.car_type_2252,
            flags_15508: cab.snap.wear_mask_15508 as u8,
            i15504: cab.snap.saved_gearbox_wear_15504,
            i15512: cab.snap.steer_wear_15512,
            f15552: cab.wear.wear_ramps[1].frac,
            ramp_16060: cab.wear.ramps[0].position(),
            ramp_16164: cab.wear.ramps[2].position(),
            ramp_16216: cab.wear.ramps[3].position(),
        }
    }

    /// Builds `VehicleDashSnapshot` (`vehicle_seam.cpp:342`).
    #[must_use]
    pub fn dash_snapshot(
        &self,
        id: TruckCarId,
        fleet: &MoverFleet,
        cabs: &CabFleet,
    ) -> VehicleDashSnapshot {
        let Some(car) = self.get(id) else {
            return VehicleDashSnapshot::default();
        };
        let cab = car.cab.and_then(|cid| cabs.get(cid));
        let vel = fleet.get(car.body).map_or([0.0; 3], |b| b.item.vel);
        VehicleDashSnapshot {
            has_car: true,
            has_cab: cab.is_some(),
            cab_type: cab.map_or(0, |c| c.pose.car_type_2252),
            player: car.player,
            vel,
            i21020: car.flag_21020,
            gear_20996: car.gear_20996,
            auto_21024: car.auto_21024,
            rpm_20968: car.rpm_20968,
            fuel_20988: car.fuel_20988,
            wear_20992: car.wear_20992,
        }
    }

    /// Builds `VehicleBulletKinematics` (`vehicle_seam.cpp:366`).
    #[must_use]
    pub fn bullet_kinematics(&self, id: TruckCarId, fleet: &MoverFleet) -> VehicleBulletKinematics {
        let Some(car) = self.get(id) else {
            return VehicleBulletKinematics::default();
        };
        let Some(body) = fleet.get(car.body) else {
            return VehicleBulletKinematics::default();
        };
        VehicleBulletKinematics {
            vel: body.item.vel,
            ang_vel_440: body.item.world_spin,
            ang_vel_428: body.item.local_spin,
            mass_3268: body.item.mass_3268,
            ramp_21256_val: car.ramps_21152[2].value(),
        }
    }

    /// Builds `VehicleWaterSnapshot` (`vehicle_seam.cpp:388`), matching surface kinds `4 | 7 | 9`.
    #[must_use]
    pub fn water_snapshot(&self, id: TruckCarId, cabs: &CabFleet) -> VehicleWaterSnapshot {
        let Some(cab) = self
            .get(id)
            .and_then(|v| v.cab)
            .and_then(|cid| cabs.get(cid))
        else {
            return VehicleWaterSnapshot::default();
        };
        let nw = cab.wheels.wheel_count_3540.clamp(0, MAX_WHEELS as i32) as usize;
        let mut surf = 0;
        for w in cab.wheels.wheels.iter().take(nw) {
            if let Some(mat) = w.query.material
                && mat.kind0 == 1
                && (mat.kind1 == 7 || mat.kind1 == 4 || mat.kind1 == 9)
            {
                surf = mat.kind1;
                break;
            }
        }
        VehicleWaterSnapshot {
            has_cab: true,
            in_water_flag: cab.snap.in_water_15436,
            dead_flag: cab.snap.tipped_13124,
            water_depth: cab.snap.water_depth_15432,
            wheel_water_surf: surf,
        }
    }

    /// Builds `VehicleDebugRow` (`vehicle_seam.cpp:414`), matching `i9548 == 5 || copter.is_some()`.
    #[must_use]
    pub fn debug_row(&self, id: TruckCarId, fleet: &MoverFleet) -> VehicleDebugRow {
        let Some(car) = self.get(id) else {
            return VehicleDebugRow::default();
        };
        let vel = fleet.get(car.body).map_or([0.0; 3], |b| b.item.vel);
        VehicleDebugRow {
            model_group: car.car_type,
            resource_id: car.resource_id,
            is_copter: car.i9548 == 5 || car.copter.is_some(),
            player: car.player,
            vel,
        }
    }

    // -----------------------------------------------------------------------
    // Seam mutators, upgrades, cab helpers & state queries
    // -----------------------------------------------------------------------

    /// Retail `Vehicle_RecordBulletHit` (`vehicle_seam.cpp:667`): writes hit slot `10`.
    pub fn record_bullet_hit(&mut self, id: TruckCarId, hit_pt: Vec3) {
        if let Some(v) = self.get_mut(id) {
            v.hit_slots[10].active = 1;
            v.hit_slots[10].point = hit_pt;
            v.hit_slots[10].strength = 1.0;
        }
    }

    /// Retail `Vehicle_SetRepairRamp4Full` (`vehicle_seam.cpp:660`).
    pub fn set_repair_ramp4_full(&mut self, id: TruckCarId) {
        if let Some(v) = self.get_mut(id) {
            v.ramps_21152[4].set_position(1.0);
        }
    }

    /// Retail `Vehicle_ApplyUpgradeSwitches` (`vehicle_seam.cpp:921`).
    pub fn apply_upgrade_switches<H: SceneHost>(
        &mut self,
        id: TruckCarId,
        values19: &[i32; 19],
        cabs: &mut CabFleet,
        host: &mut H,
    ) {
        let Some(v) = self.get_mut(id) else {
            return;
        };
        let cab_opt = v.cab;
        for i in 0..20 {
            match i {
                0 => switch3_set(&mut v.ramps_21152[1], values19[3], host),
                1 => {
                    if let Some(cab) = cab_opt.and_then(|cid| cabs.get_mut(cid)) {
                        switch3_set(&mut cab.wear.ramps[3], values19[4], host);
                    }
                }
                2 => {
                    if let Some(cab) = cab_opt.and_then(|cid| cabs.get_mut(cid)) {
                        switch3_set(&mut cab.wear.ramps[6], values19[5], host);
                    }
                }
                3 => switch3_set(&mut v.ramps_21152[0], values19[6], host),
                4 => switch3_set(&mut v.ramps_21152[2], values19[7], host),
                5 => {
                    switch3_set(&mut v.ramps_21152[7], values19[17], host);
                    v.half_damage_21556 = v.ramps_21152[7].range;
                }
                6 => {
                    if let Some(cab) = cab_opt.and_then(|cid| cabs.get_mut(cid)) {
                        switch3_set(&mut cab.wear.ramps[0], values19[0], host);
                    }
                }
                7 => {
                    if let Some(cab) = cab_opt.and_then(|cid| cabs.get_mut(cid)) {
                        switch3_set(&mut cab.wear.ramps[5], values19[1], host);
                    }
                }
                9 => {
                    if let Some(cab) = cab_opt.and_then(|cid| cabs.get_mut(cid)) {
                        if values19[9] == 1 {
                            switch3_set(&mut cab.wear.ramps[2], 1, host);
                        } else if values19[9] != 2 {
                            switch3_set(&mut cab.wear.ramps[2], 0, host);
                        }
                    }
                }
                10 => {
                    if let Some(cab) = cab_opt.and_then(|cid| cabs.get_mut(cid)) {
                        if values19[9] == 2 {
                            switch3_set(&mut cab.wear.ramps[2], 2, host);
                        } else if values19[9] != 1 {
                            switch3_set(&mut cab.wear.ramps[2], 0, host);
                        }
                    }
                }
                11 => {
                    if let Some(cab) = cab_opt.and_then(|cid| cabs.get_mut(cid)) {
                        switch3_set(&mut cab.wear.ramps[1], values19[13], host);
                    }
                }
                12 => {
                    switch3_set(&mut v.ramps_21152[5], values19[2], host);
                    if let Some(cab) = cab_opt.and_then(|cid| cabs.get_mut(cid)) {
                        cab.engine.abs_fitted = v.ramps_21152[5].range != 0;
                    }
                }
                13 => switch3_set(&mut v.ramps_21152[6], values19[15], host),
                16 => switch3_set(&mut v.ramps_21152[4], values19[12], host),
                18 => switch3_set(&mut v.ramps_21152[3], values19[11], host),
                _ => {}
            }
        }
    }

    /// Applies 19-slot `AiWorld` upgrade state (`dw0`) and restores fire-extinguisher charge
    /// fraction from `slots[12].d8` (`DEV-008`).
    pub fn apply_player_upgrade_slots<H: SceneHost>(
        &mut self,
        id: TruckCarId,
        slots: &[openkor_ai::ServiceSlotWire; 19],
        cabs: &mut CabFleet,
        host: &mut H,
    ) {
        let mut vals = [0i32; 19];
        for (dst, s) in vals.iter_mut().zip(slots.iter()) {
            *dst = s.dw0 as i32;
        }
        self.apply_upgrade_switches(id, &vals, cabs, host);
        // Deviation DEV-008: restore fire-extinguisher charges from persisted system stock (`d8`).
        // Legacy retail `.pl1` saves with a broken STO repurchase have `dw0 == 1` and `d8 <= 0.0`
        // (or non-finite): treat those as full stock (`1.0`) so the extinguisher cannot soft-lock.
        if slots[12].dw0 != 0
            && let Some(v) = self.get_mut(id)
        {
            let frac = if slots[12].d8.is_finite() && slots[12].d8 > 0.0 {
                (slots[12].d8 as f32).clamp(0.0, 1.0)
            } else {
                1.0
            };
            v.ramps_21152[4].set_position(frac);
        }
    }

    /// Retail `Vehicle_RefuelFull` (`vehicle_seam.cpp:776`).
    pub fn refuel_full(&self, id: TruckCarId, cabs: &mut CabFleet) {
        let Some(cab) = self
            .get(id)
            .and_then(|v| v.cab)
            .and_then(|cid| cabs.get_mut(cid))
        else {
            return;
        };
        let cap = cab.wear.ramps[1].high();
        if cap > 0.0 {
            cab.wear.ramps[1].set_value(cap);
        } else {
            cab.wear.ramps[1].set_position(1.0);
        }
    }

    /// Retail `Vehicle_ClaimCabForPlayer` (`vehicle_seam.cpp:816`).
    pub fn claim_cab_for_player(&self, id: TruckCarId, cabs: &mut CabFleet) {
        if let Some(cab) = self
            .get(id)
            .and_then(|v| v.cab)
            .and_then(|cid| cabs.get_mut(cid))
        {
            cab.engine.is_player_10048 = 1;
            cab.engine.fuel_drain_on_10080 = 1;
        }
    }

    /// Retail `Vehicle_ReleaseCabForAiSwap` (`vehicle_seam.cpp:803`).
    pub fn release_cab_for_ai_swap(
        &self,
        id: TruckCarId,
        clear_gearbox: bool,
        cabs: &mut CabFleet,
    ) {
        let Some(cab_id) = self.get(id).and_then(|v| v.cab) else {
            return;
        };
        cabs.engine_set_keys(cab_id, true, true);
        if let Some(cab) = cabs.get_mut(cab_id) {
            cab.engine.gear_req_10054 = 100;
            cab.engine.is_player_10048 = 0;
            cab.engine.fuel_drain_on_10080 = 0;
            if clear_gearbox {
                cab.engine.rev_state_10008 = 0;
            }
        }
    }

    /// Retail `Vehicle_ParkCabForService` (`vehicle_seam.cpp:825`).
    pub fn park_cab_for_service(&self, id: TruckCarId, cabs: &mut CabFleet) {
        if let Some(cab) = self
            .get(id)
            .and_then(|v| v.cab)
            .and_then(|cid| cabs.get_mut(cid))
        {
            cab.engine.b9984 = 0;
            cab.engine.pedal_brake_10000 = 0.5;
            cab.engine.manual_throttle_9996 = 0.0;
            cab.engine.manual_gas_10004 = 0;
            cab.engine.brake_key_10006 = 1;
            cab.engine.gear_req_10054 = 21;
        }
    }

    /// Retail `Vehicle_ClearCabDamageAndPunctures` (`vehicle_seam.cpp:862`).
    pub fn clear_cab_damage_and_punctures(
        &self,
        id: TruckCarId,
        clear_wheel_arrays: bool,
        cabs: &mut CabFleet,
    ) {
        if let Some(cab) = self
            .get(id)
            .and_then(|v| v.cab)
            .and_then(|cid| cabs.get_mut(cid))
        {
            cab.snap.tipped_13124 = 0;
            if clear_wheel_arrays {
                cab.snap.puncture_flag_15492 = 0;
                cab.wheels.punctured_9920 = [0; MAX_WHEELS];
                cab.wheels.puncture_time_9952 = [0.0; MAX_WHEELS];
            }
        }
    }

    /// Retail `Vehicle_GetCabPunctureMask` (`vehicle_seam.cpp:877`).
    #[must_use]
    pub fn cab_puncture_mask(&self, id: TruckCarId, cabs: &CabFleet) -> u32 {
        let Some(cab) = self
            .get(id)
            .and_then(|v| v.cab)
            .and_then(|cid| cabs.get(cid))
        else {
            return 0;
        };
        let nw = cab.wheels.wheel_count_3540.clamp(0, MAX_WHEELS as i32) as usize;
        let mut mask = 0u32;
        for (i, &p) in cab.wheels.punctured_9920.iter().take(nw).enumerate() {
            if p != 0 {
                mask |= 1u32 << i;
            }
        }
        if mask == 0 && cab.snap.puncture_flag_15492 != 0 {
            mask = 1;
        }
        mask
    }

    /// Retail `Car_SetView` (`vehicle.cpp:1102`).
    pub fn car_set_view<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        n: i32,
        fleet: &MoverFleet,
        host: &mut H,
    ) {
        let Some((i9548, cur, car_type, body_id)) = self
            .get(id)
            .map(|v| (v.i9548, v.sub_model_20396, v.car_type, v.body))
        else {
            return;
        };
        if i9548 == 5 || n == cur || !(0..6).contains(&n) {
            return;
        }
        let Ok(ct) = usize::try_from(car_type) else {
            return;
        };
        let Some(cm) = self.car_models.get_mut(ct) else {
            return;
        };
        if !cm.has_cluster_984[n as usize] {
            return;
        }
        if (0..6).contains(&cur) {
            cm.cluster_ref_counts_1008[cur as usize] -= 1;
            if cm.cluster_ref_counts_1008[cur as usize] == 0 {
                host.on_model_cluster_ref(car_type, cur, false);
            }
        }
        if let Some(v) = self.get_mut(id) {
            v.sub_model_20396 = n;
        }
        if fleet
            .get(body_id)
            .is_some_and(|b| b.item.net_slave_372 == 0)
        {
            self.send_kind_packet(id, 2, fleet, host);
        }
        if let Some(cm) = self.car_models.get_mut(ct) {
            if cm.cluster_ref_counts_1008[n as usize] == 0 {
                host.on_model_cluster_ref(car_type, n, true);
            }
            cm.cluster_ref_counts_1008[n as usize] += 1;
        }
    }

    /// Packs and sends `Car_SendLamps` (message type 7, 195 bytes) via `host.on_car_net_send`.
    pub(super) fn send_lamps_packet<H: VehicleHost>(
        &self,
        id: TruckCarId,
        fleet: &MoverFleet,
        host: &mut H,
    ) {
        let Some(v) = self.get(id) else {
            return;
        };
        let Some(body) = fleet.get(v.body) else {
            return;
        };
        if body.item.flag_1204 == 0 || body.item.net_slave_372 != 0 {
            return;
        }
        let mut d = [0u8; 8 + VEHICLE_HIT_SLOTS * 17];
        d[0..4].copy_from_slice(&body.item.net_id_1188.to_le_bytes());
        d[4..8].copy_from_slice(&7i32.to_le_bytes());
        let mut n = 8;
        for slot in &v.hit_slots {
            d[n] = slot.active as u8;
            d[n + 1..n + 5].copy_from_slice(&slot.point.x.to_le_bytes());
            d[n + 5..n + 9].copy_from_slice(&slot.point.y.to_le_bytes());
            d[n + 9..n + 13].copy_from_slice(&slot.point.z.to_le_bytes());
            d[n + 13..n + 17].copy_from_slice(&slot.strength.to_le_bytes());
            n += 17;
        }
        host.on_car_net_send(&d[..n]);
    }

    /// Packs and sends `Car_SendCargoMsg` (message type 11, 29 bytes) via `host.on_car_net_send`.
    pub(super) fn send_cargo_msg_packet<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        fleet: &MoverFleet,
        cabs: &CabFleet,
        host: &mut H,
    ) {
        let rpm = self.car_health_555500(id, fleet, cabs) as f32;
        let Some(v) = self.get_mut(id) else {
            return;
        };
        let Some(body) = fleet.get(v.body) else {
            return;
        };
        v.net_wear_10416 = rpm;
        let mut d = [0u8; 29];
        d[0..4].copy_from_slice(&body.item.net_id_1188.to_le_bytes());
        d[4..8].copy_from_slice(&11i32.to_le_bytes());
        for i in 0..17 {
            d[8 + i] = v.i21052[i] as u8;
        }
        d[25..29].copy_from_slice(&rpm.to_le_bytes());
        host.on_car_net_send(&d);
    }

    /// Packs and sends `Veh_Car_SendState` (message type 5, 72 bytes) via `host.on_car_net_send`.
    pub(super) fn send_state_packet<H: VehicleHost>(
        &self,
        id: TruckCarId,
        fleet: &MoverFleet,
        host: &mut H,
    ) {
        let Some(v) = self.get(id) else {
            return;
        };
        let Some(body) = fleet.get(v.body) else {
            return;
        };
        let mut d = [0u8; 72];
        d[0..4].copy_from_slice(&body.item.net_id_1188.to_le_bytes());
        d[4..8].copy_from_slice(&5i32.to_le_bytes());
        d[8..12].copy_from_slice(&body.item.mass.to_le_bytes());
        for i in 0..3 {
            d[12 + i * 4..16 + i * 4].copy_from_slice(&body.item.inertia_v404[i].to_le_bytes());
        }
        for i in 0..12 {
            d[24 + i * 4..28 + i * 4].copy_from_slice(&body.item.mat692.m[i].to_le_bytes());
        }
        host.on_car_net_send(&d);
    }

    /// Packs and sends `Car_SendKind` (message type 8, 12 or 16 bytes) via `host.on_car_net_send`.
    pub(super) fn send_kind_packet<H: VehicleHost>(
        &self,
        id: TruckCarId,
        kind: i32,
        fleet: &MoverFleet,
        host: &mut H,
    ) {
        let Some(v) = self.get(id) else {
            return;
        };
        let Some(body) = fleet.get(v.body) else {
            return;
        };
        let mut d = [0u8; 16];
        d[0..4].copy_from_slice(&body.item.net_id_1188.to_le_bytes());
        d[4..8].copy_from_slice(&8i32.to_le_bytes());
        d[8..12].copy_from_slice(&kind.to_le_bytes());
        let len = if kind == 1 {
            d[12..16].copy_from_slice(&v.i9544.to_le_bytes());
            16
        } else if kind == 2 {
            d[12..16].copy_from_slice(&v.sub_model_20396.to_le_bytes());
            16
        } else {
            12
        };
        host.on_car_net_send(&d[..len]);
    }

    /// Retail `Car_Command` (`vehicle.cpp:334`).
    pub fn car_command<H: VehicleHost>(
        &mut self,
        id: TruckCarId,
        cmd_kind: i32,
        cmd_arg: i32,
        fleet: &MoverFleet,
        host: &mut H,
    ) {
        match cmd_kind {
            1 => {
                if let Some(v) = self.get_mut(id) {
                    v.i9544 = cmd_arg;
                }
            }
            2 => self.car_set_view(id, cmd_arg, fleet, host),
            _ => {}
        }
    }

    /// Retail `Car_Restore546300` (`vehicle.cpp:341`).
    pub fn car_restore_546300(&mut self, id: TruckCarId, data: &[u8; 21], fleet: &mut MoverFleet) {
        let Some(v) = self.get_mut(id) else {
            return;
        };
        if let Some(body) = fleet.get_mut(v.body) {
            for (i, &b) in data[0..9].iter().enumerate() {
                if let Some(slot) = body.damage_slots.get_mut(i) {
                    slot.progress.step = i32::from(b);
                }
            }
        }
        for (i, &b) in data[9..17].iter().enumerate() {
            v.i21052[17 + i] = i32::from(b);
        }
        v.net_wear_10416 = f32::from_le_bytes([data[17], data[18], data[19], data[20]]);
    }

    /// Retail `Car_Restore546480` (`vehicle.cpp:350`).
    pub fn car_restore_546480(&mut self, id: TruckCarId, data: &[u8; 187]) {
        let Some(v) = self.get_mut(id) else {
            return;
        };
        for i in 0..VEHICLE_HIT_SLOTS {
            let p = &data[i * 17..(i + 1) * 17];
            v.hit_slots[i].active = i32::from(p[0]);
            v.hit_slots[i].point = Vec3::new(
                f32::from_le_bytes([p[1], p[2], p[3], p[4]]),
                f32::from_le_bytes([p[5], p[6], p[7], p[8]]),
                f32::from_le_bytes([p[9], p[10], p[11], p[12]]),
            );
            v.hit_slots[i].strength = f32::from_le_bytes([p[13], p[14], p[15], p[16]]);
        }
    }

    /// Retail `Car_GetState` (`vehicle.cpp:376`): fills 49 floats for `Weights_Sum`.
    #[must_use]
    pub fn car_get_state(&self, id: TruckCarId, fleet: &MoverFleet, cabs: &CabFleet) -> [f32; 49] {
        let mut out = [0.0_f32; 49];
        let Some(v) = self.get(id) else {
            return out;
        };
        if let Some(body) = fleet.get(v.body) {
            for (i, slot) in body.damage_slots.iter().take(9).enumerate() {
                out[i] = slot.progress.part;
            }
        }
        out[9] = v.ramps_21152[0].position();
        out[10] = v.ramps_21152[1].position();
        out[11] = v.ramps_21152[2].position();
        out[12] = v.ramps_21152[3].position();
        out[13] = self.car_get_9596(id) as f32;
        if let Some(cab_id) = v.cab {
            let s35 = cabs.read_settings_35(cab_id);
            out[14..49].copy_from_slice(&s35);
        }
        out
    }

    /// Single-vehicle `Car_555500` (`vehicle.cpp:567`).
    #[must_use]
    pub fn car_health_single(&self, id: TruckCarId, fleet: &MoverFleet, cabs: &CabFleet) -> f64 {
        let Some(v) = self.get(id) else {
            return 0.0;
        };
        if v.cab.is_none() {
            return 0.0;
        }
        let state = self.car_get_state(id, fleet, cabs);
        weights_sum(&v.weights_10432, &state)
    }

    /// Retail `Car_VGetHealth` (`vcall 21`): for a `Tractor` with a hitched trailer,
    /// mirrors `Car_Sum555500` (`vehicle.cpp:1805`: sum of tractor + trailer health).
    #[must_use]
    pub fn car_health_555500(&self, id: TruckCarId, fleet: &MoverFleet, cabs: &CabFleet) -> f64 {
        let Some(v) = self.get(id) else {
            return 0.0;
        };
        let base = self.car_health_single(id, fleet, cabs);
        if v.kind == VehicleKind::Tractor
            && let Some(tid) = v.hitch_partner
        {
            return f64::from(base as f32) + self.car_health_single(tid, fleet, cabs);
        }
        base
    }

    /// Retail `Car_WorkingOrder` (`vehicle.cpp:4168`), reading uprightness from `body.mat500.m[8]`
    /// (TruckCar offset `+548`, NOT fuel).
    #[must_use]
    pub fn car_working_order(&self, id: TruckCarId, fleet: &MoverFleet) -> f64 {
        let Some(v) = self.get(id) else {
            return 0.0;
        };
        let Some(body) = fleet.get(v.body) else {
            return 0.0;
        };
        let mut damage_steps = [0_i32; 9];
        let mut damage_max_steps = [1_i32; 9];
        for (i, slot) in body.damage_slots.iter().take(9).enumerate() {
            damage_steps[i] = slot.progress.step;
            damage_max_steps[i] = slot.progress.max_step.max(1);
        }
        car_working_order(&WorkingOrderInput {
            has_fuel_flag_20608: v.give_way.engine_alive_20608,
            fuel_548: body.item.mat500.m[8],
            repair_state: v.effect_21568.state_10176,
            damage_steps,
            damage_max_steps,
        })
    }

    /// Retail `Car_557000` (`vehicle.cpp:675`): uprightness (`body.mat500.m[8]`) and min cab wear.
    #[must_use]
    pub fn car_557000(&self, id: TruckCarId, fleet: &MoverFleet, cabs: &CabFleet) -> f32 {
        let Some(v) = self.get(id) else {
            return 0.0;
        };
        let f = fleet.get(v.body).map_or(0.0, |b| b.item.mat500.m[8]);
        let mut lim = 1.0_f32;
        if lt_or_unordered(f64::from(f), 0.5) {
            if lt_or_unordered(f, 0.0) {
                lim = 0.0;
            } else {
                lim = (f64::from(f) + f64::from(f)) as f32;
            }
        }
        let wear = v.cab.map_or(1.0_f64, |cid| cabs.min_wear_factor(cid));
        if lt_or_unordered(wear, f64::from(lim)) {
            lim = wear as f32;
        }
        if lt_or_unordered(lim, 0.0) {
            return 0.0;
        }
        lim
    }
}
