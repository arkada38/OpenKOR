use crate::cab::{AXIS_Z, CabFleet};
use crate::catalog::CarCatalog;
use crate::copter::CopterId;
use crate::fleet::MoverFleet;
use crate::host::HostNodeHandle;
use crate::ids::TruckCarId;
use crate::player_view::VehicleHost;
use crate::truck_world::WeatherRuntime;
use crate::{le_or_unordered, v3};
use openkor_ai::ids::PlayerId;
use openkor_ai::world::AiWorld;
use openkor_math::{Mat3x4, Vec3};
use openkor_physics::vehicle_physics::MAX_WHEELS;
use openkor_physics::vehicle_state::car_effect_curve;

use super::registry::VehicleFleet;
use super::types::{CarModelRuntime, VEHICLE_HIT_SLOTS, VehicleHitSlot, car_type_record};

// ---------------------------------------------------------------------------
// Presentation Snapshots, Net Unpack & Direct AI Vehicle Queries
// ---------------------------------------------------------------------------

/// Read-only snapshot consumed by staying Stage-4c C++ `Car_Draw` / `CarPart_Draw` / `Car_Lamps` / `Vehicle_SetLightSwitches`.
#[derive(Debug, Clone, PartialEq)]
pub struct VehicleDrawSnapshot {
    pub car_type: i32,
    pub sub_model: i32,
    pub i9548: i32,
    pub hidden_flag_9616: i32,
    pub draw_guard_3572: i32,
    pub in_mode: i32,
    pub net_slave: i32,
    pub net_mode: u8,
    pub net_steer: i8,
    pub wheel_count: i32,
    pub driven_wheels: i32,
    pub lamp_shadow_dirty: i32,
    pub has_trailer: bool,
    pub has_player: bool,
    pub has_cab: bool,
    pub can_sleep: bool,
    pub body_flag_1204: i32,
    pub player_value_156: i32,
    pub trailer_player_value_156: i32,
    pub rock_x: f32,
    pub rock_y: f32,
    pub siren_phase: f32,
    pub beacon_angle: f32,
    pub siren_active: i32,
    pub extra_switch_state_21348: i32,
    pub copter_id: Option<CopterId>,
    pub working_order: f64,
    pub cab_light_switch: HostNodeHandle,
    pub extra_switch: HostNodeHandle,
    pub body_room: HostNodeHandle,
    pub body_pos536: [f32; 3],
    pub sync_flags_20900: u32,
    pub sync_flags_20920: i32,
    pub sync_light_20856: i32,
    pub sync_light_20860: i32,
    pub sync_lights_night: i32,
    pub sync_siren: i32,
    pub cab_mode_9784: i32,
    pub cab_hitch_mode_10104: i32,
    pub wheel_mats: [Mat3x4; MAX_WHEELS],
    pub net_wheel_ids: [u8; MAX_WHEELS],
    pub net_wheel_angles: [f32; MAX_WHEELS],
    pub susp_scale_10584: [f32; MAX_WHEELS],
    pub wheel_part_wear_21120: [i32; MAX_WHEELS],
    pub cab_v10880: [Vec3; MAX_WHEELS],
    pub damage_steps: [i32; 9],
}

/// Per-wheel saved contact sample included in [`VehicleLampSnapshot`] for `Car_LampShadows` / `Car_Effects`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CabWheelLampSample {
    pub touching: u16,
    pub flags26: u16,
    pub hit_obj: HostNodeHandle,
    pub hit_node: HostNodeHandle,
    pub shape_handle: HostNodeHandle,
    pub shape_index: i32,
    pub point: Vec3,
    pub normal: Vec3,
    pub rel_mat: Mat3x4,
    pub has_material: bool,
    pub mat_kind0: i32,
    pub mat_kind1: i32,
}

/// Read-only snapshot consumed by staying Stage-4c C++ `Car_LampShadows` / `Car_Effects`.
#[derive(Debug, Clone, PartialEq)]
pub struct VehicleLampSnapshot {
    pub car_type: i32,
    pub i9548: i32,
    pub hidden_flag_9616: i32,
    pub in_mode: i32,
    pub net_slave: i32,
    pub net_flags_10164: u32,
    pub driven_wheels: i32,
    pub room: HostNodeHandle,
    pub mat500: Mat3x4,
    pub prev_mat_548: Mat3x4,
    pub mat692: Mat3x4,
    pub vel: [f32; 3],
    pub shadow_pts_3848: [Vec3; 4],
    pub lamp_mask: u8,
    pub lamp_flag: [u8; 4],
    pub lamp_pos: [Vec3; 4],
    pub lamp_dir: [Vec3; 4],
    pub lamp_flicker_phase: [f64; 4],
    pub wl_20400: [i32; 4],
    pub sync_light_20856: i32,
    pub sync_light_20860: i32,
    pub sync_flags_20900: u32,
    pub sync_flags_20920: i32,
    pub sync_lights_night: i32,
    pub effect_active: i32,
    pub effect_state: i32,
    pub effect_timer: f32,
    pub effect_curve_val: f64,
    pub effect_curve_amp: f32,
    pub effect_curve_out: f32,
    pub has_cab: bool,
    pub cab_mode_9784: i32,
    pub cab_tipped: i32,
    pub cab_wheel_count_13120: i32,
    pub cab_fwd_speed_13104: f32,
    pub cab_up_v11072: Vec3,
    pub cab_saved_wheels: [CabWheelLampSample; MAX_WHEELS],
    pub dust_rumble_10224: [f32; MAX_WHEELS],
    pub weather_hour: f64,
    pub weather_stillness: f32,
    pub damage_steps: [i32; 9],
}

/// Nearby moving-car summary included in [`VehicleSoundSnapshot`] for `Vehicle_Sounds`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct NearbyCarSoundSlot {
    pub present: bool,
    pub i9548: i32,
    pub mass_3268: f32,
    pub mat3336_pos: [f32; 3],
}

/// Front-4 wheel ground sample included in [`VehicleSoundSnapshot`] for `Vehicle_Sounds` FFB/rumble.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CabWheelSoundSample {
    pub touching: u16,
    pub normal: Vec3,
    pub has_material: bool,
    pub mat_kind0: i32,
    pub mat_kind1: i32,
}

/// Read-only snapshot consumed by staying Stage-4c/4d C++ `Vehicle_Sounds`.
#[derive(Debug, Clone, PartialEq)]
pub struct VehicleSoundSnapshot {
    pub car_type: i32,
    pub has_cab: bool,
    pub in_mode: i32,
    pub radar_active_21504: i32,
    pub extra_switch_state_21348: i32,
    pub type_mass_96: f32,
    pub speed_20960: f32,
    pub launch_speed_20964: f32,
    pub rpm_20968: f32,
    pub rpm2_20972: f32,
    pub torque_rpm_20976: f32,
    pub odo_20980: f32,
    pub throttle_20984: f32,
    pub fuel_20988: f32,
    pub wear_20992: f32,
    pub gear_20996: i32,
    pub flag_21000: i32,
    pub random_step_21004: i32,
    pub puncture_21008: i32,
    pub engine_state_21012: i32,
    pub gearbox_wear_21016: i32,
    pub brake_active_21020: i32,
    pub auto_gearbox_21024: i32,
    pub flag_21028: i32,
    pub skid_21032: f32,
    pub skid_21036: f32,
    pub player_dist_20952: f32,
    pub sync_siren_20924: i32,
    pub sync_flags_20900: u32,
    pub body_vel: [f32; 3],
    pub body_pos: [f32; 3],
    pub body_mass_3268: f32,
    pub body_flags_3464: u32,
    pub body_mat_3336: Mat3x4,
    pub body_inv_mat_3384: Mat3x4,
    pub body_mat500: Mat3x4,
    pub body_mat548: Mat3x4,
    pub body_mat644: Mat3x4,
    pub nearby_copter_present: bool,
    pub nearby_copter_pos: [f32; 3],
    pub nearby_cars: [NearbyCarSoundSlot; 2],
    pub cab_proj_speed_13100: f32,
    pub cab_fwd_speed_13104: f32,
    pub cab_speed_13096: f32,
    pub cab_wheel_count: i32,
    pub cab_tipped: i32,
    pub cab_all_airborne: i32,
    pub cab_steer_wear_15512: i32,
    pub cab_in_water: i32,
    pub cab_water_depth: f32,
    pub cab_flags_9990: i16,
    pub cab_wheel_airborne_13380: [i32; 2],
    pub cab_surface_grip_15280: [f32; 2],
    pub cab_wear_level_15560: i32,
    pub cab_wear_max_15564: i32,
    pub cab_steer_angle_13196: [f32; 2],
    pub cab_wheel_load_13128: [f32; 2],
    pub cab_wheel_hub_10976: [Vec3; 2],
    pub cab_steer_kick_15368: i32,
    pub cab_brake_15312: f32,
    pub cab_handbrake_15440: i32,
    pub cab_saved_wheels_4: [CabWheelSoundSample; 4],
    pub hit_slots: [VehicleHitSlot; VEHICLE_HIT_SLOTS],
}

/// Input header for retail `NetVehIn_Get` (`vehicle.cpp:14739`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NetVehInHeader {
    pub expected_non_player_size: usize,
    pub expected_player_size: usize,
    pub wheel_channels: usize,
    pub version_w20: usize,
    pub version_w22: u16,
    pub lamp_base_z: f32,
}

/// Unpacked result of retail `NetVehIn_Get` (`VehNetState::pod80..328`).
#[derive(Debug, Clone, PartialEq)]
pub struct NetVehUnpacked {
    pub flags_10164: u32,
    pub mode_10168: u8,
    pub steer_scale_10172: f32,
    pub kind_10176: Option<i32>,
    pub steer_10180: i8,
    pub wheel_ids_10181: [u8; MAX_WHEELS],
    pub wheel_angles_10192: [f32; MAX_WHEELS],
    pub dust_rumble_10224: [f32; MAX_WHEELS],
    pub lamp_flag_10274: [u8; 4],
    pub lamp_pos_z_10284: [f32; 4],
    pub lamp_dir_10332: [Vec3; 4],
    pub gear_10272: u8,
    pub lamp_mask_10273: u8,
    pub has_player_tail: bool,
    pub odo_10256: f32,
    pub speed_10260: f32,
    pub rpm_10264: f32,
    pub throttle_10268: f32,
    pub fuel_10380: f32,
    pub random_step_10384: i32,
    pub puncture_10388: i32,
    pub engine_state_10392: i32,
    pub auto_gearbox_10396: i32,
    pub gearbox_wear_10400: i32,
    pub brake_active_10404: i32,
    pub skid_10408: f32,
    pub skid_10412: f32,
}

/// Retail `NetVehIn_Get` (`vehicle.cpp:14739-14812`): unpacks 58-byte guest net packet
/// preserving exact 3-bit dust mask, `lamp_pos.z`, `z = 1.0 - sqrt(x^2+y^2)`, nibbles, and `kind <= 4`.
pub fn net_veh_in_get(hdr: &NetVehInHeader, packed: &[u8]) -> Result<NetVehUnpacked, String> {
    const NV_ANG_SCALE: f64 = f64::from_bits(0x3f59_251f_f843_357e);
    const NV_DUST_SCALE: f64 = f64::from_bits(0x3fc2_4924_9249_2492); // 1/7
    const NV_HEIGHT_SCALE: f64 = f64::from_bits(0x3f89_3b35_2540_c735);
    const NV_DIR_SCALE: f64 = f64::from_bits(0x3f80_2040_8102_0408); // 1/127
    const NV_SPD_SCALE: f64 = f64::from_bits(0x3fd9_1919_1919_1919);
    const NV_BYTE_NORM: f64 = f64::from_bits(0x3f70_1010_1010_1010); // 1/255

    if packed.len() < 10 {
        return Err("NetVehIn_Get: packet shorter than 10-byte header".to_string());
    }
    let fl = u32::from_le_bytes([packed[4], packed[5], packed[6], packed[7]]);
    let b28 = packed[8];
    let b29 = packed[9];
    let mode_10168 =
        (((fl & 512) != 0) as u8 * 4) + (((fl & 256) != 0) as u8 * 2) + (((fl >> 7) & 1) as u8);
    let steer_scale_10172 = (((b28 >> 3) as i32) << 2) as f32;
    let kind_raw = (b28 & 7) as i32;
    let kind_10176 = (kind_raw <= 4).then_some(kind_raw);
    let steer_10180 = b29 as i8;

    let mut wheel_ids = [0u8; MAX_WHEELS];
    let mut wheel_angles = [0.0f32; MAX_WHEELS];
    let mut dust_rumble = [0.0f32; MAX_WHEELS];
    let mut e = 10usize;
    let ch = hdr.wheel_channels.min(MAX_WHEELS);
    if e + ch * 3 + 1 + 4 + 8 + 1 > packed.len() {
        return Err("NetVehIn_Get: truncated wheel/lamp payload".to_string());
    }
    for c in 0..ch {
        wheel_ids[c] = packed[e];
        e += 1;
        let w = u16::from_le_bytes([packed[e], packed[e + 1]]) as u32;
        e += 2;
        wheel_angles[c] = (f64::from(w & 1023) * NV_ANG_SCALE) as f32;
        dust_rumble[c] = (f64::from((w >> 10) & 7) * NV_DUST_SCALE) as f32;
    }
    let mut lamp_flag = [0u8; 4];
    for (c, slot) in lamp_flag.iter_mut().enumerate() {
        *slot = u8::from((packed[e] & (1u8 << c)) != 0);
    }
    e += 1;
    let mut lamp_pos_z = [0.0f32; 4];
    for slot in &mut lamp_pos_z {
        *slot = (f64::from(hdr.lamp_base_z) - f64::from(packed[e]) * NV_HEIGHT_SCALE) as f32;
        e += 1;
    }
    let mut lamp_dir = [Vec3::ZERO; 4];
    for slot in &mut lamp_dir {
        let px = (f64::from(packed[e] as i8) * NV_DIR_SCALE) as f32;
        let py = (f64::from(packed[e + 1] as i8) * NV_DIR_SCALE) as f32;
        e += 2;
        let pz =
            (1.0 - (f64::from(py) * f64::from(py) + f64::from(px) * f64::from(px)).sqrt()) as f32;
        *slot = Vec3::new(px, py, pz);
    }
    let gear_10272 = packed[e] >> 4;
    let lamp_mask_10273 = packed[e] & 15;
    e += 1;

    if (fl & 1) == 0 {
        if e == hdr.version_w20 && e == hdr.expected_non_player_size {
            return Ok(NetVehUnpacked {
                flags_10164: fl,
                mode_10168,
                steer_scale_10172,
                kind_10176,
                steer_10180,
                wheel_ids_10181: wheel_ids,
                wheel_angles_10192: wheel_angles,
                dust_rumble_10224: dust_rumble,
                lamp_flag_10274: lamp_flag,
                lamp_pos_z_10284: lamp_pos_z,
                lamp_dir_10332: lamp_dir,
                gear_10272,
                lamp_mask_10273,
                has_player_tail: false,
                odo_10256: 0.0,
                speed_10260: 0.0,
                rpm_10264: 0.0,
                throttle_10268: 0.0,
                fuel_10380: 0.0,
                random_step_10384: 0,
                puncture_10388: 0,
                engine_state_10392: 0,
                auto_gearbox_10396: 0,
                gearbox_wear_10400: 0,
                brake_active_10404: 0,
                skid_10408: 0.0,
                skid_10412: 0.0,
            });
        }
        return Err(format!(
            "NetVehIn_Get: non-player size mismatch e={e} w20={} expected={}",
            hdr.version_w20, hdr.expected_non_player_size
        ));
    }

    if e + 10 > packed.len() {
        return Err("NetVehIn_Get: truncated player tail".to_string());
    }
    let speed_10260 = (f64::from(packed[e]) * NV_SPD_SCALE) as f32;
    let odo_10256 = (i32::from(u16::from_le_bytes([packed[e + 1], packed[e + 2]])) * 100) as f32;
    let rpm_10264 = (f64::from(packed[e + 3]) * NV_SPD_SCALE) as f32;
    let throttle_10268 = (f64::from(packed[e + 4]) * NV_BYTE_NORM) as f32;
    let fuel_10380 = (f64::from(packed[e + 5]) * NV_BYTE_NORM) as f32;
    let f = packed[e + 6];
    let random_step_10384 = i32::from(f & 1);
    let puncture_10388 = i32::from((f >> 1) & 1);
    let engine_state_10392 = i32::from((f >> 2) & 7);
    let auto_gearbox_10396 = i32::from((f >> 5) & 1);
    let gearbox_wear_10400 = i32::from(f >> 6);
    let brake_active_10404 = i32::from(packed[e + 7] & 1);
    let skid_10408 = (f64::from(packed[e + 8]) * NV_BYTE_NORM) as f32;
    let skid_10412 = (f64::from(packed[e + 9]) * NV_BYTE_NORM) as f32;
    e += 10;

    if hdr.expected_player_size > hdr.version_w20 {
        return Err(format!(
            "NetVehIn_Get: player size {} > w20 {}",
            hdr.expected_player_size, hdr.version_w20
        ));
    }
    if e <= 58 && e == hdr.expected_player_size {
        return Ok(NetVehUnpacked {
            flags_10164: fl,
            mode_10168,
            steer_scale_10172,
            kind_10176,
            steer_10180,
            wheel_ids_10181: wheel_ids,
            wheel_angles_10192: wheel_angles,
            dust_rumble_10224: dust_rumble,
            lamp_flag_10274: lamp_flag,
            lamp_pos_z_10284: lamp_pos_z,
            lamp_dir_10332: lamp_dir,
            gear_10272,
            lamp_mask_10273,
            has_player_tail: true,
            odo_10256,
            speed_10260,
            rpm_10264,
            throttle_10268,
            fuel_10380,
            random_step_10384,
            puncture_10388,
            engine_state_10392,
            auto_gearbox_10396,
            gearbox_wear_10400,
            brake_active_10404,
            skid_10408,
            skid_10412,
        });
    }
    Err(format!(
        "NetVehIn_Get: player size mismatch e={e} expected={}",
        hdr.expected_player_size
    ))
}

impl VehicleFleet {
    // --- Direct Rust AI-Bridge Vehicle Queries (eliminating `TruckHost` FFI callbacks in Cutover 2) ---

    /// Retail `Vehicle_Exists(res_id)` (`effects.cpp:637`): true when a live vehicle has `resource_id == res_id`.
    #[must_use]
    pub fn vehicle_exists_by_res_id(&self, res_id: i32) -> bool {
        self.find_by_resource_id(res_id).is_some()
    }

    /// Retail `Vehicle_Value4cd730(res_id)` (`effects.cpp:2370`):
    /// returns `Car_VGetHealth` (`car_health_555500`) for a live vehicle, or falls back to
    /// `CarSpawnDesc::f244` (`VehicleResDesc300` offset 244) from `host.read_resource_entry`.
    #[must_use]
    pub fn vehicle_value_by_res_id<H: VehicleHost>(
        &self,
        res_id: i32,
        fleet: &MoverFleet,
        cabs: &CabFleet,
        host: &H,
    ) -> f64 {
        if let Some(id) = self.find_by_resource_id(res_id) {
            return self.car_health_555500(id, fleet, cabs);
        }
        let Some((_, raw)) = host.read_resource_entry(res_id) else {
            return 0.0;
        };
        if raw.len() < 248 {
            return 0.0;
        }
        f64::from(f32::from_le_bytes([raw[244], raw[245], raw[246], raw[247]]))
    }

    // --- Presentation Snapshots & Event Consumers (`Car_Draw`, `Car_LampShadows`, `Vehicle_Sounds`) ---

    /// Helper matching `Player_Value156` (`AiWorld::player_company_logo`) without host diagnostics.
    #[inline]
    fn player_logo_156(ai: &AiWorld, pl: Option<PlayerId>) -> i32 {
        let Some(pid) = pl else {
            return -1;
        };
        let Some(p) = ai.players.get(&pid) else {
            return -1;
        };
        if let Some(boss_id) = p.boss.id {
            return ai.players.get(&boss_id).map_or(-1, |boss| boss.logo_idx);
        }
        if p.hired_drivers.is_empty() {
            return -1;
        }
        p.logo_idx
    }

    /// Builds read-only `VehicleDrawSnapshot` for Stage-4c C++ `Car_Draw` / `CarPart_Draw` / `Car_Lamps` / `Vehicle_SetLightSwitches`.
    #[must_use]
    pub fn draw_snapshot(
        &self,
        id: TruckCarId,
        frame_dt: f32,
        fleet: &MoverFleet,
        cabs: &CabFleet,
        ai: &AiWorld,
    ) -> Option<VehicleDrawSnapshot> {
        let v = self.get(id)?;
        let body = fleet.get(v.body);
        let cab = v.cab.and_then(|c| cabs.get(c));
        let mut damage_steps = [0i32; 9];
        if let Some(b) = body {
            for (i, slot) in b.damage_slots.iter().take(9).enumerate() {
                damage_steps[i] = slot.progress.step;
            }
        }
        let trailer_player = v
            .hitch_partner
            .and_then(|tid| self.get(tid))
            .and_then(|tv| tv.player);
        let can_sleep = self.car_can_sleep(id, fleet, cabs, frame_dt);
        let working_order = self.car_working_order(id, fleet);
        Some(VehicleDrawSnapshot {
            car_type: v.car_type,
            sub_model: v.sub_model_20396,
            i9548: v.i9548,
            hidden_flag_9616: v.hidden_flag_9616,
            draw_guard_3572: v.draw_guard_3572,
            in_mode: v.in_mode_10924,
            net_slave: body.map_or(0, |b| b.item.net_slave_372),
            net_mode: v.net_mode_10168,
            net_steer: v.net_steer_10180,
            wheel_count: v.wheel_count_10424,
            driven_wheels: v.driven_wheels_10428,
            lamp_shadow_dirty: v.lamp_shadow_dirty_10580,
            has_trailer: v.hitch_partner.is_some(),
            has_player: v.player.is_some(),
            has_cab: cab.is_some(),
            can_sleep,
            body_flag_1204: body.map_or(0, |b| b.item.flag_1204),
            player_value_156: Self::player_logo_156(ai, v.player),
            trailer_player_value_156: Self::player_logo_156(ai, trailer_player),
            rock_x: v.rock_x_20308,
            rock_y: v.rock_y_20312,
            siren_phase: v.siren_phase_20512,
            beacon_angle: v.beacon_angle_20516,
            siren_active: v.siren_active_20520,
            extra_switch_state_21348: v.ramps_21152[3].range,
            copter_id: v.copter,
            working_order,
            cab_light_switch: v.cab_light_switch_20500,
            extra_switch: v.extra_switch_20504,
            body_room: body.map_or(HostNodeHandle::NULL, |b| b.item.room),
            body_pos536: body.map_or([0.0; 3], |b| b.pos536()),
            sync_flags_20900: v.sync_flags_20900,
            sync_flags_20920: v.sync.flags_20920,
            sync_light_20856: v.sync_light_20856,
            sync_light_20860: v.sync_light_20860,
            sync_lights_night: v.sync_lights_night_20916,
            sync_siren: v.sync_siren_20924,
            cab_mode_9784: cab.map_or(0, |c| c.substep.mode_9784),
            cab_hitch_mode_10104: cab.map_or(0, |c| c.engine.hitch_mode_10104),
            wheel_mats: v.wheel_mats_9652,
            net_wheel_ids: v.net_wheel_ids_10181,
            net_wheel_angles: v.net_wheel_angles_10192,
            susp_scale_10584: v.susp_travel_10584,
            wheel_part_wear_21120: v.i21120,
            cab_v10880: cab.map_or([Vec3::ZERO; MAX_WHEELS], |c| c.snap.saved_hubs_10880),
            damage_steps,
        })
    }

    /// Updates `lamp_shadow_dirty_10580` and/or `draw_guard_3572` from C++ `Car_Draw`.
    pub fn set_draw_flags(
        &mut self,
        id: TruckCarId,
        set_lamp_shadow_dirty: bool,
        draw_guard: Option<i32>,
    ) {
        if let Some(v) = self.get_mut(id) {
            if set_lamp_shadow_dirty {
                v.lamp_shadow_dirty_10580 = 1;
            }
            if let Some(dg) = draw_guard {
                v.draw_guard_3572 = dg;
            }
        }
    }

    /// Clears `sync_siren_20924` (`CarPart_Draw:2811`) when working order drops below threshold.
    pub fn clear_sync_siren(&mut self, id: TruckCarId) {
        if let Some(v) = self.get_mut(id) {
            v.sync_siren_20924 = 0;
        }
    }

    /// Advances `effect_21568` flash (`Lamp_Flash(body, mode)` called by `Car_Effects:6480`).
    /// Returns the world flash position for `Effect_Start4d9460` when the flash fires.
    pub fn trigger_effect_flash(
        &mut self,
        id: TruckCarId,
        mode: i32,
        single_player: bool,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
    ) -> Option<Vec3> {
        let (car_type, body_id) = {
            let v = self.get_mut(id)?;
            if v.effect_21568.flash_stage_0 >= mode {
                return None;
            }
            v.effect_21568.flash_stage_0 = mode;
            (v.car_type, v.body)
        };
        let local = catalog
            .types
            .get(car_type as usize)
            .map_or([0.0; 3], |rec| rec.cam_lamp_vecs_1856[4]);
        let world_pos = fleet.get(body_id).map(|b| {
            let m = &b.item.mat692.m;
            let w = Vec3::new(
                (f64::from(m[6]) * f64::from(local[2])
                    + f64::from(m[3]) * f64::from(local[1])
                    + f64::from(m[0]) * f64::from(local[0])
                    + f64::from(m[9])) as f32,
                (f64::from(m[7]) * f64::from(local[2])
                    + f64::from(m[4]) * f64::from(local[1])
                    + f64::from(m[1]) * f64::from(local[0])
                    + f64::from(m[10])) as f32,
                (f64::from(m[8]) * f64::from(local[2])
                    + f64::from(m[5]) * f64::from(local[1])
                    + f64::from(m[2]) * f64::from(local[0])
                    + f64::from(m[11])) as f32,
            );
            let m1 = b.active_matrix();
            let n = &m1.m;
            Vec3::new(
                (f64::from(w.z) * f64::from(n[6])
                    + f64::from(w.y) * f64::from(n[3])
                    + f64::from(w.x) * f64::from(n[0])
                    + f64::from(n[9])) as f32,
                (f64::from(w.z) * f64::from(n[7])
                    + f64::from(w.y) * f64::from(n[4])
                    + f64::from(w.x) * f64::from(n[1])
                    + f64::from(n[10])) as f32,
                (f64::from(w.z) * f64::from(n[8])
                    + f64::from(w.y) * f64::from(n[5])
                    + f64::from(w.x) * f64::from(n[2])
                    + f64::from(n[11])) as f32,
            )
        })?;
        if single_player {
            let mut step = -0.4_f32;
            let _ = self.vehicle_lower_step(id, &mut step, fleet, cabs, catalog);
        }
        Some(world_pos)
    }

    /// Builds read-only `VehicleLampSnapshot` for Stage-4c C++ `Car_LampShadows` / `Car_Effects`.
    #[must_use]
    pub fn lamp_snapshot(
        &self,
        id: TruckCarId,
        fleet: &MoverFleet,
        cabs: &CabFleet,
        weather: &WeatherRuntime,
    ) -> Option<VehicleLampSnapshot> {
        let v = self.get(id)?;
        let body = fleet.get(v.body)?;
        let cab = v.cab.and_then(|c| cabs.get(c));
        let mut damage_steps = [0i32; 9];
        for (i, slot) in body.damage_slots.iter().take(9).enumerate() {
            damage_steps[i] = slot.progress.step;
        }
        let mut shadow_pts_3848 = [Vec3::ZERO; 4];
        for (i, p) in body.active_pts.iter().take(4).enumerate() {
            shadow_pts_3848[i] = v3(*p);
        }
        let mut cab_saved_wheels = [CabWheelLampSample::default(); MAX_WHEELS];
        if let Some(c) = cab {
            for (dst, sw) in cab_saved_wheels
                .iter_mut()
                .zip(c.wheels.saved_wheels.iter())
            {
                let (has_mat, k0, k1) = match sw.query.material {
                    Some(m) => (true, m.kind0, m.kind1),
                    None => (false, 0, 0),
                };
                *dst = CabWheelLampSample {
                    touching: sw.touching,
                    flags26: sw.flags26,
                    hit_obj: sw.hit_obj,
                    hit_node: sw.query.hit_node,
                    shape_handle: sw.query.shape_handle,
                    shape_index: sw.query.shape_index,
                    point: sw.query.point,
                    normal: sw.query.normal,
                    rel_mat: sw.query.rel_mat,
                    has_material: has_mat,
                    mat_kind0: k0,
                    mat_kind1: k1,
                };
            }
        }
        let (effect_curve_amp, effect_curve_out, effect_curve_val) =
            car_effect_curve(v.effect_21568.elapsed_8, v.effect_21568.state_10176);
        Some(VehicleLampSnapshot {
            car_type: v.car_type,
            i9548: v.i9548,
            hidden_flag_9616: v.hidden_flag_9616,
            in_mode: v.in_mode_10924,
            net_slave: body.item.net_slave_372,
            net_flags_10164: v.net_flags_10164,
            driven_wheels: v.driven_wheels_10428,
            room: body.item.room,
            mat500: body.item.mat500,
            prev_mat_548: body.item.mat548,
            mat692: body.item.mat692,
            vel: body.item.vel,
            shadow_pts_3848,
            lamp_mask: v.lamp_mask_10273,
            lamp_flag: v.lamp_flag_10274,
            lamp_pos: v.lamp_pos_10284,
            lamp_dir: v.lamp_dir_10332,
            lamp_flicker_phase: v.lamp_flicker_phase_20456,
            wl_20400: v.lamp_wheel_idx_20400,
            sync_light_20856: v.sync_light_20856,
            sync_light_20860: v.sync_light_20860,
            sync_flags_20900: v.sync_flags_20900,
            sync_flags_20920: v.sync.flags_20920,
            sync_lights_night: v.sync_lights_night_20916,
            effect_active: v.effect_21568.active_0,
            effect_state: v.effect_21568.state_10176,
            effect_timer: v.effect_21568.timer_4,
            effect_curve_val,
            effect_curve_amp,
            effect_curve_out,
            has_cab: cab.is_some(),
            cab_mode_9784: cab.map_or(0, |c| c.substep.mode_9784),
            cab_tipped: cab.map_or(0, |c| c.snap.tipped_13124),
            cab_wheel_count_13120: cab.map_or(0, |c| c.snap.wheel_count_copy_13120),
            cab_fwd_speed_13104: cab.map_or(0.0, |c| c.snap.saved_fwd_speed_13104),
            cab_up_v11072: cab.map_or(AXIS_Z, |c| c.snap.saved_ground_normal_11072),
            cab_saved_wheels,
            dust_rumble_10224: v.dust_rumble_10224,
            weather_hour: weather.active_hour(),
            weather_stillness: weather.active_stillness(),
            damage_steps,
        })
    }

    /// Updates `lamp_flicker_phase_20456[idx]` (written by C++ `Car_LampShadows:10225-10231`).
    pub fn set_lamp_flicker_phase(&mut self, id: TruckCarId, lamp_idx: usize, phase: f64) {
        if lamp_idx < 4
            && let Some(v) = self.get_mut(id)
        {
            v.lamp_flicker_phase_20456[lamp_idx] = phase;
        }
    }

    /// Builds read-only `VehicleSoundSnapshot` for Stage-4c/4d C++ `Vehicle_Sounds`.
    #[must_use]
    pub fn sound_snapshot(
        &self,
        id: TruckCarId,
        fleet: &MoverFleet,
        cabs: &CabFleet,
        catalog: &CarCatalog,
    ) -> Option<VehicleSoundSnapshot> {
        let v = self.get(id)?;
        let body = fleet.get(v.body)?;
        let cab = v.cab.and_then(|c| cabs.get(c));

        // Retail `Vehicle_Sounds:9005-9024`: up to 1 copter (`i9548 == 5`) + 2 moving cars.
        let mut nearby_copter_id: Option<TruckCarId> = None;
        let mut nearby_copter_pos = [0.0f32; 3];
        let mut nearby_cars = [NearbyCarSoundSlot::default(); 2];
        let mut near_cnt = 0usize;
        for &slot in &body.item.contact_slots {
            let Some(other_mover) = slot else {
                continue;
            };
            let Some(ob) = fleet.get(other_mover) else {
                continue;
            };
            if ob.item.body_type_392 != 2 || ob.scenery.slot_3568 != 2 {
                continue;
            }
            let Some(oc) = self.find_by_body(other_mover) else {
                continue;
            };
            let Some(ov) = self.get(oc) else {
                continue;
            };
            let pos = [
                ob.item.saved_mat_3336.m[9],
                ob.item.saved_mat_3336.m[10],
                ob.item.saved_mat_3336.m[11],
            ];
            if nearby_copter_id.is_none() && ov.i9548 == 5 {
                nearby_copter_id = Some(oc);
                nearby_copter_pos = pos;
            }
            if ov.i9548 != 3 && ov.i9548 != 4 && nearby_copter_id != Some(oc) && near_cnt < 2 {
                nearby_cars[near_cnt] = NearbyCarSoundSlot {
                    present: true,
                    i9548: ov.i9548,
                    mass_3268: ob.item.mass_3268,
                    mat3336_pos: pos,
                };
                near_cnt += 1;
                if near_cnt == 2 {
                    break;
                }
            }
        }

        let mut cab_saved_wheels_4 = [CabWheelSoundSample::default(); 4];
        if let Some(c) = cab {
            for (dst, sw) in cab_saved_wheels_4
                .iter_mut()
                .zip(c.wheels.saved_wheels.iter().take(4))
            {
                let (has_mat, k0, k1) = match sw.query.material {
                    Some(m) => (true, m.kind0, m.kind1),
                    None => (false, 0, 0),
                };
                *dst = CabWheelSoundSample {
                    touching: sw.touching,
                    normal: sw.normal,
                    has_material: has_mat,
                    mat_kind0: k0,
                    mat_kind1: k1,
                };
            }
        }

        let type_mass_96 = car_type_record(catalog, v.car_type).map_or(0.0, |r| r.mass_96);

        Some(VehicleSoundSnapshot {
            car_type: v.car_type,
            has_cab: cab.is_some(),
            in_mode: v.in_mode_10924,
            radar_active_21504: v.ramps_21152[6].range,
            extra_switch_state_21348: v.ramps_21152[3].range,
            type_mass_96,
            speed_20960: v.speed_20960,
            launch_speed_20964: v.launch_speed_20964,
            rpm_20968: v.rpm_20968,
            rpm2_20972: v.rpm2_20972,
            torque_rpm_20976: v.torque_rpm_20976,
            odo_20980: v.odo_20980,
            throttle_20984: v.throttle_20984,
            fuel_20988: v.fuel_20988,
            wear_20992: v.wear_20992,
            gear_20996: v.gear_20996,
            flag_21000: v.flag_21000,
            random_step_21004: v.random_step_21004,
            puncture_21008: v.puncture_21008,
            engine_state_21012: v.engine_state_21012,
            gearbox_wear_21016: v.gearbox_wear_21016,
            brake_active_21020: v.flag_21020,
            auto_gearbox_21024: v.auto_21024,
            flag_21028: v.flag_21028,
            skid_21032: v.skid_21032,
            skid_21036: v.skid_21036,
            player_dist_20952: v.sync.player_dist_20952,
            sync_siren_20924: v.sync_siren_20924,
            sync_flags_20900: v.sync_flags_20900,
            body_vel: body.item.vel,
            body_pos: body.pos536(),
            body_mass_3268: body.item.mass_3268,
            body_flags_3464: body.item.step_flags_3464,
            body_mat_3336: body.item.saved_mat_3336,
            body_inv_mat_3384: body.item.saved_inv_3384,
            body_mat500: body.active_matrix(),
            body_mat548: body.item.mat548,
            body_mat644: body.item.mat644,
            nearby_copter_present: nearby_copter_id.is_some(),
            nearby_copter_pos,
            nearby_cars,
            cab_proj_speed_13100: cab.map_or(0.0, |c| c.snap.saved_proj_speed_13100),
            cab_fwd_speed_13104: cab.map_or(0.0, |c| c.snap.saved_fwd_speed_13104),
            cab_speed_13096: cab.map_or(0.0, |c| c.snap.saved_speed_13096),
            cab_wheel_count: cab.map_or(0, |c| c.snap.wheel_count_copy_13120),
            cab_tipped: cab.map_or(0, |c| c.snap.tipped_13124),
            cab_all_airborne: cab.map_or(0, |c| c.snap.saved_all_airborne_13412),
            cab_steer_wear_15512: cab.map_or(0, |c| c.snap.steer_wear_15512),
            cab_in_water: cab.map_or(0, |c| c.snap.in_water_15436),
            cab_water_depth: cab.map_or(0.0, |c| c.snap.water_depth_15432),
            cab_flags_9990: cab.map_or(0, |c| c.engine.cruise_9990 as i16),
            cab_wheel_airborne_13380: cab.map_or([0; 2], |c| {
                [
                    c.snap.saved_airborne_13380[0],
                    c.snap.saved_airborne_13380[1],
                ]
            }),
            cab_surface_grip_15280: cab.map_or([0.5; 2], |c| {
                [
                    c.wheels.saved_surface_grip_15280[0],
                    c.wheels.saved_surface_grip_15280[1],
                ]
            }),
            cab_wear_level_15560: cab.map_or(0, |c| c.wear.wear_ramps[2].level),
            cab_wear_max_15564: cab.map_or(0, |c| c.wear.wear_ramps[2].max_level),
            cab_steer_angle_13196: cab.map_or([0.0; 2], |c| {
                [
                    c.snap.saved_slip_angle_13196[0],
                    c.snap.saved_slip_angle_13196[1],
                ]
            }),
            cab_wheel_load_13128: cab.map_or([0.0; 2], |c| {
                [c.snap.saved_spring_13128[0], c.snap.saved_spring_13128[1]]
            }),
            cab_wheel_hub_10976: cab.map_or([Vec3::ZERO; 2], |c| {
                [
                    c.snap.saved_local_hubs_10976[0],
                    c.snap.saved_local_hubs_10976[1],
                ]
            }),
            cab_steer_kick_15368: cab.map_or(0, |c| c.snap.hit_steer_15368),
            cab_brake_15312: cab.map_or(0.0, |c| c.snap.saved_brake_15312),
            cab_handbrake_15440: cab.map_or(0, |c| c.snap.brake_active_15440),
            cab_saved_wheels_4,
            hit_slots: v.hit_slots,
        })
    }

    /// Retail `Fx_VehicleNear` (`effects.cpp:3165`): whether any police helicopter or kind-5
    /// police vehicle is within 200.0 units of `(x, y, z)`.
    #[must_use]
    pub fn fx_vehicle_near(&self, pos: Vec3, fleet: &MoverFleet, ai: &AiWorld) -> bool {
        for car_id in self.iter_active() {
            let Some(v) = self.get(car_id) else {
                continue;
            };
            let Some(body) = fleet.get(v.body) else {
                continue;
            };
            let m = body.active_matrix();
            let d = Vec3::new(pos.x - m.m[9], pos.y - m.m[10], pos.z - m.m[11]);
            if le_or_unordered(d.length(), 200.0) {
                if v.copter.is_some() {
                    return true;
                }
                if let Some(pl) = v.player
                    && ai.player_kind(pl) == 5
                {
                    return true;
                }
            }
        }
        false
    }

    /// Synchronizes both `CarModelRuntime` and computed `CarTypeRecord` wheel counts/mounts
    /// at the end of `CarTypes_FindParts` (`vehicle.cpp:5277`).
    #[allow(clippy::too_many_arguments)]
    pub fn sync_car_model_and_type(
        &mut self,
        type_idx: usize,
        model: CarModelRuntime,
        wheel_count_2144: i32,
        total_wheel_count_2148: i32,
        wheel_mounts_424: [[f32; 3]; 8],
        spare_wheel_mounts_520: [[f32; 3]; 8],
        catalog: &mut CarCatalog,
    ) {
        self.ensure_car_model_capacity(type_idx + 1);
        if let Some(slot) = self.car_models.get_mut(type_idx) {
            *slot = model;
        }
        if let Some(rec) = catalog.types.records.get_mut(type_idx) {
            rec.wheel_count_2144 = wheel_count_2144;
            rec.total_wheel_count_2148 = total_wheel_count_2148;
            rec.wheel_mounts_424 = wheel_mounts_424;
            rec.spare_wheel_mounts_520 = spare_wheel_mounts_520;
        }
    }

    /// Consumes per-frame sound side effects written by `Vehicle_Sounds` (`vehicle.cpp:8965,9519,9671`):
    /// clears `sync.player_dist_20952` and clears `hit_slots[i].active` for `consumed_hit_mask` bits.
    pub fn consume_sound_frame_events(
        &mut self,
        id: TruckCarId,
        clear_player_dist: bool,
        consumed_hit_mask: u32,
    ) {
        let Some(v) = self.get_mut(id) else {
            return;
        };
        if clear_player_dist {
            v.sync.player_dist_20952 = 0.0;
        }
        for (i, slot) in v.hit_slots.iter_mut().enumerate() {
            if (consumed_hit_mask & (1u32 << i)) != 0 {
                slot.active = 0;
            }
        }
    }
}
