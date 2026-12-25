//! King of the Road: Enhanced wire-compatible multiplayer world synchronization,
//! guest pose interpolation, `NetVehIn` wire codec, Truckball state, and scoreboard
//! aggregation for [`crate::native_host::NativeWorldHost`].

use std::collections::{BTreeMap, VecDeque};

use openkor_ai::AiWorld;
use openkor_math::Mat3x4;
use openkor_net::inet_message::InetMessage;
use openkor_net::records::{MAX_LOBBY_PLAYERS, MAX_NICK_BYTES};
use openkor_net::session::DEFAULT_SEND_RATE_HZ;

use crate::catalog::{CarCatalog, TrashBoxKind};
use crate::host::{HostNodeHandle, SceneQueryKind, TruckHost};
use crate::ids::{ModelId, MoverId, TruckCarId};

/// 11 multiplayer tractors (`MenuMultiplayer.cpp:27-36`).
pub const MP_VEHICLE_COUNT: usize = 11;
pub const MP_COLOR_COUNT: usize = 4;

pub const MP_CAR_PREFIXES: [&str; MP_VEHICLE_COUNT] = [
    "PETERBILT_TRACTOR",
    "MERCEDES_TRACTOR",
    "FREIGHTLINER_TRACTOR",
    "VOLVO_TRACTOR",
    "SCANIA_TRACTOR",
    "ZIL_TRACTOR",
    "DAF_TRACTOR",
    "KAMAZ_TRACTOR",
    "RENAULT_TRACTOR",
    "KENWORTH_TRACTOR",
    "MACK_TRACTOR",
];

pub const MP_TECH_PREFIXES: [&str; MP_VEHICLE_COUNT] = [
    "Peterbilt",
    "Mercedes",
    "Freightliner",
    "Volvo",
    "Scania",
    "Zil",
    "Daf",
    "Kamaz",
    "Renault",
    "Kenworth",
    "Mack",
];

pub const TRUCKBALL_BALL_VR_ID: i32 = 251_000;
pub const TRUCKBALL_LAMP_BLINK_SECS: f64 = 2.0;

pub const NET_VEH_FORMAT_VERSION: u16 = 1;
pub const NET_VEH_MAX_SIZE: usize = 58;
pub const NET_VEH_FLAG_FULL_PACKET: i32 = 1;
pub const NET_VEH_FLAG_COLLISION_DETAIL_MASK: i32 = 0x380;
pub const NET_VEH_FLAG_COLLISION_DETAIL_SHIFT: u32 = 7;

const NET_POSE_SNAP_DISTANCE: f32 = 20.0;
const NET_POSE_MIN_STEP_MS: f64 = 5.0;
const NET_POSE_MAX_STEP_MS: f64 = 250.0;

/// Retail `MenuHost::RaceType` (`0` Ring, `1` Trial, `2` Truckball).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MultiplayerRaceType {
    Circuit = 0,
    Trial = 1,
    Truckball = 2,
}

impl MultiplayerRaceType {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Circuit,
            1 => Self::Trial,
            _ => Self::Truckball,
        }
    }

    pub fn scene_subdir(self) -> &'static str {
        match self {
            Self::Circuit => "MENV/",
            Self::Trial => "MTR/",
            Self::Truckball => "MTB/",
        }
    }

    pub fn init_module(self) -> &'static str {
        match self {
            Self::Circuit => "dr",
            Self::Trial => "tr",
            Self::Truckball => "tb",
        }
    }
}

/// Configuration for [`crate::native_host::NativeWorldHost::start_multiplayer_game`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiplayerStartConfig {
    pub is_host: bool,
    pub race_type: MultiplayerRaceType,
    pub arcade: bool,
    pub traffic_pct: u8,
    pub weather_pct: u8,
    pub day_pct: u8,
    pub driver_name: String,
    pub selected_vehicle: usize,
    pub selected_color: usize,
    pub local_player_index: u8,
    pub lobby_slot: u8,
    pub players_count: u8,
    pub lobby_nicknames: Vec<String>,
    pub local_transport_id: u32,
    pub remote_transport_ids: Vec<u32>,
    /// Optional `transport_player_id -> lobby_slot` map seeded from `NetSession::peer_lobby_slots()`
    /// on host launch so mid-load disconnects still clear the departed slot.
    pub peer_slots: BTreeMap<u32, u8>,
    pub send_rate_hz: u32,
}

impl Default for MultiplayerStartConfig {
    fn default() -> Self {
        Self {
            is_host: true,
            race_type: MultiplayerRaceType::Circuit,
            arcade: false,
            traffic_pct: 50,
            weather_pct: 60,
            day_pct: 50,
            driver_name: "Player".to_owned(),
            selected_vehicle: 0,
            selected_color: 0,
            local_player_index: 0,
            lobby_slot: 0,
            players_count: 1,
            lobby_nicknames: vec!["Player".to_owned()],
            local_transport_id: 1,
            remote_transport_ids: Vec::new(),
            peer_slots: BTreeMap::new(),
            send_rate_hz: DEFAULT_SEND_RATE_HZ,
        }
    }
}

/// Retail `BuildMpCarResourceName` (`MenuMultiplayer.cpp:43-46`): 1-based color suffix.
pub fn build_mp_car_resource_name(selected_vehicle: usize, selected_color: usize) -> String {
    let v = selected_vehicle % MP_VEHICLE_COUNT;
    let c = (selected_color % MP_COLOR_COUNT) + 1;
    format!("{}{c}", MP_CAR_PREFIXES[v])
}

/// Retail `FindTechIndexByMpCarPrefix` (`MenuMultiplayer.cpp:49-58`).
pub fn find_tech_index_by_mp_prefix(catalog: &CarCatalog, selected_vehicle: usize) -> usize {
    let prefix = MP_TECH_PREFIXES[selected_vehicle % MP_VEHICLE_COUNT];
    let count = catalog.types.active_count();
    catalog.types.records[..count]
        .iter()
        .position(|t| t.name_698166.eq_ignore_ascii_case(prefix))
        .unwrap_or(0)
}

/// Exact retail `NetItem::RegisterOnNet` ID formula (`NetItem.cpp:95-96`).
pub fn compute_vr_net_id(vr_index: i32) -> i32 {
    (vr_index * 5 + 500_000) * 2
}

/// Exact retail `MovingItem::InitPhysics` (`MovingBox.cpp:918`): `mNetMessageId = net_id + 3`.
pub fn net_command_id(net_id: i32) -> i32 {
    net_id.wrapping_add(3)
}

/// Checked variant for untrusted wire IDs.
pub fn checked_net_command_id(net_id: i32) -> Option<i32> {
    net_id.checked_add(3)
}

fn all_finite(vals: &[f32]) -> bool {
    vals.iter().all(|v| v.is_finite())
}

/// Smooth guest pose interpolation matching King Enhanced `SyncGame::NetPoseTrack`
/// (`SyncGame.cpp:312-435`): `20 m` snap, `5..=250 ms` duration, wrapped Euler lerp,
/// plus EMA step/jitter smoothing and burst retargeting so Wi-Fi jitter does not snap or stall.
#[derive(Debug, Clone)]
pub struct NetPoseTrack {
    pub from: [f32; 6],
    pub to: [f32; 6],
    pub shown: [f32; 6],
    pub has_shown: bool,
    pub start_ms: f64,
    pub duration_ms: f64,
    pub arrival_ms: f64,
    pub smoothed_step_ms: f64,
    pub jitter_ms: f64,
    pub active: bool,
}

impl Default for NetPoseTrack {
    fn default() -> Self {
        Self {
            from: [0.0; 6],
            to: [0.0; 6],
            shown: [0.0; 6],
            has_shown: false,
            start_ms: 0.0,
            duration_ms: 0.0,
            arrival_ms: 0.0,
            smoothed_step_ms: 0.0,
            jitter_ms: 0.0,
            active: false,
        }
    }
}

impl NetPoseTrack {
    /// Queues a newly arrived wire pose `[x, y, z, rZ, rY, rX]`.
    /// Returns `true` if smooth interpolation is active, `false` if caller should snap directly.
    pub fn queue(&mut self, current_pose: [f32; 6], target_pose: [f32; 6], now_ms: f64) -> bool {
        if !all_finite(&current_pose) || !all_finite(&target_pose) || !now_ms.is_finite() {
            self.active = false;
            return false;
        }
        let had_arrival = self.arrival_ms > 0.0;
        let last_step = if had_arrival {
            now_ms - self.arrival_ms
        } else {
            0.0
        };
        self.arrival_ms = now_ms;
        if !self.has_shown {
            self.shown = current_pose;
            self.has_shown = true;
        }
        let dx = target_pose[0] - self.shown[0];
        let dy = target_pose[1] - self.shown[1];
        let dz = target_pose[2] - self.shown[2];
        let dist = (dx * dx + dy * dy + dz * dz).sqrt();
        if !dist.is_finite()
            || !had_arrival
            || last_step < 0.0
            || last_step > NET_POSE_MAX_STEP_MS
            || dist > NET_POSE_SNAP_DISTANCE
        {
            self.shown = target_pose;
            self.smoothed_step_ms = 0.0;
            self.jitter_ms = 0.0;
            self.active = false;
            return false;
        }
        // Multiple packets drained in the same sim tick (`last_step == 0.0`) smoothly retarget
        // rather than teleport-snapping the guest truck.
        if last_step > 0.0 {
            if self.smoothed_step_ms <= 0.0 {
                self.smoothed_step_ms = last_step;
                self.jitter_ms = 0.0;
            } else {
                let dev = (last_step - self.smoothed_step_ms).abs();
                self.smoothed_step_ms = self.smoothed_step_ms * 0.75 + last_step * 0.25;
                self.jitter_ms = self.jitter_ms * 0.75 + dev * 0.25;
            }
        }
        let target_dur = if self.smoothed_step_ms > 0.0 {
            self.smoothed_step_ms + self.jitter_ms
        } else {
            self.duration_ms
        };
        self.from = self.shown;
        self.to = target_pose;
        self.start_ms = now_ms;
        self.duration_ms = target_dur.clamp(NET_POSE_MIN_STEP_MS, NET_POSE_MAX_STEP_MS);
        self.active = true;
        true
    }

    /// Evaluates the interpolated pose at `now_ms`. Returns `Some(pose)` while active.
    pub fn advance(&mut self, now_ms: f64) -> Option<[f32; 6]> {
        if !self.active {
            return None;
        }
        let t = ((now_ms - self.start_ms) / self.duration_ms).clamp(0.0, 1.0) as f32;
        let mut pose = [0.0f32; 6];
        for i in 0..3 {
            pose[i] = self.from[i] + (self.to[i] - self.from[i]) * t;
        }
        for i in 3..6 {
            pose[i] = blend_net_angle(self.from[i], self.to[i], t);
        }
        self.shown = pose;
        if t >= 1.0 {
            self.active = false;
        }
        Some(pose)
    }
}

fn blend_net_angle(from: f32, to: f32, t: f32) -> f32 {
    if !from.is_finite() || !to.is_finite() || !t.is_finite() {
        return 0.0;
    }
    let raw = f64::from(to) - f64::from(from);
    let d = (raw + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
    (f64::from(from) + d * f64::from(t)) as f32
}

/// Exact King Enhanced `NetVehIn` wire snapshot (`NetVehIn.h`, `NetVehIn.cpp:26-292`).
#[derive(Debug, Clone, PartialEq)]
pub struct NetVehInSnapshot {
    pub wheel_count: usize,
    pub flags: i32,
    pub collision_detail: u8,
    pub fire_state: u8,
    pub fire_elapsed: f32,
    pub steer_byte: i8,
    pub susp_travel_byte: [u8; 8],
    pub wheel_spin_angle: [f32; 8],
    pub wheel_shake: [f32; 8],
    pub support_on_solid: [u8; 4],
    pub contact_ref_z: f32,
    pub contact_z: [f32; 4],
    pub contact_normals: [[f32; 3]; 4],
    pub gear_index: u8,
    pub contact_mask: u8,
    // Full-packet player tail (`flags & 1 != 0`)
    pub speed: f32,
    pub odometer: f32,
    pub engine_rpm: f32,
    pub throttle: f32,
    pub fuel_fraction: f32,
    pub breakdown_event: bool,
    pub tire_puncture_event: bool,
    pub engine_state: u8,
    pub is_auto_gearbox: bool,
    pub gearbox_damage_level: u8,
    pub is_parking_brake_on: bool,
    pub skid_pitch: f32,
    pub skid_intensity: f32,
}

impl Default for NetVehInSnapshot {
    fn default() -> Self {
        Self {
            wheel_count: 4,
            flags: 0,
            collision_detail: 0,
            fire_state: 0,
            fire_elapsed: 0.0,
            steer_byte: 0,
            susp_travel_byte: [0; 8],
            wheel_spin_angle: [0.0; 8],
            wheel_shake: [0.0; 8],
            support_on_solid: [0; 4],
            contact_ref_z: 0.0,
            contact_z: [0.0; 4],
            contact_normals: [[0.0, 0.0, 1.0]; 4],
            gear_index: 0,
            contact_mask: 0,
            speed: 0.0,
            odometer: 0.0,
            engine_rpm: 0.0,
            throttle: 0.0,
            fuel_fraction: 1.0,
            breakdown_event: false,
            tire_puncture_event: false,
            engine_state: 0,
            is_auto_gearbox: false,
            gearbox_damage_level: 0,
            is_parking_brake_on: false,
            skid_pitch: 0.0,
            skid_intensity: 0.0,
        }
    }
}

fn clamp_sym(a: f32, limit: f32) -> f64 {
    if a.is_nan() || a < -limit {
        f64::from(-limit)
    } else if a <= limit {
        f64::from(a)
    } else {
        f64::from(limit)
    }
}

fn wrap_pi(mut a: f32) -> f32 {
    if !a.is_finite() {
        return 0.0;
    }
    let tau = std::f32::consts::TAU;
    let pi = std::f32::consts::PI;
    a %= tau;
    if a > pi {
        a -= tau;
    } else if a < -pi {
        a += tau;
    }
    a
}

/// Encodes `NetVehIn` into exact King Enhanced `mVipSize` (`34 + 3*W`) bytes (`NetVehIn.cpp:26-177`).
/// Wire bytes `0..2` carry `mVipSize` when `flags & 1 != 0`, or `mComSize` (`24 + 3*W`) otherwise,
/// while the buffer length is always `mVipSize` matching `Vehicle.cpp:710`.
pub fn pack_net_veh_in(snap: &NetVehInSnapshot) -> Vec<u8> {
    let w = snap.wheel_count.clamp(1, 8);
    let com_size = 24 + 3 * w;
    let vip_size = com_size + 10;
    let mut buf = vec![0u8; vip_size];

    let full = (snap.flags & NET_VEH_FLAG_FULL_PACKET) != 0;
    let w0 = if full {
        vip_size as u16
    } else {
        com_size as u16
    };
    buf[0..2].copy_from_slice(&w0.to_le_bytes());
    buf[2..4].copy_from_slice(&NET_VEH_FORMAT_VERSION.to_le_bytes());

    let detail = snap.collision_detail.min(7);
    let flags = (snap.flags & !NET_VEH_FLAG_COLLISION_DETAIL_MASK)
        | (i32::from(detail) << NET_VEH_FLAG_COLLISION_DETAIL_SHIFT);
    buf[4..8].copy_from_slice(&flags.to_le_bytes());

    let mode = if snap.fire_state <= 4 {
        snap.fire_state
    } else {
        0
    };
    let tilt = (f64::from(snap.fire_elapsed) * -0.25_f64) as i32;
    buf[8] = mode.wrapping_sub((tilt as u8).wrapping_shl(3));
    buf[9] = snap.steer_byte as u8;

    let mut c = 10usize;
    for i in 0..w {
        buf[c] = snap.susp_travel_byte[i];
        c += 1;
        let wrapped = wrap_pi(snap.wheel_spin_angle[i]);
        let packed = (clamp_sym(wrapped, std::f32::consts::PI)
            * 2047.0
            * std::f64::consts::FRAC_1_PI) as i32
            & 0x3FF;
        buf[c] = packed as u8;
        c += 1;
        let lean = (clamp_sym(snap.wheel_shake[i], 0.7) * 10.0) as i32;
        buf[c] = ((packed >> 8) as u8) | ((lean as u8).wrapping_shl(2));
        c += 1;
    }

    let mut b = snap.support_on_solid[3] & 1;
    b = (b << 1) | (snap.support_on_solid[2] & 1);
    b = (b << 1) | (snap.support_on_solid[1] & 1);
    b = (b << 1) | (snap.support_on_solid[0] & 1);
    buf[c] = b;
    c += 1;

    const CONTACT_Z_CLAMP_PI: f32 = f32::from_bits(0x4049_0fd0); // 3.1415901f
    for i in 0..4 {
        let delta = (f64::from(snap.contact_ref_z) - f64::from(snap.contact_z[i])) as f32;
        let wrapped = wrap_pi(delta);
        buf[c] = (clamp_sym(wrapped, CONTACT_Z_CLAMP_PI) * 81.169_089_537_463_52) as i32 as u8;
        c += 1;
    }

    for normal in &snap.contact_normals {
        buf[c] = (clamp_sym(normal[0], 1.0) * 127.0) as i32 as u8;
        c += 1;
        buf[c] = (clamp_sym(normal[1], 1.0) * 127.0) as i32 as u8;
        c += 1;
    }

    buf[c] = (snap.gear_index << 4).wrapping_add(snap.contact_mask & 0x0F);
    c += 1;

    if !full {
        return buf;
    }

    buf[c] = (clamp_sym(snap.speed.abs(), 100.0) * 2.55) as i32 as u8;
    c += 1;
    let odo = ((f64::from(snap.odometer) * 0.01_f64) as i32) as i16;
    buf[c..c + 2].copy_from_slice(&odo.to_le_bytes());
    c += 2;
    buf[c] = (clamp_sym(snap.engine_rpm, 100.0) * 2.55) as i32 as u8;
    c += 1;
    buf[c] = (clamp_sym(snap.throttle, 1.0) * 255.0) as i32 as u8;
    c += 1;
    buf[c] = (f64::from(snap.fuel_fraction.clamp(0.0, 1.0)) * 255.0) as i32 as u8;
    c += 1;

    let mut eng = ((snap.gearbox_damage_level & 3) << 4) | (snap.engine_state & 7);
    eng <<= 2;
    if snap.is_auto_gearbox {
        eng |= 0x20;
    }
    if snap.tire_puncture_event {
        eng |= 0x02;
    }
    if snap.breakdown_event {
        eng |= 0x01;
    }
    buf[c] = eng;
    c += 1;

    buf[c] = u8::from(snap.is_parking_brake_on);
    c += 1;
    buf[c] = (clamp_sym(snap.skid_pitch, 1.0) * 255.0) as i32 as u8;
    c += 1;
    buf[c] = (clamp_sym(snap.skid_intensity, 1.0) * 255.0) as i32 as u8;
    buf
}

/// Decodes exact King Enhanced `NetVehIn` wire bytes (`NetVehIn.cpp:179-292`).
pub fn unpack_net_veh_in(
    buf: &[u8],
    wheel_count: usize,
    contact_ref_z: f32,
) -> Option<NetVehInSnapshot> {
    let w = wheel_count.clamp(1, 8);
    let com_size = 24 + 3 * w;
    let vip_size = com_size + 10;
    if buf.len() < com_size || vip_size > NET_VEH_MAX_SIZE {
        return None;
    }
    let received = usize::from(u16::from_le_bytes([buf[0], buf[1]]));
    let flags = i32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]);
    let full = (flags & NET_VEH_FLAG_FULL_PACKET) != 0;
    if full && (buf.len() < vip_size || received < vip_size) {
        return None;
    }
    if !full && received != com_size {
        return None;
    }

    let mut out = NetVehInSnapshot {
        wheel_count: w,
        flags,
        collision_detail: ((flags & NET_VEH_FLAG_COLLISION_DETAIL_MASK)
            >> NET_VEH_FLAG_COLLISION_DETAIL_SHIFT) as u8,
        fire_state: if (buf[8] & 7) <= 4 { buf[8] & 7 } else { 0 },
        fire_elapsed: f32::from((buf[8] >> 3) * 4),
        steer_byte: buf[9] as i8,
        contact_ref_z,
        ..Default::default()
    };

    let mut c = 10usize;
    for i in 0..w {
        out.susp_travel_byte[i] = buf[c];
        let packed = i32::from(buf[c + 1]) | (i32::from(buf[c + 2]) << 8);
        c += 3;
        out.wheel_spin_angle[i] = ((packed & 0x3FF) as f64 * 0.001_534_730_167_850_411_7) as f32;
        out.wheel_shake[i] = (((packed >> 10) & 7) as f64 * 0.1) as f32;
    }

    for (i, slot) in out.support_on_solid.iter_mut().enumerate() {
        *slot = u8::from((buf[c] & (1 << i)) != 0);
    }
    c += 1;

    for z in &mut out.contact_z {
        *z = (f64::from(contact_ref_z) - f64::from(buf[c]) * 0.012_319_960_784_313_725) as f32;
        c += 1;
    }

    for normal in &mut out.contact_normals {
        let nx = (f64::from(buf[c] as i8) * 0.007_874_015_748_031_496) as f32;
        let ny = (f64::from(buf[c + 1] as i8) * 0.007_874_015_748_031_496) as f32;
        c += 2;
        let nz = (1.0 - f64::from(nx) * f64::from(nx) - f64::from(ny) * f64::from(ny))
            .max(0.0)
            .sqrt() as f32;
        *normal = [nx, ny, nz];
    }

    out.gear_index = buf[c] >> 4;
    out.contact_mask = buf[c] & 0x0F;
    c += 1;

    if !full {
        return Some(out);
    }

    out.speed = (f64::from(buf[c]) * 0.392_156_862_745_098_03) as f32;
    let odo = u16::from_le_bytes([buf[c + 1], buf[c + 2]]);
    out.odometer = f32::from(odo) * 100.0;
    out.engine_rpm = (f64::from(buf[c + 3]) * 0.392_156_862_745_098_03) as f32;
    out.throttle = (f64::from(buf[c + 4]) * 0.003_921_568_627_450_98) as f32;
    out.fuel_fraction = (f64::from(buf[c + 5]) * 0.003_921_568_627_450_98) as f32;
    let eng = buf[c + 6];
    out.breakdown_event = (eng & 0x01) != 0;
    out.tire_puncture_event = ((eng >> 1) & 1) != 0;
    out.engine_state = (eng >> 2) & 7;
    out.is_auto_gearbox = ((eng >> 5) & 1) != 0;
    out.gearbox_damage_level = eng >> 6;
    out.is_parking_brake_on = (buf[c + 7] & 1) != 0;
    out.skid_pitch = (f64::from(buf[c + 8]) * 0.003_921_568_627_450_98) as f32;
    out.skid_intensity = (f64::from(buf[c + 9]) * 0.003_921_568_627_450_98) as f32;
    Some(out)
}

/// Wire payload for `980` (`MSG_ITEM_BASE`) sub-kind `8` (`Vehicle_SendKind` / `kItemMsgVehicleClass`):
/// `[net_cmd_id: i32, 8: i32, sub_op: i32, value: i32]` (`16 B`).
pub fn encode_vehicle_class_msg(net_cmd_id: i32, sub_op: i32, value: i32) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..4].copy_from_slice(&net_cmd_id.to_le_bytes());
    out[4..8].copy_from_slice(&8i32.to_le_bytes());
    out[8..12].copy_from_slice(&sub_op.to_le_bytes());
    out[12..16].copy_from_slice(&value.to_le_bytes());
    out
}

/// Wire payload for `980` (`MSG_ITEM_BASE`) sub-kind `10` (`TrashItemAnm::BroadcastKnockdown`):
/// `[net_cmd_id: i32, 10: i32, scorer_vr_slot: i32, amount: f32, name_len: i32, gate_switch_name\0]`.
#[derive(Debug, Clone, PartialEq)]
pub struct TruckballGoalMsg {
    pub net_cmd_id: i32,
    pub scorer_vr_slot: i32,
    pub amount: f32,
    pub gate_switch_name: String,
}

impl TruckballGoalMsg {
    pub fn encode(&self) -> Vec<u8> {
        let name_bytes = self.gate_switch_name.as_bytes();
        let name_len = name_bytes.len() + 1;
        let mut out = Vec::with_capacity(20 + name_len);
        out.extend_from_slice(&self.net_cmd_id.to_le_bytes());
        out.extend_from_slice(&10i32.to_le_bytes());
        out.extend_from_slice(&self.scorer_vr_slot.to_le_bytes());
        out.extend_from_slice(&self.amount.to_le_bytes());
        out.extend_from_slice(&(name_len as i32).to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.push(0);
        out
    }

    pub fn decode(data: &[u8]) -> Option<Self> {
        if data.len() < 20 {
            return None;
        }
        let net_cmd_id = i32::from_le_bytes([data[0], data[1], data[2], data[3]]);
        let kind = i32::from_le_bytes([data[4], data[5], data[6], data[7]]);
        if kind != 10 {
            return None;
        }
        let scorer_vr_slot = i32::from_le_bytes([data[8], data[9], data[10], data[11]]);
        let amount = f32::from_le_bytes([data[12], data[13], data[14], data[15]]);
        if !amount.is_finite() || amount <= 0.0 {
            return None;
        }
        let name_len = i32::from_le_bytes([data[16], data[17], data[18], data[19]]);
        if name_len <= 0 || 20usize.checked_add(name_len as usize)? > data.len() {
            return None;
        }
        let raw_name = &data[20..20 + name_len as usize];
        let nul = raw_name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(raw_name.len());
        let gate_switch_name = String::from_utf8_lossy(&raw_name[..nul]).into_owned();
        Some(Self {
            net_cmd_id,
            scorer_vr_slot,
            amount,
            gate_switch_name,
        })
    }
}

/// Decodes a retail `tb.b3d` gate trigger `ShapeParams` payload (`params_bits: [u32; 4]`)
/// into `(amount, gate_lamp_switch_name)` when `kind0 == 2 && kind1 == 2`.
pub fn decode_truckball_gate_params(params_bits: [u32; 4]) -> Option<(f32, String)> {
    let amount = f32::from_bits(params_bits[0]);
    if !amount.is_finite() || amount <= 0.0 {
        return None;
    }
    let mut name_bytes = [0u8; 12];
    name_bytes[0..4].copy_from_slice(&params_bits[1].to_le_bytes());
    name_bytes[4..8].copy_from_slice(&params_bits[2].to_le_bytes());
    name_bytes[8..12].copy_from_slice(&params_bits[3].to_le_bytes());
    let nul = name_bytes
        .iter()
        .position(|&b| b == 0)
        .unwrap_or(name_bytes.len());
    if nul == 0 {
        return None;
    }
    let switch_name = String::from_utf8_lossy(&name_bytes[..nul]).into_owned();
    Some((amount, switch_name))
}

#[derive(Debug, Clone, PartialEq)]
pub struct MpScoreboardEntry {
    pub name: String,
    pub value: f64,
    pub is_money: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MpMatchResult {
    NoResult,
    Won,
    Lost,
}

/// Exact retail `BuildNetRaceResults` (`HudDraw.cpp:151-228`).
pub fn build_net_race_results(
    race_type: MultiplayerRaceType,
    ai: &AiWorld,
    lobby_nicknames: &[String],
    truckball_scores: &[f64; MAX_LOBBY_PLAYERS],
    local_driver_name: &str,
) -> (Vec<MpScoreboardEntry>, MpMatchResult) {
    let mut entries = Vec::new();
    let local_name: String;

    if race_type != MultiplayerRaceType::Truckball {
        local_name = ai
            .players
            .values()
            .find(|p| p.kind == 1 && (p.flags & 0x100) == 0)
            .map(|p| p.display_name.clone().unwrap_or_else(|| p.name.clone()))
            .unwrap_or_else(|| local_driver_name.to_owned());
        for pl in ai.players.values() {
            if (pl.kind == 1 || pl.kind == 2) && pl.d800 > 10.0 && (pl.flags & 0x4000) == 0 {
                entries.push(MpScoreboardEntry {
                    name: pl.display_name.clone().unwrap_or_else(|| pl.name.clone()),
                    value: pl.d800,
                    is_money: false,
                });
            }
        }
        entries.sort_by(|a, b| a.value.total_cmp(&b.value));
    } else {
        let raw_local = encode_cp1251(local_driver_name);
        let end = raw_local
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(raw_local.len());
        local_name = decode_cp1251(&raw_local[..end.min(MAX_NICK_BYTES)]);
        let count = lobby_nicknames.len().min(MAX_LOBBY_PLAYERS);
        let any_scored = lobby_nicknames
            .iter()
            .take(count)
            .enumerate()
            .any(|(i, nick)| !nick.is_empty() && truckball_scores[i] > 1.0);
        if any_scored {
            for (i, nick) in lobby_nicknames.iter().take(count).enumerate() {
                if nick.is_empty() {
                    continue;
                }
                entries.push(MpScoreboardEntry {
                    name: nick.clone(),
                    value: truckball_scores[i],
                    is_money: true,
                });
            }
            entries.sort_by(|a, b| b.value.total_cmp(&a.value));
        }
    }

    let result = match entries.first() {
        None => MpMatchResult::NoResult,
        Some(winner) if winner.name == local_name => MpMatchResult::Won,
        Some(_) => MpMatchResult::Lost,
    };
    (entries, result)
}

#[derive(Debug, Clone)]
pub enum HostedNetKind {
    Vehicle {
        car: TruckCarId,
        mover: MoverId,
        vr_id: i32,
        car_type: i32,
        color: i32,
    },
    Ball {
        mover: MoverId,
        vr_id: i32,
    },
}

pub const MAX_MP_GUEST_ITEMS: usize = 64;

#[derive(Debug, Clone)]
pub enum GuestNetKind {
    Vehicle {
        owner_peer: u32,
        car: TruckCarId,
        mover: MoverId,
        vr_id: i32,
        vr_slot: i32,
        color: i32,
    },
    Ball {
        owner_peer: u32,
        mover: MoverId,
        vr_id: i32,
    },
}

impl GuestNetKind {
    pub const fn owner_peer(&self) -> u32 {
        match *self {
            Self::Vehicle { owner_peer, .. } | Self::Ball { owner_peer, .. } => owner_peer,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TruckballRuntime {
    pub ball_mover: Option<MoverId>,
    pub ball_net_id: i32,
    pub ball_spawn_pose: Mat3x4,
    pub ball_spawn_room: String,
    /// `0` = normal, `1` = return pending, `2` = returned (waiting for first ground/car contact).
    pub ball_spawn_state: u8,
    pub last_knocker_vr_slot: Option<i32>,
    pub active_lamp_switch: Option<(String, f64)>,
}

impl Default for TruckballRuntime {
    fn default() -> Self {
        Self {
            ball_mover: None,
            ball_net_id: compute_vr_net_id(TRUCKBALL_BALL_VR_ID),
            ball_spawn_pose: Mat3x4::IDENTITY,
            ball_spawn_room: "room_tb_000".to_owned(),
            ball_spawn_state: 0,
            last_knocker_vr_slot: None,
            active_lamp_switch: None,
        }
    }
}

/// Complete multiplayer world-sync state owned by [`crate::native_host::NativeWorldHost`].
/// `None` in singleplayer so singleplayer and Oracle v2 remain completely unaffected.
pub struct MpWorldSyncState {
    pub config: MultiplayerStartConfig,
    pub send_interval_ms: f64,
    pub last_send_ms: f64,
    pub net_send_due: bool,
    pub loaded_flags: [bool; MAX_LOBBY_PLAYERS],
    pub peer_slots: BTreeMap<u32, u8>,
    pub truckball_scores: [f64; MAX_LOBBY_PLAYERS],
    pub hosted_items: BTreeMap<i32, HostedNetKind>,
    pub guest_items: BTreeMap<i32, GuestNetKind>,
    pub guest_pose_tracks: BTreeMap<i32, NetPoseTrack>,
    pub last_sent_room: BTreeMap<i32, (HostNodeHandle, f64)>,
    pub last_prop_pose: BTreeMap<i32, [f32; 6]>,
    pub last_sparks_broadcast_ms: Option<f64>,
    pub frame_packet: InetMessage,
    pub outgoing_immediate: VecDeque<(u32, Vec<u8>)>,
    pub race_started: bool,
    pub truckball: TruckballRuntime,
    pub pending_mp_end_game: Option<u8>,
    pub pending_mp_restart: bool,
    pub pending_ovation_sound: bool,
    pub pending_hud_message: Option<String>,
}

impl MpWorldSyncState {
    pub fn new(config: MultiplayerStartConfig) -> Self {
        let send_interval_ms = if config.send_rate_hz == 0 {
            0.0
        } else {
            1000.0 / f64::from(config.send_rate_hz)
        };
        let mut loaded_flags = [false; MAX_LOBBY_PLAYERS];
        let slot = usize::from(config.lobby_slot).min(MAX_LOBBY_PLAYERS - 1);
        loaded_flags[slot] = true;
        let mut peer_slots = config.peer_slots.clone();
        peer_slots.insert(config.local_transport_id, config.lobby_slot);
        if !config.is_host {
            peer_slots.insert(openkor_net::transport::HOST_PLAYER_ID, 0);
        }
        Self {
            config,
            send_interval_ms,
            last_send_ms: 0.0,
            net_send_due: true,
            loaded_flags,
            peer_slots,
            truckball_scores: [0.0; MAX_LOBBY_PLAYERS],
            hosted_items: BTreeMap::new(),
            guest_items: BTreeMap::new(),
            guest_pose_tracks: BTreeMap::new(),
            last_sent_room: BTreeMap::new(),
            last_prop_pose: BTreeMap::new(),
            last_sparks_broadcast_ms: None,
            frame_packet: InetMessage::new(),
            outgoing_immediate: VecDeque::new(),
            race_started: false,
            truckball: TruckballRuntime::default(),
            pending_mp_end_game: None,
            pending_mp_restart: false,
            pending_ovation_sound: false,
            pending_hud_message: None,
        }
    }

    /// Mirrors `SyncGame::UpdateNetSendDue` (`SyncGame.cpp:295-308`).
    pub fn update_send_due(&mut self, now_ms: f64) {
        // Small tolerance prevents 1-ULP drift at 60 Hz sim / 30 Hz send (`33.333... ms`)
        // from occasionally slipping into 1-tick/3-tick send gaps.
        const NET_SEND_EPS_MS: f64 = 0.05;
        if self.send_interval_ms <= 0.0 {
            self.net_send_due = true;
            return;
        }
        let elapsed = now_ms - self.last_send_ms;
        self.net_send_due = elapsed + NET_SEND_EPS_MS >= self.send_interval_ms;
        if !self.net_send_due {
            return;
        }
        if elapsed + NET_SEND_EPS_MS >= 2.0 * self.send_interval_ms {
            self.last_send_ms = now_ms;
        } else {
            self.last_send_ms += self.send_interval_ms;
        }
    }

    pub fn enqueue_broadcast(&mut self, msg: &InetMessage) {
        if !msg.is_empty() {
            self.outgoing_immediate
                .push_back((openkor_net::transport::ALL_PLAYERS, msg.as_bytes().to_vec()));
        }
    }
}

// ---- NativeHostEnv & NativeWorldHost multiplayer runtime ----

use std::sync::Arc;

use openkor_ai::world::types::StartGameSettings;
use openkor_formats::cp1251::{decode_cp1251, encode_cp1251};
use openkor_formats::wire::truck::VehicleResDesc300;
use openkor_formats::wire::{LeWriter, WireCodec};
use openkor_math::Vec3;
use openkor_net::inet_message::InetBlock;
use openkor_net::records::{
    EFFECT_BLOW, EFFECT_SPARKS, EFFECT_SPARKS2, END_GAME_PHASE_EXIT_TO_MENU,
    END_GAME_PHASE_HOST_LEFT, END_GAME_PHASE_NET_RESTART, EffectAtPosRecord, EndGameRecord,
    ItemStateSyncRecord, MSG_BENZO_STATE, MSG_EFFECT_AT_POS, MSG_END_GAME, MSG_ITEM_BASE,
    MSG_ITEM_BIRTH, MSG_ITEM_BIRTH_BY_ID, MSG_ITEM_STATE, MSG_MINE_STATE, MSG_MP_PLAYER_FIRST,
    MSG_MP_PLAYER_LAST, MSG_NEW_PLAYER, MSG_PIN_STATE, MSG_PLAYER_LOADED, MSG_PLAYER_STATE,
    MSG_RACE_SCORE, MSG_RADAR_STATE, MSG_RESTART_RACE, MSG_SERVER_ID, MSG_TRAFFIC_LIGHT,
    MSG_WEATHER, MSG_WIPERS, NetItemBirthRecord, NetItemRoomPayload, NetItemStateRecord,
    PlayerLoadedRecord, RaceScoreRecord, RestartRaceRecord, TrafficLightNetRecord,
    WeatherSyncRecord, WipersRecord,
};
use openkor_net::transport::{ALL_PLAYERS, HOST_PLAYER_ID, SessionTransport, TransportEvent};

use crate::fleet::{MoverKind, SpawnMoverParams};
use crate::native_host::{
    MineExplosionVisualEvent, NativeHostEnv, NativeHostError, NativeWorldHost, fresh_vehicle_desc,
};
use crate::native_scene::NativeSceneAdapter;
use crate::object_ids::{matrix_from_pose, matrix_to_angles};
use crate::startup::bus_on_fare_step;
use crate::vehicle::{CabDispatchKind, VehicleKind};

impl NativeHostEnv {
    pub(crate) fn mp_poll_peers(&self) -> (u32, Vec<u32>) {
        self.mp_sync.as_ref().map_or((0, Vec::new()), |mp| {
            (
                mp.config.local_transport_id,
                mp.config.remote_transport_ids.clone(),
            )
        })
    }

    pub(crate) fn mp_on_ai_net_send(&mut self, msg_id: u32, payload: &[u8]) {
        let Some(mp) = self.mp_sync.as_mut() else {
            return;
        };
        if msg_id == MSG_PLAYER_STATE as u32 {
            if mp.net_send_due {
                let _ = mp.frame_packet.add_data_block(MSG_PLAYER_STATE, payload);
            }
            return;
        }
        let mut msg = InetMessage::new();
        if msg.add_data_block(msg_id as i32, payload).is_ok() {
            mp.enqueue_broadcast(&msg);
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mp_broadcast_item_birth(
        &mut self,
        net_id: i32,
        vr_index: i32,
        module_name: &str,
        container_name: &str,
        node_name: &str,
        pose: Mat3x4,
        node_radius: f32,
        task_id: i32,
        vehicle_class: Option<(i32, i32)>,
    ) {
        let Some(mp) = self.mp_sync.as_mut() else {
            return;
        };
        let rec = NetItemBirthRecord {
            module_name: encode_cp1251(module_name),
            container_name: encode_cp1251(container_name),
            node_name: encode_cp1251(node_name),
            pose: pose.m,
            node_radius,
            task_id,
            vr_index,
            net_id,
        };
        let state = NetItemStateRecord {
            net_id,
            alive: true,
        };
        let mut msg = InetMessage::new();
        let _ = msg.add_data_block(MSG_ITEM_BIRTH, &rec.encode());
        let _ = msg.add_data_block(MSG_ITEM_STATE, &state.encode());
        if let Some((vr_slot, color)) = vehicle_class {
            let cmd_id = net_command_id(net_id);
            let _ =
                msg.add_data_block(MSG_ITEM_BASE, &encode_vehicle_class_msg(cmd_id, 1, vr_slot));
            let _ = msg.add_data_block(MSG_ITEM_BASE, &encode_vehicle_class_msg(cmd_id, 2, color));
        }
        mp.enqueue_broadcast(&msg);
    }

    pub(crate) fn mp_broadcast_hazard_state(&mut self, row: i32, vr_id: i32, value: i32) {
        let Some(mp) = self.mp_sync.as_mut() else {
            return;
        };
        let msg_id = match row {
            1 => MSG_MINE_STATE,
            2 => MSG_PIN_STATE,
            3 => MSG_RADAR_STATE,
            4 => MSG_BENZO_STATE,
            _ => return,
        };
        let rec = ItemStateSyncRecord { vr_id, value }.encode();
        let mut msg = InetMessage::new();
        if msg.add_data_block(msg_id, &rec).is_ok() {
            mp.enqueue_broadcast(&msg);
        }
    }

    pub(crate) fn mp_broadcast_sparks_throttled(&mut self, pos: [f32; 3], dir: [f32; 3]) {
        const SPARKS_THROTTLE_MS: f64 = 100.0;
        let now_ms = self.clock.frame_now_ms;
        let Some(mp) = self.mp_sync.as_mut() else {
            return;
        };
        if let Some(last_ms) = mp.last_sparks_broadcast_ms
            && (now_ms - last_ms) >= 0.0
            && (now_ms - last_ms) < SPARKS_THROTTLE_MS
        {
            return;
        }
        mp.last_sparks_broadcast_ms = Some(now_ms);
        let rec = EffectAtPosRecord {
            kind: EFFECT_SPARKS,
            pos,
            dir,
            dir2: [0.0; 3],
            speed: 0.0,
            count: 0,
            size: 0.0,
        }
        .encode();
        let mut msg = InetMessage::new();
        if msg.add_data_block(MSG_EFFECT_AT_POS, &rec).is_ok() {
            mp.enqueue_broadcast(&msg);
        }
    }

    pub(crate) fn mp_broadcast_item_death_for_vr(&mut self, vr_id: i32) {
        let Some(mp) = self.mp_sync.as_mut() else {
            return;
        };
        let net_ids: Vec<i32> = mp
            .hosted_items
            .iter()
            .filter_map(|(&nid, kind)| {
                let kind_vr = match kind {
                    HostedNetKind::Vehicle { vr_id: v, .. }
                    | HostedNetKind::Ball { vr_id: v, .. } => *v,
                };
                (kind_vr == vr_id).then_some(nid)
            })
            .collect();
        for net_id in net_ids {
            mp.hosted_items.remove(&net_id);
            mp.last_sent_room.remove(&net_id);
            mp.last_prop_pose.remove(&net_id);
            let state = NetItemStateRecord {
                net_id,
                alive: false,
            };
            let mut msg = InetMessage::new();
            msg.add_int_pair_block(net_id, 0);
            let _ = msg.add_data_block(MSG_ITEM_STATE, &state.encode());
            mp.enqueue_broadcast(&msg);
        }
    }
}

impl NativeWorldHost {
    /// Ensures `AiWorld` is initialized for `subdir` (`"ENV/"`, `"MENV/"`, `"MTR/"`).
    /// Clears `ai_loaded_subdir` immediately on reset so a failed road load never leaves a
    /// stale subdirectory name masking an empty `AiWorld`.
    pub(crate) fn ensure_ai_roads_subdir(&mut self, subdir: &str) -> Result<(), NativeHostError> {
        if self.env.ai_loaded_subdir != subdir {
            let vfs = Arc::clone(&self.env.vfs);
            self.world.ai = AiWorld::new();
            self.env.ai_loaded_subdir.clear();
            let res = self.world.with_ai(&mut self.env, |ai, ai_host| {
                ai.initialize(vfs.as_ref(), subdir, ai_host)
            });
            res.map_err(|e| NativeHostError::RoadLoad(format!("init {subdir}: {e}")))?;
            self.env.ai_loaded_subdir = subdir.to_owned();
            self.register_mod_vehicles_into_ai();
        }
        Ok(())
    }

    /// Starts a multiplayer session for Ring (`MENV/`), Trial (`MTR/`), or Truckball (`MTB/`).
    pub fn start_multiplayer_game(
        &mut self,
        cfg: MultiplayerStartConfig,
    ) -> Result<(), NativeHostError> {
        let mut session = crate::native_host::WorldLoadSession::new(
            crate::native_host::WorldLoadRequest::Multiplayer(Box::new(cfg)),
        );
        session.run_to_completion(self)
    }

    pub(crate) fn build_mp_start_settings(
        &self,
        cfg: &MultiplayerStartConfig,
    ) -> StartGameSettings {
        StartGameSettings {
            traffic_scale: self.env.traffic_scale,
            human_vehicle_key: Some(build_mp_car_resource_name(
                cfg.selected_vehicle,
                cfg.selected_color,
            )),
            driver_name: cfg.driver_name.clone(),
            start_key: 1,
            jeep_mode: false,
        }
    }

    pub(crate) fn prepare_mp_world_common(&mut self, cfg: &MultiplayerStartConfig, reset_ms: f64) {
        self.unload_world();
        self.env.clock.world_reset(reset_ms);
        self.env.queue_tick = 0;

        self.init_world_rows_and_budget();
        self.world.core.weather.clear_active_slot();
        self.world.core.weather.clear_world_slot();

        self.apply_retail_start_options(
            cfg.arcade,
            i16::from(cfg.traffic_pct),
            i16::from(cfg.day_pct),
            i16::from(cfg.weather_pct),
        );

        let subdir = cfg.race_type.scene_subdir();
        self.env.scene.scene_subdir = subdir.to_owned();
        self.env.input.net_game_mode = if cfg.is_host { 1 } else { 2 };
        self.env.input.net_player_count = i32::from(cfg.players_count.max(1));
        self.world.core.ai_drivers.net_game_1316 = true;
        self.env.next_vid_slot = match cfg.race_type {
            MultiplayerRaceType::Truckball => i32::from(cfg.local_player_index),
            MultiplayerRaceType::Circuit | MultiplayerRaceType::Trial => {
                8 * i32::from(cfg.local_player_index)
            }
        };
        // Populate `mp_sync` BEFORE `ai.start_game()` so `net_poll_peers` and `991`/`994` see all peers.
        self.env.mp_sync = Some(MpWorldSyncState::new(cfg.clone()));

        match cfg.race_type {
            MultiplayerRaceType::Circuit | MultiplayerRaceType::Trial => {
                self.register_retail_copter_waypoints(false);
            }
            MultiplayerRaceType::Truckball => {
                // Truckball skips `GAME.CNF`, `.way`, and `AiWorld` (`TheGame.cpp:1498-1540`).
                self.world.ai = AiWorld::new();
                self.env.ai_loaded_subdir.clear();
            }
        }
    }

    pub(crate) fn load_mp_start_area_and_finalize(
        &mut self,
        cfg: &MultiplayerStartConfig,
    ) -> Result<(), NativeHostError> {
        let vfs = Arc::clone(&self.env.vfs);
        match cfg.race_type {
            MultiplayerRaceType::Circuit | MultiplayerRaceType::Trial => {
                let init_mod = if self.env.pending_init_module.is_empty() {
                    cfg.race_type.init_module().to_owned()
                } else {
                    self.env.pending_init_module.clone()
                };
                let init_room = self.env.pending_init_room.clone();
                let plan = self
                    .env
                    .scene
                    .load_room(vfs.as_ref(), &init_mod, &init_room)?;
                self.env
                    .apply_stream_plan(&mut self.world.core, &mut self.world.ai, &plan);
            }
            MultiplayerRaceType::Truckball => {
                let slot = i32::from(cfg.local_player_index);
                let vr_id = 100_000 + slot;
                let parity = slot % 2;
                let yaw = if parity != 0 {
                    std::f64::consts::FRAC_PI_2
                } else {
                    -std::f64::consts::FRAC_PI_2
                };
                let pos_x = f64::from(40 * parity - 20);
                let pos_y = f64::from(2 * (5 * slot - 20));
                let pose = matrix_from_pose(pos_x, pos_y, 0.0, yaw, 0.0, 0.0);

                let tech_idx =
                    find_tech_index_by_mp_prefix(&self.world.core.catalog, cfg.selected_vehicle);
                let color = cfg.selected_color % MP_COLOR_COUNT;
                let res100 = fresh_vehicle_desc(
                    (tech_idx + 1000 * color) as i32,
                    slot,
                    pose.m,
                    "room_tb_000",
                );

                let mut w = LeWriter::with_capacity(VehicleResDesc300::WIRE_SIZE);
                res100.encode_to(&mut w);
                let _ = self.env.resources.create_entry(vr_id, "tb");
                let _ = self.env.resources.set_data(vr_id, "tb", w.into_vec());
                self.env.last_player_vid = vr_id;

                let plan = self
                    .env
                    .scene
                    .load_room(vfs.as_ref(), "tb", "room_tb_000")?;
                self.env
                    .apply_stream_plan(&mut self.world.core, &mut self.world.ai, &plan);

                // Explicitly attach player view to the Truckball truck (no `AiWorld` human record).
                if let Some(&car) = self.env.res_to_car.get(&vr_id) {
                    self.env.human_cars.insert(car);
                    if let Some(cab_id) = self.world.core.vehicles.get(car).and_then(|v| v.cab)
                        && let Some(cab) = self.world.core.cabs.get_mut(cab_id)
                    {
                        cab.engine.rev_state_10008 = 0;
                        cab.ai_driver.state_16492 = 1;
                    }
                    self.world.core.player_view.attach_vehicle(
                        car,
                        &mut self.world.core.vehicles,
                        &mut self.world.core.fleet,
                        &mut self.world.core.cabs,
                        &self.world.core.catalog,
                        &mut self.world.core.histories,
                        &mut self.env,
                    );
                }
            }
        }

        self.world.core.weather.bind_world_presenter();
        self.world.core.weather.bind_active_presenter();
        self.world.core.weather.state.set_schedule(
            self.env.start_hour,
            self.env.start_day_scaled,
            self.env.day_len,
            self.env.sun_period,
        );
        self.world.core.weather.state.wave_scale = self.env.wave_scale as f32;
        // Hold weather clock until start lights turn green (`TaskTrafficLight.cpp:42`).
        self.world.core.weather.state.flags |= 0x0001_0000;
        self.finish_copter_screen_start();
        self.setup_world_decals_rng();

        // Hold player vehicle at start line until traffic light goes green.
        if let Some(pcar) = self.world.core.player_view.player_car
            && let Some(cab_id) = self.world.core.vehicles.get(pcar).and_then(|v| v.cab)
            && let Some(cab) = self.world.core.cabs.get_mut(cab_id)
        {
            cab.engine.b9984 = 0;
        }
        let sl = &mut self.world.core.player_view.start_lights;
        sl.enabled_32 = false;
        sl.suspended_84 = true;
        sl.hold_active_80 = true;
        sl.selected_36 = 1; // Red
        sl.phase_72 = 0;
        sl.go_fired_40 = false;

        if cfg.is_host {
            let tl = TrafficLightNetRecord {
                channel_id: MSG_TRAFFIC_LIGHT,
            };
            let mut tl_msg = InetMessage::new();
            if tl_msg.add_data_block(MSG_ITEM_BIRTH, &tl.encode()).is_ok()
                && let Some(mp) = self.env.mp_sync.as_mut()
            {
                mp.enqueue_broadcast(&tl_msg);
            }
        }

        // Notify all peers that this station finished loading the map (`951`).
        self.send_mp_player_loaded();

        self.env.world_loaded = true;
        Ok(())
    }

    pub(crate) fn load_mp_terrain(
        &mut self,
        vfs: &dyn openkor_vfs::Vfs,
        reset_ms: f64,
    ) -> Result<(), NativeHostError> {
        self.env.rng_state = if reset_ms.is_finite() && reset_ms > 0.0 {
            (reset_ms % 4_294_967_296.0) as u64 as u32
        } else {
            0
        };
        for _ in 0..(120 * 7) {
            let _ = self.env.next_rng_i32();
        }
        let rng = &mut self.env.rng_state;
        // All multiplayer modes load `MTR/terrain0..2.raw` (`TheGame.cpp:1636-1675`).
        self.env.scene.load_terrain_from(vfs, "MTR/", || {
            *rng = rng.wrapping_mul(214_013).wrapping_add(2_531_011);
            ((*rng >> 16) & 0x7fff) as i32
        })?;
        Ok(())
    }

    /// Host triggers the start-light countdown (`MenuInGameConnect::kBtnStart`).
    pub fn host_start_mp_race(&mut self) {
        self.world.core.player_view.flags_1404 |= 1;
        {
            let sl = &mut self.world.core.player_view.start_lights;
            sl.enabled_32 = true;
            sl.suspended_84 = false;
            sl.hold_active_80 = true;
        }
        self.world
            .core
            .player_view
            .start_lights_restart(&mut self.env);
        if let Some(mp) = self.env.mp_sync.as_mut() {
            mp.race_started = true;
        }
    }

    pub fn send_mp_player_loaded(&mut self) {
        let Some(mp) = self.env.mp_sync.as_mut() else {
            return;
        };
        if let Ok(rec) = (PlayerLoadedRecord {
            lobby_slot: mp.config.lobby_slot,
        })
        .encode()
        {
            let mut msg = InetMessage::new();
            if msg.add_data_block(MSG_PLAYER_LOADED, &rec).is_ok() {
                mp.enqueue_broadcast(&msg);
            }
        }
    }

    pub fn send_mp_end_game(&mut self, phase: u8) {
        let Some(mp) = self.env.mp_sync.as_mut() else {
            return;
        };
        let rec = EndGameRecord { phase }.encode();
        let mut msg = InetMessage::new();
        if msg.add_data_block(MSG_END_GAME, &rec).is_ok() {
            mp.enqueue_broadcast(&msg);
        }
    }

    pub fn send_mp_restart_race(&mut self) {
        let Some(mp) = self.env.mp_sync.as_mut() else {
            return;
        };
        let rec = RestartRaceRecord.encode();
        let mut msg = InetMessage::new();
        if msg.add_data_block(MSG_RESTART_RACE, &rec).is_ok() {
            mp.enqueue_broadcast(&msg);
        }
    }

    pub fn mp_scoreboard(&self) -> (Vec<MpScoreboardEntry>, MpMatchResult) {
        let Some(mp) = self.env.mp_sync.as_ref() else {
            return (Vec::new(), MpMatchResult::NoResult);
        };
        build_net_race_results(
            mp.config.race_type,
            &self.world.ai,
            &mp.config.lobby_nicknames,
            &mp.truckball_scores,
            &mp.config.driver_name,
        )
    }

    /// Per-frame multiplayer post-tick: Truckball ball/gates and outgoing frame-packet assembly.
    /// Guest pose smoothing runs pre-vehicle inside `step_frame` so collisions and rendering see
    /// the freshest incoming poses without a 1-tick stall.
    pub(crate) fn step_multiplayer_post_tick(&mut self) {
        let is_truckball = self
            .env
            .mp_sync
            .as_ref()
            .is_some_and(|mp| mp.config.race_type == MultiplayerRaceType::Truckball);
        if is_truckball {
            self.step_truckball_frame();
        }

        let (net_send_due, is_host) = match self.env.mp_sync.as_ref() {
            Some(mp) => (mp.net_send_due, mp.config.is_host),
            None => return,
        };

        // Drain any car `980/*` outgoing packets queued during vehicle steps.
        let car_sends = std::mem::take(&mut self.env.pending_mp_car_net_sends);
        if let Some(mp) = self.env.mp_sync.as_mut() {
            for pkt in car_sends {
                let _ = mp.frame_packet.add_data_block(MSG_ITEM_BASE, &pkt);
            }
        }

        if net_send_due {
            self.append_hosted_items_to_frame_packet();
            if is_host {
                let light_state = self.world.core.player_view.start_lights.selected_36;
                let [hour, day_scaled, wave_scale] =
                    self.world.core.weather.state.pack_net_weather();
                let w_bytes = WeatherSyncRecord {
                    time_start: hour,
                    weather_start: day_scaled,
                    weather_target: Some(wave_scale),
                }
                .encode();
                if let Some(mp) = self.env.mp_sync.as_mut() {
                    let _ = mp
                        .frame_packet
                        .add_data_block(MSG_TRAFFIC_LIGHT, &light_state.to_le_bytes());
                    let _ = mp.frame_packet.add_data_block(MSG_WEATHER, &w_bytes);
                }
            }
        }

        if let Some(mp) = self.env.mp_sync.as_mut()
            && !mp.frame_packet.is_empty()
        {
            let bytes = mp.frame_packet.as_bytes().to_vec();
            mp.outgoing_immediate.push_back((ALL_PLAYERS, bytes));
            mp.frame_packet.reset();
        }
    }

    fn append_hosted_items_to_frame_packet(&mut self) {
        const PROP_SLEEP_EPS: f32 = 1e-3;
        const ROOM_REFRESH_MS: f64 = 1000.0;
        let hosted: Vec<(i32, MoverId, Option<TruckCarId>, i32)> = self
            .env
            .mp_sync
            .as_ref()
            .map(|mp| {
                mp.hosted_items
                    .iter()
                    .map(|(&k, v)| match *v {
                        HostedNetKind::Vehicle {
                            car, mover, vr_id, ..
                        } => (k, mover, Some(car), vr_id),
                        HostedNetKind::Ball { mover, vr_id } => (k, mover, None, vr_id),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let attached_car = self.world.core.player_view.player_car;
        let now_ms = self.env.clock.frame_now_ms;

        for (net_id, mover, car_opt, vr_id) in hosted {
            let Some(m) = self.world.core.fleet.get(mover) else {
                continue;
            };
            // Replicate `BlockSpace` (`mat692 * mat500`), NOT physics CoM `mat500`.
            let space_mat = m.item.mat692.mul_mat(&m.item.mat500);
            let ang = matrix_to_angles(&space_mat);
            // Wire order: [x, y, z, roll(rZ), pitch(rY), head(rX)] (`NetSyncSendList.cpp:23`).
            let wire_pose = [
                ang[0] as f32,
                ang[1] as f32,
                ang[2] as f32,
                ang[5] as f32,
                ang[4] as f32,
                ang[3] as f32,
            ];
            let vel = m.item.vel;
            let spin = m.item.world_spin;
            let state_1200 = m.item.state_1200;

            // Skip periodic broadcasts for sleeping stationary non-ball scenery props once their
            // initial pose has been sent; never suppress the Truckball ball (`251_000`).
            if car_opt.is_none() && vr_id != TRUCKBALL_BALL_VR_ID {
                let speed_sq = vel[0] * vel[0] + vel[1] * vel[1] + vel[2] * vel[2];
                let spin_sq = spin[0] * spin[0] + spin[1] * spin[1] + spin[2] * spin[2];
                let stationary = state_1200 == 0
                    && speed_sq < PROP_SLEEP_EPS * PROP_SLEEP_EPS
                    && spin_sq < PROP_SLEEP_EPS * PROP_SLEEP_EPS;
                let unchanged = self
                    .env
                    .mp_sync
                    .as_ref()
                    .and_then(|mp| mp.last_prop_pose.get(&net_id))
                    .is_some_and(|prev| {
                        prev.iter()
                            .zip(wire_pose.iter())
                            .all(|(a, b)| (a - b).abs() <= PROP_SLEEP_EPS)
                    });
                if stationary && unchanged {
                    continue;
                }
                if let Some(mp) = self.env.mp_sync.as_mut() {
                    mp.last_prop_pose.insert(net_id, wire_pose);
                }
            }

            // King Enhanced `kVelocitySyncSize = 24` B: `[mVelocity (12 B), mAngularVelocity (12 B)]`.
            let mut vel_bytes = [0u8; 24];
            vel_bytes[0..4].copy_from_slice(&vel[0].to_le_bytes());
            vel_bytes[4..8].copy_from_slice(&vel[1].to_le_bytes());
            vel_bytes[8..12].copy_from_slice(&vel[2].to_le_bytes());
            vel_bytes[12..16].copy_from_slice(&spin[0].to_le_bytes());
            vel_bytes[16..20].copy_from_slice(&spin[1].to_le_bytes());
            vel_bytes[20..24].copy_from_slice(&spin[2].to_le_bytes());
            let contact_flags = m.item.flags_900 as i32;
            let item_room = m.item.room;

            let send_room =
                self.env
                    .mp_sync
                    .as_ref()
                    .is_some_and(|mp| match mp.last_sent_room.get(&net_id) {
                        None => true,
                        Some((prev_room, prev_ms)) => {
                            *prev_room != item_room || (now_ms - *prev_ms) >= ROOM_REFRESH_MS
                        }
                    });
            let room_payload = if send_room {
                let room_name = self.env.scene.node_name(item_room).unwrap_or_default();
                let module_name = self
                    .env
                    .scene
                    .node_module_name(item_room)
                    .unwrap_or_default();
                NetItemRoomPayload {
                    room_name: encode_cp1251(&room_name),
                    module_name: encode_cp1251(&module_name),
                }
                .encode()
                .ok()
            } else {
                None
            };

            let veh_bytes = car_opt
                .and_then(|car| self.build_net_veh_in_for_car(car, attached_car == Some(car)));

            if let Some(mp) = self.env.mp_sync.as_mut() {
                mp.frame_packet.add_pose_block(net_id + 1, wire_pose, 0);
                if let Some(rp) = room_payload {
                    let _ = mp.frame_packet.add_data_block(net_id + 2, &rp);
                    mp.last_sent_room.insert(net_id, (item_room, now_ms));
                }
                let _ = mp.frame_packet.add_data_block(net_id + 3, &vel_bytes);
                let _ = mp
                    .frame_packet
                    .add_data_block(net_id + 4, &contact_flags.to_le_bytes());
                if let Some(vb) = veh_bytes {
                    let _ = mp.frame_packet.add_data_block(net_id + 5, &vb);
                }
            }
        }
    }

    fn build_net_veh_in_for_car(&self, car: TruckCarId, is_attached: bool) -> Option<Vec<u8>> {
        let v = self.world.core.vehicles.get(car)?;
        let cab = v.cab.and_then(|cid| self.world.core.cabs.get(cid));
        let wheel_count = (v.wheel_count_10424 as usize).clamp(1, 8);
        let mut flags = v.net_flags_10164 as i32;
        if is_attached {
            flags |= NET_VEH_FLAG_FULL_PACKET;
        } else {
            flags &= !NET_VEH_FLAG_FULL_PACKET;
        }
        let mut snap = NetVehInSnapshot {
            wheel_count,
            flags,
            collision_detail: v.net_mode_10168.min(7),
            fire_state: 0,
            fire_elapsed: 0.0,
            steer_byte: v.net_steer_10180,
            contact_ref_z: v.lamp_base_z_10280,
            gear_index: v.gear_20996.clamp(0, 15) as u8,
            contact_mask: v.lamp_mask_10273 & 0x0F,
            speed: v.launch_speed_20964,
            odometer: cab.map_or(0.0, |c| c.pose.odometer_3808 as f32),
            engine_rpm: v.rpm_20968,
            throttle: cab.map_or(0.0, |c| c.engine.manual_throttle_9996),
            fuel_fraction: v.fuel_20988,
            breakdown_event: v.random_step_21004 != 0,
            tire_puncture_event: v.puncture_21008 != 0,
            engine_state: cab.map_or(0, |c| (c.engine.rev_state_10008.clamp(0, 7)) as u8),
            is_auto_gearbox: v.auto_21024 != 0,
            gearbox_damage_level: v.gearbox_wear_21016.clamp(0, 3) as u8,
            is_parking_brake_on: cab.is_some_and(|c| c.engine.brake_key_10006 != 0),
            skid_pitch: v.skid_21032,
            skid_intensity: v.skid_21036,
            ..Default::default()
        };
        let driven_wheels = (v.driven_wheels_10428 as usize).min(wheel_count);
        for i in 0..wheel_count {
            let max_susp = v.susp_travel_10584[i];
            let susp_byte = if max_susp.is_finite() && max_susp > 1e-6 {
                ((v.sync_wheel_comp_20740[i] / max_susp) * 255.0).clamp(0.0, 255.0) as u8
            } else {
                v.net_wheel_ids_10181[i]
            };
            let spin_angle = if i < driven_wheels {
                v.sync_wheel_ang_20772[i]
            } else if i >= 2 && i - 2 < driven_wheels {
                (f64::from(v.sync_wheel_ang_20772[i - 2]) + 0.942_477_8) as f32
            } else if i >= 4 && i - 4 < driven_wheels {
                (f64::from(v.sync_wheel_ang_20772[i - 4]) - 0.942_477_8) as f32
            } else {
                0.0
            };
            snap.susp_travel_byte[i] = susp_byte;
            snap.wheel_spin_angle[i] = spin_angle;
            snap.wheel_shake[i] = v.dust_rumble_10224[i];
        }
        for i in 0..4 {
            snap.support_on_solid[i] = v.lamp_flag_10274[i];
            snap.contact_z[i] = v.lamp_pos_10284[i].z;
            snap.contact_normals[i] = [
                v.lamp_dir_10332[i].x,
                v.lamp_dir_10332[i].y,
                v.lamp_dir_10332[i].z,
            ];
        }
        Some(pack_net_veh_in(&snap))
    }

    pub(crate) fn advance_guest_pose_tracks(&mut self, now_ms: f64) {
        let updates: Vec<(i32, [f32; 6])> = {
            let Some(mp) = self.env.mp_sync.as_mut() else {
                return;
            };
            let mut out = Vec::new();
            for (&net_id, track) in &mut mp.guest_pose_tracks {
                if let Some(pose) = track.advance(now_ms) {
                    out.push((net_id, pose));
                }
            }
            out
        };
        for (net_id, pose) in updates {
            self.apply_guest_wire_pose(net_id, pose);
        }
    }

    fn apply_guest_wire_pose(&mut self, net_id: i32, wire_pose: [f32; 6]) {
        if !all_finite(&wire_pose) {
            return;
        }
        let mover = self
            .env
            .mp_sync
            .as_ref()
            .and_then(|mp| mp.guest_items.get(&net_id))
            .map(|g| match g {
                GuestNetKind::Vehicle { mover, .. } | GuestNetKind::Ball { mover, .. } => *mover,
            });
        let Some(mover) = mover else {
            return;
        };
        let space_mat = matrix_from_pose(
            f64::from(wire_pose[0]),
            f64::from(wire_pose[1]),
            f64::from(wire_pose[2]),
            f64::from(wire_pose[5]),
            f64::from(wire_pose[4]),
            f64::from(wire_pose[3]),
        );
        if let Some(m) = self.world.core.fleet.get_mut(mover) {
            m.item.mat500 = m.item.mat740.mul_mat(&space_mat);
            m.item.mat548 = m.item.mat500;
            m.item.mat596 = m.item.mat500.inverse();
            m.item.mat3172 = m.item.mat500;
            let host_node = m.item.host_node;
            let room = m.item.room;
            if !room.is_null() {
                let _ = self
                    .env
                    .scene
                    .place_world_relink(host_node, room, space_mat, false);
            } else {
                self.env.scene.sync_mover_node_pose(mover, space_mat);
            }
        }
    }

    /// Flushes all queued outgoing multiplayer packets onto `transport`.
    pub fn flush_multiplayer_outgoing(&mut self, transport: &mut dyn SessionTransport) {
        if self.env.mp_sync.is_none() {
            return;
        }
        let to_send: Vec<(u32, Vec<u8>)> = self
            .env
            .mp_sync
            .as_mut()
            .map(|mp| mp.outgoing_immediate.drain(..).collect())
            .unwrap_or_default();
        for (to, bytes) in to_send {
            transport.send(to, &bytes);
        }
    }

    /// Drains and applies all incoming multiplayer events from `transport`.
    pub fn pump_multiplayer_incoming(&mut self, transport: &mut dyn SessionTransport) {
        if self.env.mp_sync.is_none() {
            return;
        }
        let mut incoming = Vec::new();
        while let Some(ev) = transport.receive() {
            incoming.push(ev);
        }
        for ev in incoming {
            match ev {
                TransportEvent::GamePacket { from, data } => {
                    self.process_incoming_net_packet(from, &data);
                }
                TransportEvent::PlayerLeft { player_id } => {
                    let (owned_net_ids, is_truckball) = self
                        .env
                        .mp_sync
                        .as_mut()
                        .map(|mp| {
                            mp.config.remote_transport_ids.retain(|&p| p != player_id);
                            if let Some(slot) = mp.peer_slots.remove(&player_id) {
                                let idx = usize::from(slot);
                                if idx < MAX_LOBBY_PLAYERS {
                                    mp.loaded_flags[idx] = false;
                                }
                                if let Some(nick) = mp.config.lobby_nicknames.get_mut(idx) {
                                    nick.clear();
                                }
                            }
                            let ids: Vec<i32> = mp
                                .guest_items
                                .iter()
                                .filter(|(_, g)| g.owner_peer() == player_id)
                                .map(|(&nid, _)| nid)
                                .collect();
                            (ids, mp.config.race_type == MultiplayerRaceType::Truckball)
                        })
                        .unwrap_or_default();
                    for net_id in owned_net_ids {
                        self.remove_guest_item(net_id);
                    }
                    if !is_truckball {
                        let foreign_pids: Vec<openkor_ai::ids::PlayerId> = self
                            .world
                            .ai
                            .players
                            .iter()
                            .filter(|(_, pl)| (pl.flags & 0x100) != 0 && pl.dw712 == player_id)
                            .map(|(&pid, _)| pid)
                            .collect();
                        for pid in foreign_pids {
                            self.world.with_ai(&mut self.env, |ai, ai_host| {
                                ai.remove_player(pid, ai_host);
                            });
                        }
                    }
                }
                TransportEvent::PlayerJoined { player_id } => {
                    if let Some(mp) = self.env.mp_sync.as_mut()
                        && !mp.config.remote_transport_ids.contains(&player_id)
                    {
                        mp.config.remote_transport_ids.push(player_id);
                    }
                }
            }
        }
    }

    /// Pumps outgoing and incoming multiplayer packets against `transport`.
    pub fn pump_multiplayer_transport(&mut self, transport: &mut dyn SessionTransport) {
        self.flush_multiplayer_outgoing(transport);
        self.pump_multiplayer_incoming(transport);
    }

    /// Processes a single raw `InetMessage` received from peer `from`.
    pub fn process_incoming_net_packet(&mut self, from: u32, raw: &[u8]) {
        let Ok(msg) = InetMessage::from_bytes(raw) else {
            return;
        };
        let now_ms = self.env.clock.frame_now_ms;
        for block in msg.blocks() {
            match block {
                InetBlock::Pose { id, pose, .. } => {
                    if !all_finite(&pose) {
                        continue;
                    }
                    let Some(net_id) = id.checked_sub(1) else {
                        continue;
                    };
                    let (is_owned_guest, use_interp) =
                        self.env.mp_sync.as_ref().map_or((false, false), |mp| {
                            (
                                mp.guest_items
                                    .get(&net_id)
                                    .is_some_and(|g| g.owner_peer() == from),
                                mp.send_interval_ms > 0.0,
                            )
                        });
                    if !is_owned_guest {
                        continue;
                    }
                    let cur_pose = self.current_guest_wire_pose(net_id).unwrap_or(pose);
                    if use_interp {
                        let queued = self
                            .env
                            .mp_sync
                            .as_mut()
                            .map(|mp| {
                                mp.guest_pose_tracks
                                    .entry(net_id)
                                    .or_default()
                                    .queue(cur_pose, pose, now_ms)
                            })
                            .unwrap_or(false);
                        if !queued {
                            self.apply_guest_wire_pose(net_id, pose);
                        }
                    } else {
                        self.apply_guest_wire_pose(net_id, pose);
                    }
                }
                InetBlock::IntPair { id, value: 0 } => {
                    let owned_by_sender = self.env.mp_sync.as_ref().is_some_and(|mp| {
                        mp.guest_items
                            .get(&id)
                            .is_some_and(|g| g.owner_peer() == from)
                    });
                    if owned_by_sender {
                        self.remove_guest_item(id);
                    }
                }
                InetBlock::Data { id, payload } => {
                    self.handle_incoming_data_block(from, id, payload);
                }
                _ => {}
            }
        }
    }

    fn current_guest_wire_pose(&self, net_id: i32) -> Option<[f32; 6]> {
        let mover = self
            .env
            .mp_sync
            .as_ref()?
            .guest_items
            .get(&net_id)
            .map(|g| match g {
                GuestNetKind::Vehicle { mover, .. } | GuestNetKind::Ball { mover, .. } => *mover,
            })?;
        let m = self.world.core.fleet.get(mover)?;
        let space = m.item.mat692.mul_mat(&m.item.mat500);
        let a = matrix_to_angles(&space);
        Some([
            a[0] as f32,
            a[1] as f32,
            a[2] as f32,
            a[5] as f32,
            a[4] as f32,
            a[3] as f32,
        ])
    }

    fn handle_incoming_data_block(&mut self, from: u32, id: i32, payload: &[u8]) {
        // Check dynamic guest item sub-channels (+2 room, +3 vel, +4 contactFlags, +5 NetVehIn)
        if id >= 1000
            && let Some(guest_net_id) = self.find_guest_for_subchannel(id, from)
        {
            match id - guest_net_id {
                2 => self.apply_guest_room_payload(guest_net_id, payload),
                3 if payload.len() >= 12 => {
                    let vel = [
                        f32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]),
                        f32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]),
                        f32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]),
                    ];
                    let spin = (payload.len() >= 24).then(|| {
                        [
                            f32::from_le_bytes([
                                payload[12],
                                payload[13],
                                payload[14],
                                payload[15],
                            ]),
                            f32::from_le_bytes([
                                payload[16],
                                payload[17],
                                payload[18],
                                payload[19],
                            ]),
                            f32::from_le_bytes([
                                payload[20],
                                payload[21],
                                payload[22],
                                payload[23],
                            ]),
                        ]
                    });
                    if all_finite(&vel)
                        && let Some(mover) = self.guest_mover(guest_net_id)
                        && let Some(m) = self.world.core.fleet.get_mut(mover)
                    {
                        m.item.vel = vel;
                        if let Some(s) = spin
                            && all_finite(&s)
                        {
                            m.item.world_spin = s;
                        }
                    }
                }
                4 if payload.len() >= 4 => {
                    let flags =
                        u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
                    if let Some(mover) = self.guest_mover(guest_net_id)
                        && let Some(m) = self.world.core.fleet.get_mut(mover)
                    {
                        m.item.flags_900 = flags;
                    }
                }
                5 => self.apply_guest_net_veh_in(guest_net_id, payload),
                _ => {}
            }
            return;
        }

        match id {
            MSG_ITEM_BIRTH | MSG_ITEM_BIRTH_BY_ID => {
                if let Ok(Some(_tl)) = TrafficLightNetRecord::decode(payload) {
                    // Guest traffic light sync uses fixed channel MSG_TRAFFIC_LIGHT (981).
                    return;
                }
                if let Ok(rec) = NetItemBirthRecord::decode(payload) {
                    self.spawn_guest_from_birth(from, &rec);
                }
            }
            MSG_ITEM_STATE => {
                if let Ok(rec) = NetItemStateRecord::decode(payload)
                    && self.env.mp_sync.as_ref().is_some_and(|mp| {
                        mp.guest_items
                            .get(&rec.net_id)
                            .is_some_and(|g| g.owner_peer() == from)
                    })
                    && let Some(mover) = self.guest_mover(rec.net_id)
                    && let Some(m) = self.world.core.fleet.get(mover)
                    && let Some(nid) = NativeSceneAdapter::decode_node(m.item.host_node)
                {
                    let _ = self.env.scene.graph.set_node_hidden(nid, !rec.alive);
                }
            }
            MSG_PLAYER_LOADED => {
                if let Ok(rec) = PlayerLoadedRecord::decode(payload)
                    && let Some(mp) = self.env.mp_sync.as_mut()
                {
                    let slot_idx = usize::from(rec.lobby_slot);
                    let host_slot_matches = (rec.lobby_slot == 0) == (from == HOST_PLAYER_ID);
                    let in_bounds = slot_idx < mp.config.lobby_nicknames.len();
                    let sender_slot_ok = mp
                        .peer_slots
                        .get(&from)
                        .is_none_or(|&known| known == rec.lobby_slot);
                    let slot_unclaimed = !mp
                        .peer_slots
                        .iter()
                        .any(|(&peer, &slot)| peer != from && slot == rec.lobby_slot);
                    if host_slot_matches && in_bounds && sender_slot_ok && slot_unclaimed {
                        mp.peer_slots.insert(from, rec.lobby_slot);
                        mp.loaded_flags[slot_idx] = true;
                    }
                }
            }
            MSG_END_GAME => {
                if let Ok(rec) = EndGameRecord::decode(payload)
                    && let Some(mp) = self.env.mp_sync.as_mut()
                {
                    let allowed = match rec.phase {
                        END_GAME_PHASE_NET_RESTART => true,
                        END_GAME_PHASE_HOST_LEFT | END_GAME_PHASE_EXIT_TO_MENU => {
                            !mp.config.is_host && from == HOST_PLAYER_ID
                        }
                        _ => false,
                    };
                    if allowed {
                        mp.pending_mp_end_game = Some(rec.phase);
                    }
                }
            }
            MSG_RACE_SCORE => {
                if let Ok(rec) = RaceScoreRecord::decode(payload)
                    && let Some(mp) = self.env.mp_sync.as_mut()
                {
                    let is_truckball = mp.config.race_type == MultiplayerRaceType::Truckball;
                    let host_slot_matches = (rec.player_index == 0) == (from == HOST_PLAYER_ID);
                    let not_local = rec.player_index != mp.config.local_player_index;
                    let sender_slot_ok = mp
                        .peer_slots
                        .get(&from)
                        .is_none_or(|&known| known == rec.player_index);
                    let slot_unclaimed = !mp
                        .peer_slots
                        .iter()
                        .any(|(&peer, &slot)| peer != from && slot == rec.player_index);
                    if is_truckball
                        && rec.score >= 0
                        && host_slot_matches
                        && not_local
                        && sender_slot_ok
                        && slot_unclaimed
                    {
                        mp.truckball_scores[usize::from(rec.player_index)] = f64::from(rec.score);
                    }
                }
            }
            MSG_RESTART_RACE => {
                if from == HOST_PLAYER_ID
                    && let Some(mp) = self.env.mp_sync.as_mut()
                    && !mp.config.is_host
                {
                    mp.pending_mp_restart = true;
                }
            }
            MSG_WEATHER => {
                let is_client = self
                    .env
                    .mp_sync
                    .as_ref()
                    .is_some_and(|mp| !mp.config.is_host);
                if is_client
                    && from == HOST_PLAYER_ID
                    && let Ok(rec) = WeatherSyncRecord::decode(payload)
                    && rec.time_start.is_finite()
                    && rec.weather_start.is_finite()
                    && rec.weather_target.is_none_or(f32::is_finite)
                {
                    self.world.core.weather.state.apply_net_weather(
                        rec.time_start,
                        rec.weather_start,
                        rec.weather_target,
                    );
                }
            }
            MSG_MINE_STATE | MSG_PIN_STATE | MSG_RADAR_STATE | MSG_BENZO_STATE => {
                if let Ok(rec) = ItemStateSyncRecord::decode(payload) {
                    let mine_explode_pos = if id == MSG_MINE_STATE && rec.value == 2 {
                        self.env
                            .world_items
                            .get(&rec.vr_id)
                            .filter(|it| it.kind == 1 && it.state != 2)
                            .and_then(|it| self.env.mine_explode_world_pos(rec.vr_id, it.node))
                    } else {
                        None
                    };
                    if id == MSG_RADAR_STATE
                        && rec.value > 0
                        && let Some(item) = self.env.world_items.get_mut(&rec.vr_id)
                    {
                        item.trigger_time = self.env.clock.main_view_time;
                    }
                    self.env.update_hazard_entry_state(
                        rec.vr_id,
                        rec.value,
                        id == MSG_BENZO_STATE,
                        false,
                    );
                    if let Some(pos) = mine_explode_pos {
                        self.env
                            .ui_events
                            .push_mine_explosion(MineExplosionVisualEvent { pos });
                    }
                }
            }
            MSG_EFFECT_AT_POS => {
                if let Ok(rec) = EffectAtPosRecord::decode(payload)
                    && all_finite(&rec.pos)
                    && all_finite(&rec.dir)
                {
                    match rec.kind {
                        EFFECT_SPARKS | EFFECT_SPARKS2 => {
                            let _ = self.world.sparks_burst(rec.pos, rec.dir, 10, &mut self.env);
                        }
                        EFFECT_BLOW => {
                            self.env
                                .ui_events
                                .push_mine_explosion(MineExplosionVisualEvent {
                                    pos: Vec3::new(rec.pos[0], rec.pos[1], rec.pos[2]),
                                });
                        }
                        _ => {}
                    }
                }
            }
            MSG_WIPERS => {
                if let Ok(rec) = WipersRecord::decode(payload)
                    && let Some(mp) = self.env.mp_sync.as_mut()
                {
                    mp.pending_hud_message = Some(if rec.wipers_on {
                        "WIPERS ON".to_owned()
                    } else {
                        "WIPERS OFF".to_owned()
                    });
                }
            }
            MSG_TRAFFIC_LIGHT => {
                if from == HOST_PLAYER_ID
                    && payload.len() >= 4
                    && self
                        .env
                        .mp_sync
                        .as_ref()
                        .is_some_and(|mp| !mp.config.is_host)
                {
                    let state =
                        i32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
                    let sl = &mut self.world.core.player_view.start_lights;
                    if state != 1
                        && let Some(mp) = self.env.mp_sync.as_mut()
                    {
                        mp.race_started = true;
                    }
                    // Late-loading client: if the host already finished the 5 s green phase (`-1`)
                    // while our engine is still held, inject `3` (Green) once so `start_lights_update`
                    // runs `fire_start_lights_go` and unlocks `cab.engine.b9984`.
                    sl.selected_36 = if state == -1 && sl.hold_active_80 && !sl.go_fired_40 {
                        3
                    } else {
                        state
                    };
                    sl.enabled_32 = false;
                    sl.suspended_84 = true;
                }
            }
            MSG_ITEM_BASE => {
                if let Some(goal) = TruckballGoalMsg::decode(payload) {
                    let valid_goal = from == HOST_PLAYER_ID
                        && self.env.mp_sync.as_ref().is_some_and(|mp| {
                            !mp.config.is_host
                                && mp.config.race_type == MultiplayerRaceType::Truckball
                                && checked_net_command_id(mp.truckball.ball_net_id)
                                    == Some(goal.net_cmd_id)
                        });
                    if valid_goal {
                        self.apply_truckball_goal_notification(&goal);
                    }
                    return;
                }
                if payload.len() < 8 {
                    return;
                }
                let cmd_id = i32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
                let kind = i32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
                // Reject zero/unknown command IDs and remote `SceneObj_PlaceByName` (`kind == 12`).
                if cmd_id == 0 || kind == 12 {
                    return;
                }

                let is_hosted = self.env.mp_sync.as_ref().is_some_and(|mp| {
                    mp.hosted_items
                        .keys()
                        .any(|&nid| checked_net_command_id(nid) == Some(cmd_id))
                });
                if is_hosted {
                    if kind != 1 {
                        return;
                    }
                    // Ignore remote hits (`980/1`) on the Truckball ball while respawning (`TrashItemAnm.cpp:130-134`).
                    if self.env.mp_sync.as_ref().is_some_and(|mp| {
                        mp.config.race_type == MultiplayerRaceType::Truckball
                            && mp.truckball.ball_spawn_state != 0
                            && checked_net_command_id(mp.truckball.ball_net_id) == Some(cmd_id)
                    }) {
                        return;
                    }
                    if !self.is_valid_remote_hit_update(from, payload) {
                        return;
                    }
                } else {
                    let guest_net = self.env.mp_sync.as_ref().and_then(|mp| {
                        mp.guest_items.iter().find_map(|(&g_net, guest)| {
                            (checked_net_command_id(g_net) == Some(cmd_id))
                                .then_some((g_net, guest.owner_peer()))
                        })
                    });
                    let Some((g_net, owner_peer)) = guest_net else {
                        return;
                    };
                    if owner_peer != from {
                        return;
                    }
                    match kind {
                        5 => {
                            if !Self::is_valid_car_place_by_record(payload) {
                                return;
                            }
                        }
                        7 | 8 | 11 => {}
                        9 => {
                            if payload.len() < 16 {
                                return;
                            }
                            let off = i32::from_le_bytes([
                                payload[8],
                                payload[9],
                                payload[10],
                                payload[11],
                            ]);
                            if (off as u32) >= 21_880 {
                                return;
                            }
                        }
                        _ => return,
                    }
                    if kind == 8 && payload.len() >= 16 {
                        let sub_op =
                            i32::from_le_bytes([payload[8], payload[9], payload[10], payload[11]]);
                        let val = i32::from_le_bytes([
                            payload[12],
                            payload[13],
                            payload[14],
                            payload[15],
                        ]);
                        if let Some(mp) = self.env.mp_sync.as_mut()
                            && let Some(GuestNetKind::Vehicle { vr_slot, color, .. }) =
                                mp.guest_items.get_mut(&g_net)
                        {
                            if sub_op == 1 {
                                *vr_slot = val;
                            } else if sub_op == 2 {
                                *color = val;
                            }
                        }
                    }
                }
                let _ = self.world.scene_obj_dispatch_command(
                    MSG_ITEM_BASE,
                    MSG_ITEM_BASE,
                    payload,
                    &mut self.env,
                );
            }
            MSG_MP_PLAYER_FIRST..=MSG_MP_PLAYER_LAST => {
                let mut pin_new_player_name: Option<String> = None;
                let mut pin_state_pid = None;
                if id == MSG_SERVER_ID {
                    let is_client = self
                        .env
                        .mp_sync
                        .as_ref()
                        .is_some_and(|mp| !mp.config.is_host);
                    if !is_client || from != HOST_PLAYER_ID {
                        return;
                    }
                } else if id == MSG_NEW_PLAYER {
                    let Some(name) = self.accept_ai_new_player_name(payload) else {
                        return;
                    };
                    pin_new_player_name = Some(name);
                } else if id == MSG_PLAYER_STATE {
                    let Some(name) = AiWorld::peek_player_net_savex_name(payload) else {
                        return;
                    };
                    let Some(pid) = self.world.ai.find_player_by_name(&name) else {
                        return;
                    };
                    let owned_by_sender = self
                        .world
                        .ai
                        .players
                        .get(&pid)
                        .is_some_and(|pl| (pl.flags & 0x100) != 0 && pl.dw712 == from);
                    if !owned_by_sender {
                        return;
                    }
                    pin_state_pid = Some(pid);
                }
                let _ = self.world.with_ai(&mut self.env, |ai, ai_host| {
                    ai.net_handle_message(id, payload, ai_host)
                });
                // Re-pin sender ownership so a peer cannot clear foreign flag `0x100` or hijack `dw712`.
                if let Some(pid) = pin_state_pid
                    && let Some(pl) = self.world.ai.players.get_mut(&pid)
                {
                    pl.dw712 = from;
                    pl.flags |= 0x100;
                } else if let Some(name) = pin_new_player_name
                    && let Some(pid) = self.world.ai.find_player_by_name(&name)
                    && let Some(pl) = self.world.ai.players.get_mut(&pid)
                    && (from != HOST_PLAYER_ID || pl.kind == 1)
                {
                    pl.dw712 = from;
                    pl.flags |= 0x100;
                }
            }
            _ => {}
        }
    }

    /// Guards `AiWorld::net_handle_message(991)` against bad protocol version, player-table
    /// flooding, or duplicate player names (matching `AiMult.cpp:225-235`).
    fn accept_ai_new_player_name(&self, payload: &[u8]) -> Option<String> {
        const MAX_MP_AI_PLAYERS: usize = 64;
        if payload.len() <= 4 || self.world.ai.players.len() >= MAX_MP_AI_PLAYERS {
            return None;
        }
        let ver = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
        if ver != openkor_ai::net::NET_PROTOCOL_VERSION {
            return None;
        }
        let rest = &payload[4..];
        let nul = rest.iter().position(|&b| b == 0)?;
        let name = decode_cp1251(&rest[..nul]);
        if self.world.ai.players.values().any(|p| p.name == name) {
            return None;
        }
        Some(name)
    }

    fn is_valid_car_place_by_record(payload: &[u8]) -> bool {
        if payload.len() < 72 {
            return false;
        }
        let rec = &payload[8..];
        let rd_f32 =
            |o: usize| -> f32 { f32::from_le_bytes([rec[o], rec[o + 1], rec[o + 2], rec[o + 3]]) };
        let mass = rd_f32(0);
        let inertia = [rd_f32(4), rd_f32(8), rd_f32(12)];
        if !mass.is_finite() || mass <= 1.0 || !inertia.iter().all(|v| v.is_finite() && *v > 1.0) {
            return false;
        }
        for i in 0..12 {
            if !rd_f32(16 + i * 4).is_finite() {
                return false;
            }
        }
        true
    }

    fn is_valid_remote_hit_update(&self, from: u32, payload: &[u8]) -> bool {
        const MAX_REMOTE_HIT_SPEED: f32 = 100.0;
        const MAX_REMOTE_HIT_SPIN: f32 = 25.0;
        const MAX_REMOTE_HIT_COORD: f32 = 1e5;
        if payload.len() < 296 {
            return false;
        }
        let rec = &payload[8..];
        let other_cmd_id = i32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]);
        let hitter_owned = other_cmd_id != 0
            && self.env.mp_sync.as_ref().is_some_and(|mp| {
                mp.guest_items.iter().any(|(&g_net, g)| {
                    g.owner_peer() == from && checked_net_command_id(g_net) == Some(other_cmd_id)
                })
            });
        if !hitter_owned {
            return false;
        }
        let rd_f32 =
            |o: usize| -> f32 { f32::from_le_bytes([rec[o], rec[o + 1], rec[o + 2], rec[o + 3]]) };
        let hit_pt = [rd_f32(56), rd_f32(60), rd_f32(64)];
        let hit_nrm = [rd_f32(68), rd_f32(72), rd_f32(76)];
        let frac = rd_f32(212);
        let v1 = [rd_f32(264), rd_f32(268), rd_f32(272)];
        let v2 = [rd_f32(276), rd_f32(280), rd_f32(284)];
        let nrm_sq = hit_nrm[0] * hit_nrm[0] + hit_nrm[1] * hit_nrm[1] + hit_nrm[2] * hit_nrm[2];
        all_finite(&hit_pt)
            && hit_pt.iter().all(|c| c.abs() <= MAX_REMOTE_HIT_COORD)
            && all_finite(&hit_nrm)
            && (1e-6..=4.0).contains(&nrm_sq)
            && frac.is_finite()
            && frac.abs() <= 1.0
            && all_finite(&v1)
            && all_finite(&v2)
            && v1.iter().all(|v| v.abs() <= MAX_REMOTE_HIT_SPEED)
            && v2.iter().all(|w| w.abs() <= MAX_REMOTE_HIT_SPIN)
    }

    fn find_guest_for_subchannel(&self, id: i32, from: u32) -> Option<i32> {
        let mp = self.env.mp_sync.as_ref()?;
        for offset in 2..=5 {
            let base = id - offset;
            if mp
                .guest_items
                .get(&base)
                .is_some_and(|g| g.owner_peer() == from)
            {
                return Some(base);
            }
        }
        None
    }

    fn guest_mover(&self, net_id: i32) -> Option<MoverId> {
        self.env
            .mp_sync
            .as_ref()?
            .guest_items
            .get(&net_id)
            .map(|g| match g {
                GuestNetKind::Vehicle { mover, .. } | GuestNetKind::Ball { mover, .. } => *mover,
            })
    }

    fn apply_guest_room_payload(&mut self, net_id: i32, payload: &[u8]) {
        let Ok(rp) = NetItemRoomPayload::decode(payload) else {
            return;
        };
        let room_name = decode_cp1251(&rp.room_name);
        let Some(mover) = self.guest_mover(net_id) else {
            return;
        };
        let new_room = self.env.scene.find_node(HostNodeHandle::NULL, &room_name);
        if !new_room.is_null()
            && let Some(m) = self.world.core.fleet.get_mut(mover)
            && m.item.room != new_room
        {
            m.item.room = new_room;
            let host_node = m.item.host_node;
            let space_mat = m.item.mat692.mul_mat(&m.item.mat500);
            let _ = self
                .env
                .scene
                .place_world_relink(host_node, new_room, space_mat, false);
        }
    }

    fn apply_guest_net_veh_in(&mut self, net_id: i32, payload: &[u8]) {
        let Some(car) = self.env.mp_sync.as_ref().and_then(|mp| {
            mp.guest_items.get(&net_id).and_then(|g| match g {
                GuestNetKind::Vehicle { car, .. } => Some(*car),
                GuestNetKind::Ball { .. } => None,
            })
        }) else {
            return;
        };
        let Some((wheel_count, ref_z)) = self.world.core.vehicles.get(car).map(|v| {
            (
                (v.wheel_count_10424 as usize).clamp(1, 8),
                v.lamp_base_z_10280,
            )
        }) else {
            return;
        };
        let Some(snap) = unpack_net_veh_in(payload, wheel_count, ref_z) else {
            return;
        };
        if let Some(v) = self.world.core.vehicles.get_mut(car) {
            let fl = snap.flags as u32;
            v.net_flags_10164 = fl;
            v.net_mode_10168 = snap.collision_detail.min(7);
            v.net_steer_10180 = snap.steer_byte;
            v.sync_steer_20736 =
                (f64::from(snap.steer_byte) * std::f64::consts::FRAC_PI_4 / 127.0) as f32;
            v.speed_20960 =
                (f64::from(snap.steer_byte) / std::f64::consts::FRAC_PI_4 / 127.0) as f32;
            v.gear_20996 = i32::from(snap.gear_index);
            v.lamp_mask_10273 = snap.contact_mask;
            v.lamp_flag_10274 = snap.support_on_solid;
            for i in 0..wheel_count {
                v.net_wheel_ids_10181[i] = snap.susp_travel_byte[i];
                v.net_wheel_angles_10192[i] = snap.wheel_spin_angle[i];
                v.dust_rumble_10224[i] = snap.wheel_shake[i];
                v.sync_wheel_ang_20772[i] = snap.wheel_spin_angle[i];
            }
            for i in 0..4 {
                v.lamp_pos_10284[i].z = snap.contact_z[i];
                v.lamp_dir_10332[i].x = snap.contact_normals[i][0];
                v.lamp_dir_10332[i].y = snap.contact_normals[i][1];
                v.lamp_dir_10332[i].z = snap.contact_normals[i][2];
            }
            if (snap.flags & NET_VEH_FLAG_FULL_PACKET) != 0 {
                v.launch_speed_20964 = snap.speed;
                v.rpm_20968 = snap.engine_rpm;
                v.rpm2_20972 = snap.engine_rpm;
                v.odo_20980 = snap.odometer;
                v.throttle_20984 = snap.throttle;
                v.fuel_20988 = snap.fuel_fraction;
                v.random_step_21004 = i32::from(snap.breakdown_event);
                v.puncture_21008 = i32::from(snap.tire_puncture_event);
                v.engine_state_21012 = i32::from(snap.engine_state);
                v.auto_21024 = i32::from(snap.is_auto_gearbox);
                v.gearbox_wear_21016 = i32::from(snap.gearbox_damage_level);
                v.flag_21020 = i32::from(snap.is_parking_brake_on);
                v.skid_21032 = snap.skid_pitch;
                v.skid_21036 = snap.skid_intensity;
            }
            v.flag_21000 = (fl & 2) as i32;
            v.sync_lights_night_20916 = ((fl >> 3) & 1) as i32;
            v.sync.flags_20920 = (((fl >> 2) & 1) + ((fl >> 3) & 2)) as i32;
            v.sync_light_20856 = ((fl >> 5) & 1) as i32;
            v.sync_light_20860 = ((fl >> 6) & 1) as i32;
            v.flag_21028 = ((fl >> 17) & 1) as i32;
            v.sync_flag_20928 = ((fl >> 18) & 1) as i32;
        }
        self.update_guest_wheel_mats(car);
    }

    /// Recomputes body-local `wheel_mats_9652` for a guest vehicle (`net_slave_372 != 0`)
    /// via the shared `VehicleFleet::rebuild_wheel_mats` helper, since `car_step_pre` skips
    /// local physics on network slaves.
    fn update_guest_wheel_mats(&mut self, car: TruckCarId) {
        let Some((steer_byte, wheel_angles, susp_bytes)) =
            self.world.core.vehicles.get(car).map(|v| {
                (
                    v.net_steer_10180,
                    v.net_wheel_angles_10192,
                    v.net_wheel_ids_10181,
                )
            })
        else {
            return;
        };
        self.world.core.vehicles.rebuild_wheel_mats(
            car,
            steer_byte,
            &wheel_angles,
            &susp_bytes,
            &self.world.core.catalog,
        );
    }

    fn spawn_guest_from_birth(&mut self, from: u32, rec: &NetItemBirthRecord) {
        if !all_finite(&rec.pose) || !rec.node_radius.is_finite() {
            return;
        }
        if rec.vr_index == TRUCKBALL_BALL_VR_ID
            || rec.net_id == compute_vr_net_id(TRUCKBALL_BALL_VR_ID)
        {
            let allowed = from == HOST_PLAYER_ID
                && self
                    .env
                    .mp_sync
                    .as_ref()
                    .is_some_and(|mp| !mp.config.is_host);
            if !allowed {
                return;
            }
        }
        let Some(cmd_id) = checked_net_command_id(rec.net_id) else {
            return;
        };
        if let Some(mp) = self.env.mp_sync.as_ref()
            && (mp.hosted_items.contains_key(&rec.net_id)
                || mp.guest_items.contains_key(&rec.net_id)
                || mp.guest_items.len() >= MAX_MP_GUEST_ITEMS)
        {
            return;
        }
        let room_name = decode_cp1251(&rec.container_name);
        let node_name = decode_cp1251(&rec.node_name);
        let room = self.env.scene.find_node(HostNodeHandle::NULL, &room_name);
        let space_mat = Mat3x4 { m: rec.pose };
        let row = rec.vr_index / 1000;

        // Rows 200..=299: Truckball ball (`251_000`) and roadside destructible trash props.
        if (200..=299).contains(&row) {
            let model_idx_raw = self.world.core.catalog.models.type_from_number(row - 200);
            let model_idx = usize::try_from(model_idx_raw).ok();
            let model_node = NativeSceneAdapter::decode_node(
                self.env.scene.find_node(HostNodeHandle::NULL, &node_name),
            )
            .or_else(|| {
                model_idx.and_then(|idx| self.env.scenery_model_nodes.get(idx).copied().flatten())
            });
            let (kind, local_mat, radius, scale) = if let Some(idx) = model_idx
                && let Some(mrec) = self.world.core.catalog.models.records.get(idx)
            {
                let base_inv = (Mat3x4 { m: mrec.base_mat }).inverse();
                let tk = self
                    .world
                    .core
                    .catalog
                    .models
                    .classify_trash_kind(model_idx_raw);
                let k = match tk {
                    TrashBoxKind::Car => MoverKind::TrashBox,
                    TrashBoxKind::Bus => MoverKind::SceneryEvent,
                    TrashBoxKind::Truck | TrashBoxKind::None => MoverKind::FallingTree,
                };
                (
                    k,
                    base_inv.mul_mat(&space_mat),
                    mrec.inner_radius.max(0.5),
                    mrec.model_param(),
                )
            } else {
                let r = rec.node_radius.clamp(0.5, 50.0);
                (MoverKind::SceneryEvent, space_mat, r, r)
            };
            let params = SpawnMoverParams {
                kind,
                host_node: HostNodeHandle::NULL,
                room,
                parent_mat: space_mat,
                local_mat,
                scale,
                net_id: cmd_id,
                resource_id: rec.vr_index,
                preallocated_object_id: None,
                node_name: format!("guest_prop_{}", rec.net_id),
                resource_cluster_name: String::new(),
            };
            let mover = self.world.core.spawn_mover(&params, &mut self.env);
            let inst_node = self.env.scene.spawn_mover_node(
                mover,
                format!("guest_prop_{}", rec.net_id),
                model_node,
                room,
                space_mat,
                radius,
            );
            if let Some(m) = self.world.core.fleet.get_mut(mover) {
                m.item.host_node = inst_node;
            }
            if let Some(mid) = ModelId::from_catalog(model_idx_raw) {
                if kind == MoverKind::SceneryEvent {
                    self.world.core.fleet.car_set_model(
                        mover,
                        mid,
                        0,
                        &self.world.core.catalog,
                        &mut self.env,
                    );
                } else {
                    let _ = self.world.core.parked_setup(mover, mid, 0, &mut self.env);
                }
            }
            if let Some(m) = self.world.core.fleet.get_mut(mover) {
                m.item.net_slave_372 = 1;
                m.item.net_id_1188 = cmd_id;
            }
            if let Some(mp) = self.env.mp_sync.as_mut() {
                if rec.vr_index == TRUCKBALL_BALL_VR_ID {
                    mp.truckball.ball_mover = Some(mover);
                    mp.truckball.ball_net_id = rec.net_id;
                }
                mp.guest_items.insert(
                    rec.net_id,
                    GuestNetKind::Ball {
                        owner_peer: from,
                        mover,
                        vr_id: rec.vr_index,
                    },
                );
            }
            return;
        }

        // Guest vehicle (class 100 or 101)
        if row != 100 && row != 101 {
            return;
        }
        let type_idx = self
            .world
            .core
            .catalog
            .types
            .find_by_name_698166(&node_name)
            .unwrap_or(0);
        let car_type = type_idx as i32;
        let Some(model_rt) = self.world.core.vehicles.car_model(car_type).cloned() else {
            return;
        };
        let world_mat = model_rt.body_frame_704.mul_mat(&space_mat);
        let cab_id = self.world.core.spawn_cab(
            room,
            world_mat,
            car_type,
            model_rt.body_frame_704,
            None,
            &mut self.env,
        );
        self.world
            .core
            .cabs
            .init_ai_driver_defaults(cab_id, true, &mut self.env);

        let body_node = self.env.car_body_nodes.get(type_idx).copied().flatten();
        let radius = model_rt.body_node_radius.max(1.0);
        let params = SpawnMoverParams {
            kind: MoverKind::VehicleBody,
            host_node: HostNodeHandle::NULL,
            room,
            parent_mat: space_mat,
            local_mat: world_mat,
            scale: radius,
            net_id: cmd_id,
            resource_id: rec.vr_index,
            preallocated_object_id: None,
            node_name: format!("guest_veh_{}", rec.net_id),
            resource_cluster_name: String::new(),
        };
        let mover = self.world.core.spawn_mover(&params, &mut self.env);
        let inst_node = self.env.scene.spawn_mover_node(
            mover,
            format!("guest_veh_{}", rec.net_id),
            body_node,
            room,
            space_mat,
            radius,
        );
        if let Some(m) = self.world.core.fleet.get_mut(mover) {
            m.item.host_node = inst_node;
        }
        let car = self.world.core.vehicles.spawn_vehicle_full(
            mover,
            cab_id,
            car_type,
            None,
            rec.vr_index,
            VehicleKind::Standard,
            CabDispatchKind::PhysicsOnly,
            &mut self.world.core.cabs,
            &self.world.core.catalog,
            &mut self.env,
        );
        self.world.core.vehicles.car_reset_geometry(
            car,
            &mut self.world.core.fleet,
            &mut self.world.core.cabs,
            &self.world.core.catalog,
            &self.world.core.startup,
            &mut self.env,
        );
        self.update_guest_wheel_mats(car);
        if let Some(m) = self.world.core.fleet.get_mut(mover) {
            m.item.net_slave_372 = 1;
            m.item.net_id_1188 = cmd_id;
        }
        if let Some(c) = self.world.core.cabs.get_mut(cab_id) {
            c.pose.body_owner = Some(mover);
        }
        if let Some(mp) = self.env.mp_sync.as_mut() {
            mp.guest_items.insert(
                rec.net_id,
                GuestNetKind::Vehicle {
                    owner_peer: from,
                    car,
                    mover,
                    vr_id: rec.vr_index,
                    vr_slot: rec.vr_index % 1000,
                    color: 0,
                },
            );
        }
    }

    pub(crate) fn remove_guest_item(&mut self, net_id: i32) {
        let removed = self.env.mp_sync.as_mut().and_then(|mp| {
            mp.guest_pose_tracks.remove(&net_id);
            mp.guest_items.remove(&net_id)
        });
        let Some(guest) = removed else {
            return;
        };
        match guest {
            GuestNetKind::Vehicle { car, mover, .. } => {
                if let Some(cab_id) = self.world.core.vehicles.get(car).and_then(|v| v.cab) {
                    self.world
                        .core
                        .cabs
                        .destroy_cab(cab_id, &mut self.world.core.histories);
                }
                self.world.core.vehicles.destroy_vehicle(car);
                self.env.scene.destroy_mover_node(mover);
                self.world.core.destroy_mover(mover);
            }
            GuestNetKind::Ball { mover, .. } => {
                if let Some(mp) = self.env.mp_sync.as_mut()
                    && mp.truckball.ball_mover == Some(mover)
                {
                    mp.truckball.ball_mover = None;
                    mp.truckball.ball_net_id = 0;
                }
                self.env.scene.destroy_mover_node(mover);
                self.world.core.destroy_mover(mover);
            }
        }
    }

    // ---- Truckball ball physics, 9 gates, scoring & free 911 ----

    fn step_truckball_frame(&mut self) {
        let now_s = self.env.clock.game_time;
        // 1. Advance 2.0 s gate lamp blink timer (even while ball is sleeping).
        let lamp_off = self.env.mp_sync.as_ref().and_then(|mp| {
            let (name, start_s) = mp.truckball.active_lamp_switch.as_ref()?;
            (now_s - *start_s > TRUCKBALL_LAMP_BLINK_SECS).then(|| name.clone())
        });
        if let Some(switch_name) = lamp_off {
            self.env.update_switch("tb", &switch_name, 0);
            if let Some(mp) = self.env.mp_sync.as_mut() {
                mp.truckball.active_lamp_switch = None;
            }
        }

        let (is_host, ball_mover, spawn_state, spawn_pose, spawn_room, ball_net_id) = {
            let Some(mp) = self.env.mp_sync.as_ref() else {
                return;
            };
            (
                mp.config.is_host,
                mp.truckball.ball_mover,
                mp.truckball.ball_spawn_state,
                mp.truckball.ball_spawn_pose,
                mp.truckball.ball_spawn_room.clone(),
                mp.truckball.ball_net_id,
            )
        };
        if !is_host {
            return;
        }
        let Some(ball_mover) = ball_mover else {
            return;
        };

        // 2. Respawn ball at `+10 m` Z on the tick after a goal, restoring spawn room & inverses.
        if spawn_state == 1 {
            let target_room = self.env.scene.find_node(HostNodeHandle::NULL, &spawn_room);
            if let Some(m) = self.world.core.fleet.get_mut(ball_mover) {
                m.item.mat500 = m.item.mat740.mul_mat(&spawn_pose);
                m.item.mat548 = m.item.mat500;
                m.item.mat596 = m.item.mat500.inverse();
                m.item.mat3172 = m.item.mat500;
                m.item.vel = [0.0; 3];
                m.item.world_spin = [0.0; 3];
                m.item.local_spin = [0.0; 3];
                m.item.state_1200 = 1;
                if !target_room.is_null() && m.item.room != target_room {
                    m.item.room = target_room;
                    let host_node = m.item.host_node;
                    let _ = self.env.scene.place_world_relink(
                        host_node,
                        target_room,
                        spawn_pose,
                        false,
                    );
                } else {
                    if !target_room.is_null() {
                        m.item.room = target_room;
                    }
                    self.env.scene.sync_mover_node_pose(ball_mover, spawn_pose);
                }
            }
            if let Some(mp) = self.env.mp_sync.as_mut() {
                mp.truckball.ball_spawn_state = 2;
            }
            return;
        }

        // 3. Track last vehicle that contacted the ball (`q912.hit_mover`) and gate contact material.
        let (ball_pos, prev_pos, ball_radius, room_node, contact_mover, contact_mat, had_contact) = {
            let Some(m) = self.world.core.fleet.get(ball_mover) else {
                return;
            };
            (
                Vec3::new(m.item.mat500.m[9], m.item.mat500.m[10], m.item.mat500.m[11]),
                Vec3::new(m.item.mat548.m[9], m.item.mat548.m[10], m.item.mat548.m[11]),
                m.item.scale_f400.max(1.5),
                m.item.room,
                m.item.q912.hit_mover,
                m.item.q912.material,
                m.item.flags_900 != 0 || m.item.flags_896 != 0,
            )
        };

        if spawn_state == 2
            && had_contact
            && let Some(mp) = self.env.mp_sync.as_mut()
        {
            mp.truckball.ball_spawn_state = 0;
        }

        if let Some(hit_mover) = contact_mover {
            let knocker_slot = self.resolve_vr_slot_for_mover(hit_mover);
            if let Some(slot) = knocker_slot
                && let Some(mp) = self.env.mp_sync.as_mut()
            {
                mp.truckball.last_knocker_vr_slot = Some(slot);
            }
        }

        // 4. Inspect physics contact `q912.material` (`TrashItemAnm::OnContact`) and fallback
        // sweep `mat548 -> mat500` against `MTB/tb.b3d` `raw_kind == 20` `WallChain` gates.
        let gate_mat = if had_contact && contact_mover.is_none() {
            contact_mat.filter(|mat| mat.kind0 == 2 && mat.kind1 == 2)
        } else {
            None
        }
        .or_else(|| {
            self.env
                .scene
                .query_scene(
                    SceneQueryKind::ObstacleRay,
                    Some(ball_mover),
                    room_node,
                    prev_pos,
                    ball_pos,
                    ball_radius,
                )
                .and_then(|hit| hit.material)
                .filter(|mat| mat.kind0 == 2 && mat.kind1 == 2)
        });
        if let Some(mat) = gate_mat
            && let Some((amount, gate_switch_name)) = decode_truckball_gate_params(mat.params_bits)
        {
            let scorer = self
                .env
                .mp_sync
                .as_ref()
                .and_then(|mp| mp.truckball.last_knocker_vr_slot);
            if let Some(scorer_vr_slot) = scorer {
                let goal = TruckballGoalMsg {
                    net_cmd_id: net_command_id(ball_net_id),
                    scorer_vr_slot,
                    amount,
                    gate_switch_name,
                };
                self.trigger_truckball_goal_host(&goal);
            }
        }
    }

    /// Host entry point for a Truckball goal (used by live gate collision and tests).
    pub fn trigger_truckball_goal_host(&mut self, goal: &TruckballGoalMsg) {
        let mut msg = InetMessage::new();
        if msg.add_data_block(MSG_ITEM_BASE, &goal.encode()).is_ok()
            && let Some(mp) = self.env.mp_sync.as_mut()
        {
            mp.enqueue_broadcast(&msg);
            mp.truckball.ball_spawn_state = 1;
            mp.truckball.last_knocker_vr_slot = None;
        }
        self.apply_truckball_goal_notification(goal);
    }

    /// Applies a `980/10` Truckball goal notification (`TrashItemAnm::ShowKnockdown`).
    pub fn apply_truckball_goal_notification(&mut self, goal: &TruckballGoalMsg) {
        let now_s = self.env.clock.game_time;
        // Turn off previous lamp if still active, then turn on this gate's lamp for 2.0 s.
        let prev_lamp = self
            .env
            .mp_sync
            .as_mut()
            .and_then(|mp| mp.truckball.active_lamp_switch.take().map(|(s, _)| s));
        if let Some(old) = prev_lamp {
            self.env.update_switch("tb", &old, 0);
        }
        if !goal.gate_switch_name.is_empty() {
            self.env.update_switch("tb", &goal.gate_switch_name, 1);
            if let Some(mp) = self.env.mp_sync.as_mut() {
                mp.truckball.active_lamp_switch = Some((goal.gate_switch_name.clone(), now_s));
                mp.pending_ovation_sound = true;
            }
        }

        // Only the station that owns `scorer_vr_slot` adds to its score and broadcasts 953 / 952(3).
        let owns_scorer = self.env.mp_sync.as_ref().is_some_and(|mp| {
            mp.hosted_items.values().any(|h| match h {
                HostedNetKind::Vehicle { vr_id, .. } => *vr_id % 1000 == goal.scorer_vr_slot,
                HostedNetKind::Ball { .. } => false,
            })
        });
        if !owns_scorer {
            return;
        }
        if let Some(mp) = self.env.mp_sync.as_mut() {
            let idx = usize::from(mp.config.local_player_index).min(MAX_LOBBY_PLAYERS - 1);
            let outcome =
                bus_on_fare_step(idx as i32, mp.truckball_scores[idx], f64::from(goal.amount));
            mp.truckball_scores[idx] = outcome.new_money;
            let mut score_msg = InetMessage::new();
            if score_msg
                .add_data_block(MSG_RACE_SCORE, &outcome.msg_953)
                .is_ok()
            {
                mp.enqueue_broadcast(&score_msg);
            }
            if outcome.game_won {
                mp.pending_mp_end_game = Some(END_GAME_PHASE_NET_RESTART);
                let mut end_msg = InetMessage::new();
                if end_msg
                    .add_data_block(MSG_END_GAME, &outcome.msg_952)
                    .is_ok()
                {
                    mp.enqueue_broadcast(&end_msg);
                }
            } else {
                mp.pending_hud_message = Some(format!("${}", outcome.new_money as i32));
            }
        }
    }

    fn resolve_vr_slot_for_mover(&self, mover: MoverId) -> Option<i32> {
        let mp = self.env.mp_sync.as_ref()?;
        for h in mp.hosted_items.values() {
            if let HostedNetKind::Vehicle {
                mover: hm, vr_id, ..
            } = h
                && *hm == mover
            {
                return Some(*vr_id % 1000);
            }
        }
        for g in mp.guest_items.values() {
            if let GuestNetKind::Vehicle {
                mover: gm, vr_slot, ..
            } = g
                && *gm == mover
            {
                return Some(*vr_slot);
            }
        }
        None
    }

    /// Recovers the local player vehicle in multiplayer after critical wear (`health > 0.9`)
    /// or water/out-of-world triggers (`ev 16`, `ev 3264`) without triggering singleplayer Game Over.
    pub(crate) fn recover_mp_player_vehicle(&mut self, car: TruckCarId, min_safe_z: Option<f32>) {
        let body_pos = |host: &Self| -> Option<Vec3> {
            let body = host.world.core.vehicles.get(car)?.body;
            let m = host.world.core.fleet.get(body)?;
            Some(Vec3::new(
                m.item.mat500.m[9],
                m.item.mat500.m[10],
                m.item.mat500.m[11],
            ))
        };
        let before = body_pos(self);
        let _ = self.ui_call_911_recovery(false);
        let after = body_pos(self);
        let unmoved = matches!((before, after), (Some(b), Some(a)) if (a - b).length_sq() < 1e-4);
        let still_submerged = min_safe_z.is_some_and(|z| after.is_some_and(|a| a.z < z));
        if unmoved || still_submerged {
            self.recover_truckball_player_upright(car, min_safe_z);
            self.snap_player_chase_camera();
        }
    }

    /// Places the player vehicle upright at its current position (+0.5 m Z, or lifted above
    /// `min_safe_z` when recovering from water, with zero velocity/spin) without `AiWorld` lookup.
    pub(crate) fn recover_truckball_player_upright(
        &mut self,
        car: TruckCarId,
        min_safe_z: Option<f32>,
    ) {
        let Some(body_id) = self.world.core.vehicles.get(car).map(|v| v.body) else {
            return;
        };
        if let Some(m) = self.world.core.fleet.get_mut(body_id) {
            let a = matrix_to_angles(&m.item.mat500);
            let mut target_z = a[2] + 0.5;
            if let Some(safe_z) = min_safe_z
                && target_z < f64::from(safe_z)
            {
                target_z = f64::from(safe_z) + 1.5;
            }
            let upright = matrix_from_pose(a[0], a[1], target_z, a[3], 0.0, 0.0);
            m.item.mat500 = upright;
            m.item.mat548 = upright;
            m.item.mat596 = upright.inverse();
            m.item.mat3172 = upright;
            m.item.vel = [0.0; 3];
            m.item.world_spin = [0.0; 3];
            m.item.local_spin = [0.0; 3];
            let space_mat = m.item.mat692.mul_mat(&m.item.mat500);
            self.env.scene.sync_mover_node_pose(body_id, space_mat);
            if let Some(cab_id) = self.world.core.vehicles.get(car).and_then(|v| v.cab)
                && let Some(cab) = self.world.core.cabs.get_mut(cab_id)
            {
                cab.pose.mat16 = upright;
                cab.pose.vel_64 = Vec3::ZERO;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn net_veh_in_short_and_full_roundtrip_matches_enet_wire() {
        let mut snap = NetVehInSnapshot {
            wheel_count: 6,
            flags: NET_VEH_FLAG_FULL_PACKET,
            collision_detail: 5,
            fire_state: 2,
            fire_elapsed: 16.0,
            steer_byte: -42,
            contact_ref_z: 10.0,
            gear_index: 4,
            contact_mask: 0x0B,
            speed: 27.5,
            odometer: 123_400.0,
            engine_rpm: 55.0,
            throttle: 0.75,
            fuel_fraction: 0.6,
            breakdown_event: true,
            tire_puncture_event: false,
            engine_state: 3,
            is_auto_gearbox: true,
            gearbox_damage_level: 2,
            is_parking_brake_on: true,
            skid_pitch: 0.5,
            skid_intensity: 0.8,
            ..Default::default()
        };
        for i in 0..6 {
            snap.susp_travel_byte[i] = (i * 20) as u8;
            snap.wheel_spin_angle[i] = 0.3 * i as f32;
            snap.wheel_shake[i] = 0.2;
        }
        snap.support_on_solid = [1, 0, 1, 1];
        snap.contact_z = [9.5, 9.75, 9.25, 10.0];
        snap.contact_normals = [
            [0.1, -0.2, 0.0],
            [0.0, 0.0, 1.0],
            [-0.3, 0.4, 0.0],
            [0.5, 0.0, 0.0],
        ];

        let packed = pack_net_veh_in(&snap);
        assert_eq!(packed.len(), 52); // 34 + 3*6
        assert_eq!(u16::from_le_bytes([packed[0], packed[1]]), 52);
        assert_eq!(u16::from_le_bytes([packed[2], packed[3]]), 1);
        assert_eq!(packed[9] as i8, -42);

        let unpacked = unpack_net_veh_in(&packed, 6, 10.0).expect("valid full packet");
        assert_eq!(unpacked.collision_detail, 5);
        assert_eq!(unpacked.fire_state, 2);
        assert_eq!(unpacked.steer_byte, -42);
        assert_eq!(unpacked.gear_index, 4);
        assert_eq!(unpacked.contact_mask, 0x0B);
        assert_eq!(unpacked.support_on_solid, [1, 0, 1, 1]);
        assert!((unpacked.wheel_shake[0] - 0.2).abs() < 0.01);
        assert!((unpacked.contact_normals[2][2] - (1.0f32 - 0.09 - 0.16).sqrt()).abs() < 0.02);
        assert!((unpacked.speed - 27.5).abs() < 0.5);
        assert_eq!(unpacked.engine_state, 3);
        assert!(unpacked.is_auto_gearbox);
        assert!(unpacked.breakdown_event);
        assert!(!unpacked.tire_puncture_event);
        assert_eq!(unpacked.gearbox_damage_level, 2);
        assert!(unpacked.is_parking_brake_on);

        // Short packet keeps wire length mVipSize (52) while header w0 carries mComSize (42)
        snap.flags = 0;
        let short_packed = pack_net_veh_in(&snap);
        assert_eq!(short_packed.len(), 52);
        assert_eq!(u16::from_le_bytes([short_packed[0], short_packed[1]]), 42);
        let short_unpacked = unpack_net_veh_in(&short_packed, 6, 10.0).expect("valid short");
        assert_eq!(short_unpacked.steer_byte, -42);
        assert_eq!(short_unpacked.gear_index, 4);
    }

    #[test]
    fn net_pose_track_lerps_wrapped_angles_and_snaps_above_20m() {
        let mut track = NetPoseTrack::default();
        let p0 = [0.0, 0.0, 0.0, 3.0, 0.0, 0.0];
        let p1 = [10.0, 0.0, 0.0, -3.0, 0.0, 0.0];
        // First packet initializes arrival_ms and snaps
        assert!(!track.queue(p0, p0, 100.0));
        // Second packet 100 ms later within 20 m activates smooth lerp
        assert!(track.queue(p0, p1, 200.0));
        let mid = track.advance(250.0).expect("midway lerp");
        assert!((mid[0] - 5.0).abs() < 1e-4);
        // Shortest path from +3.0 to -3.0 crosses +pi (~3.14159)
        assert!(
            mid[3].abs() > 3.1,
            "expected wrapped angle near pi, got {}",
            mid[3]
        );
        // Jump > 20 m snaps immediately
        let far = [100.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        assert!(!track.queue(mid, far, 300.0));
        assert!(!track.active);
    }

    #[test]
    fn net_pose_track_retargets_same_tick_bursts_and_smooths_jitter() {
        let mut track = NetPoseTrack::default();
        let p0 = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let p1 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let p2 = [2.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let p3 = [3.0, 0.0, 0.0, 0.0, 0.0, 0.0];

        assert!(!track.queue(p0, p0, 100.0));
        assert!(track.queue(p0, p1, 133.333));
        // Second packet drained in the exact same tick (`last_step == 0.0`) must retarget
        // smoothly instead of snapping (`queue` returns `true` and `shown` stays at `p0`).
        assert!(track.queue(p0, p2, 133.333));
        assert!(track.active);
        assert_eq!(track.shown, p0);
        let mid = track.advance(150.0).expect("smooth advance after burst");
        assert!(
            mid[0] > 0.1 && mid[0] < 1.9,
            "burst must interpolate smoothly, got x={}",
            mid[0]
        );

        // Alternating 16.7 ms / 50 ms Wi-Fi jitter builds jitter cushion so duration exceeds 33 ms.
        assert!(track.queue(mid, p3, 183.333));
        assert!(track.duration_ms > 35.0);
    }

    #[test]
    fn send_due_keeps_steady_30hz_cadence_at_60hz_sim() {
        let mut mp = MpWorldSyncState::new(MultiplayerStartConfig {
            send_rate_hz: 30,
            ..Default::default()
        });
        let step_ms = 1000.0 / 60.0;
        let mut now_ms = 0.0;
        let mut last_send_tick = 0usize;
        for tick in 1..=200 {
            now_ms += step_ms;
            mp.update_send_due(now_ms);
            if mp.net_send_due {
                assert_eq!(
                    tick - last_send_tick,
                    2,
                    "expected exact 2-tick (30 Hz) gap at tick {tick}"
                );
                last_send_tick = tick;
            }
        }
    }

    #[test]
    fn truckball_goal_msg_and_gate_params_roundtrip() {
        let msg = TruckballGoalMsg {
            net_cmd_id: net_command_id(compute_vr_net_id(TRUCKBALL_BALL_VR_ID)),
            scorer_vr_slot: 1,
            amount: 400.0,
            gate_switch_name: "tbLamp3Key".to_owned(),
        };
        let raw = msg.encode();
        assert_eq!(raw.len(), 20 + 11);
        assert_eq!(TruckballGoalMsg::decode(&raw), Some(msg));

        // Gate params: $400 + "tbLamp3Key\0"
        let mut s = [0u8; 12];
        s[..10].copy_from_slice(b"tbLamp3Key");
        let params = [
            400.0f32.to_bits(),
            u32::from_le_bytes(s[0..4].try_into().unwrap()),
            u32::from_le_bytes(s[4..8].try_into().unwrap()),
            u32::from_le_bytes(s[8..12].try_into().unwrap()),
        ];
        assert_eq!(
            decode_truckball_gate_params(params),
            Some((400.0, "tbLamp3Key".to_owned()))
        );
    }

    #[test]
    fn scoreboard_orders_truckball_descending_and_requires_nonzero_score() {
        let ai = AiWorld::default();
        let nicks = vec!["Host".to_owned(), "Guest".to_owned()];
        let zero_scores = [0.0; MAX_LOBBY_PLAYERS];
        let (rows, res) = build_net_race_results(
            MultiplayerRaceType::Truckball,
            &ai,
            &nicks,
            &zero_scores,
            "Host",
        );
        assert!(rows.is_empty());
        assert_eq!(res, MpMatchResult::NoResult);

        let mut scores = [0.0; MAX_LOBBY_PLAYERS];
        scores[0] = 400.0;
        scores[1] = 1000.0;
        let (rows, res_host) =
            build_net_race_results(MultiplayerRaceType::Truckball, &ai, &nicks, &scores, "Host");
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].name, "Guest");
        assert_eq!(rows[0].value, 1000.0);
        assert_eq!(res_host, MpMatchResult::Lost);

        let (_, res_guest) = build_net_race_results(
            MultiplayerRaceType::Truckball,
            &ai,
            &nicks,
            &scores,
            "Guest",
        );
        assert_eq!(res_guest, MpMatchResult::Won);
    }

    #[test]
    fn untrusted_wire_packets_fail_closed_without_hanging_or_panicking() {
        // 1. Angle wrapping never hangs on Inf, NaN, or 1e30.
        assert_eq!(blend_net_angle(0.0, f32::INFINITY, 0.5), 0.0);
        assert_eq!(blend_net_angle(0.0, f32::NEG_INFINITY, 0.5), 0.0);
        assert_eq!(blend_net_angle(0.0, f32::NAN, 0.5), 0.0);
        assert!(blend_net_angle(0.0, 1e30_f32, 0.5).is_finite());

        // 2. NetPoseTrack rejects non-finite poses.
        let mut track = NetPoseTrack::default();
        assert!(!track.queue([0.0; 6], [f32::INFINITY, 0.0, 0.0, 0.0, 0.0, 0.0], 100.0));
        assert!(!track.active);

        // 3. TruckballGoalMsg rejects NaN / zero / negative amounts.
        for bad_amt in [f32::NAN, f32::INFINITY, 0.0, -50.0] {
            let raw = TruckballGoalMsg {
                net_cmd_id: 123,
                scorer_vr_slot: 0,
                amount: bad_amt,
                gate_switch_name: "tbLamp1Key".to_owned(),
            }
            .encode();
            assert_eq!(TruckballGoalMsg::decode(&raw), None);
        }

        // 4. Overflow-safe command ID helper.
        assert_eq!(checked_net_command_id(i32::MAX), None);
        assert_eq!(checked_net_command_id(i32::MAX - 2), None);
        assert_eq!(checked_net_command_id(1000), Some(1003));

        // 5. Hostile InetMessages against a live NativeWorldHost must not panic or leak pose tracks.
        let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
        let mut host = NativeWorldHost::new(vfs);
        host.env.mp_sync = Some(MpWorldSyncState::new(MultiplayerStartConfig {
            is_host: false,
            race_type: MultiplayerRaceType::Circuit,
            ..MultiplayerStartConfig::default()
        }));

        let mut bad_msg = InetMessage::new();
        bad_msg.add_pose_block(i32::MIN, [0.0; 6], 0);
        bad_msg.add_pose_block(999_999, [1.0, 2.0, 3.0, 0.0, 0.0, 0.0], 0);
        bad_msg.add_pose_block(1001, [f32::NAN, 0.0, 0.0, 1e30, 0.0, 0.0], 0);
        let bad_birth = NetItemBirthRecord {
            module_name: b"dr".to_vec(),
            container_name: b"room_dr_000".to_vec(),
            node_name: b"Peterbilt".to_vec(),
            pose: [f32::NAN; 12],
            node_radius: f32::INFINITY,
            task_id: 0,
            vr_index: 100_000,
            net_id: i32::MAX,
        };
        let _ = bad_msg.add_data_block(MSG_ITEM_BIRTH, &bad_birth.encode());
        let bad_weather = WeatherSyncRecord {
            time_start: f32::NAN,
            weather_start: f32::INFINITY,
            weather_target: Some(f32::NAN),
        };
        let _ = bad_msg.add_data_block(MSG_WEATHER, &bad_weather.encode());
        let stray_goal = TruckballGoalMsg {
            net_cmd_id: net_command_id(compute_vr_net_id(TRUCKBALL_BALL_VR_ID)),
            scorer_vr_slot: 0,
            amount: 1000.0,
            gate_switch_name: "tbLamp1Key".to_owned(),
        };
        let _ = bad_msg.add_data_block(MSG_ITEM_BASE, &stray_goal.encode());
        host.process_incoming_net_packet(2, bad_msg.as_bytes());

        let mp = host.env.mp_sync.as_ref().unwrap();
        assert!(
            mp.guest_pose_tracks.is_empty(),
            "unknown net_ids must not allocate tracks"
        );
        assert!(mp.guest_items.is_empty());
        assert_eq!(
            mp.pending_mp_end_game, None,
            "stray 980/10 in Circuit must be ignored"
        );
        assert!(host.world.core.weather.state.hour.is_finite());

        // 6. `991` guard rejects bad protocol version and duplicate AI player names.
        let mut bad_ver = Vec::new();
        bad_ver.extend_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
        bad_ver.extend_from_slice(b"NewPlayer\0");
        assert!(host.accept_ai_new_player_name(&bad_ver).is_none());

        host.world.ai.add_player("Existing".to_owned());
        let mut dup = Vec::new();
        dup.extend_from_slice(&openkor_ai::net::NET_PROTOCOL_VERSION.to_le_bytes());
        dup.extend_from_slice(b"Existing\0");
        assert!(host.accept_ai_new_player_name(&dup).is_none());

        let mut ok_new = Vec::new();
        ok_new.extend_from_slice(&openkor_ai::net::NET_PROTOCOL_VERSION.to_le_bytes());
        ok_new.extend_from_slice(b"FreshPlayer\0");
        assert_eq!(
            host.accept_ai_new_player_name(&ok_new).as_deref(),
            Some("FreshPlayer")
        );
    }

    #[test]
    fn trial_two_checkpoints_one_lap_finishes_on_second_checkpoint() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !dir.join("MTR").join("tr.b3d").is_file() {
            return;
        }
        let vfs: Arc<dyn openkor_vfs::Vfs> = Arc::new(openkor_vfs::HostFs::with_root(&dir));
        let mut host = NativeWorldHost::new(vfs);
        host.start_multiplayer_game(MultiplayerStartConfig {
            race_type: MultiplayerRaceType::Trial,
            is_host: true,
            ..MultiplayerStartConfig::default()
        })
        .expect("start Trial");
        let pcar = host
            .world
            .core
            .player_view
            .player_car
            .expect("Trial player car");
        let mat = Mat3x4::IDENTITY.m;
        let ev = |b: i32| crate::host::WorldEventItem {
            a: 7,
            b,
            has_data: false,
            data: [0.0; 4],
        };
        // Start the race as after the green start light (`race_state() == 1`, human flag `0x4000`).
        host.world.with_ai(&mut host.env, |ai, ah| {
            let _ = ai.start_races(ah);
        });
        // Out-of-order checkpoint 2 before 0/1 must not finish.
        host.handle_player_world_event(pcar, &mat, &ev(2));
        assert_eq!(host.env.mp_sync.as_ref().unwrap().pending_mp_end_game, None);
        // Sequential 0 -> 1 -> 2 finishes Trial in 1 lap.
        host.handle_player_world_event(pcar, &mat, &ev(0));
        host.handle_player_world_event(pcar, &mat, &ev(1));
        assert_eq!(host.env.mp_sync.as_ref().unwrap().pending_mp_end_game, None);
        host.handle_player_world_event(pcar, &mat, &ev(2));
        assert_eq!(
            host.env.mp_sync.as_ref().unwrap().pending_mp_end_game,
            Some(END_GAME_PHASE_NET_RESTART)
        );
    }

    #[test]
    fn guest_room_reparent_peer_disconnect_cleanup_spawn_cap_and_net_flag() {
        let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../../game");
        if !dir.join("MENV").join("dr.b3d").is_file() {
            return;
        }
        let vfs: Arc<dyn openkor_vfs::Vfs> = Arc::new(openkor_vfs::HostFs::with_root(&dir));
        let mut host = NativeWorldHost::new(vfs);
        host.start_multiplayer_game(MultiplayerStartConfig {
            race_type: MultiplayerRaceType::Circuit,
            is_host: true,
            ..MultiplayerStartConfig::default()
        })
        .expect("start Circuit");
        assert!(
            host.world.core.ai_drivers.net_game_1316,
            "MP must set net_game_1316"
        );

        // Pick two distinct populated live rooms from the mounted Trial scene, using their own
        // sphere centers so BSP/portal insertion keeps the guest inside the requested room.
        let rooms: Vec<(openkor_scene::NodeId, String, openkor_math::Vec3)> = host
            .env
            .scene
            .graph
            .rooms()
            .iter()
            .filter_map(|&nid| {
                host.env
                    .scene
                    .graph
                    .node(nid)
                    .filter(|n| {
                        !n.name.is_empty() && n.slots.first().is_some_and(|s| !s.is_empty())
                    })
                    .map(|n| (nid, n.name.clone(), n.sphere.center))
            })
            .take(2)
            .collect();
        assert!(rooms.len() >= 2, "Trial scene must expose at least 2 rooms");
        let (room0_nid, ref room0_name, room0_center) = rooms[0];
        let (room1_nid, ref room1_name, room1_center) = rooms[1];

        let mut pose0 = Mat3x4::IDENTITY.m;
        pose0[9] = room0_center.x;
        pose0[10] = room0_center.y;
        pose0[11] = room0_center.z;

        let mut birth_msg = InetMessage::new();
        let rec = NetItemBirthRecord {
            module_name: Vec::new(),
            container_name: encode_cp1251(room0_name),
            node_name: Vec::new(),
            pose: pose0,
            node_radius: 4.0,
            task_id: 0,
            vr_index: 100_001,
            net_id: 2000,
        };
        birth_msg
            .add_data_block(MSG_ITEM_BIRTH, &rec.encode())
            .unwrap();
        host.process_incoming_net_packet(77, birth_msg.as_bytes());
        assert_eq!(host.env.mp_sync.as_ref().unwrap().guest_items.len(), 1);
        let guest_mover = host.guest_mover(2000).expect("guest spawned");
        let guest_nid = NativeSceneAdapter::decode_node(
            host.world
                .core
                .fleet
                .get(guest_mover)
                .unwrap()
                .item
                .host_node,
        )
        .expect("guest host node");
        assert_eq!(host.env.scene.graph.node_root(guest_nid), room0_nid);

        // Move guest pose to `room1_center`, then send room change payload -> must reparent into `room1_nid`.
        host.apply_guest_wire_pose(
            2000,
            [
                room1_center.x,
                room1_center.y,
                room1_center.z,
                0.0,
                0.0,
                0.0,
            ],
        );
        let mut room_msg = InetMessage::new();
        let rp = NetItemRoomPayload {
            room_name: encode_cp1251(room1_name),
            module_name: Vec::new(),
        };
        room_msg
            .add_data_block(2002, &rp.encode().unwrap())
            .unwrap();
        host.process_incoming_net_packet(77, room_msg.as_bytes());
        assert_eq!(
            host.env.scene.graph.node_root(guest_nid),
            room1_nid,
            "guest={guest_nid:?} room0={room0_nid:?}({room0_name}) room1={room1_nid:?}({room1_name}) room1_root={:?} parent={:?} root_name={:?}",
            host.env.scene.graph.node_root(room1_nid),
            host.env.scene.graph.node(guest_nid).and_then(|n| n.parent),
            host.env
                .scene
                .graph
                .node(host.env.scene.graph.node_root(guest_nid))
                .map(|n| n.name.as_str()),
        );

        // Subsequent pose update in the new room relinks via `place_world_relink` cleanly.
        let mut pose_msg = InetMessage::new();
        let _ = pose_msg.add_pose_block(2001, [1.0, 2.0, 3.0, 0.0, 0.0, 0.0], 0);
        host.process_incoming_net_packet(77, pose_msg.as_bytes());
        assert_eq!(host.env.scene.graph.node_root(guest_nid), room1_nid);

        // Spoofed item-death (`IntPair { id: 2000, value: 0 }`) from another peer (88) must be rejected.
        let mut spoof_kill = InetMessage::new();
        let _ = spoof_kill.add_int_pair_block(2000, 0);
        host.process_incoming_net_packet(88, spoof_kill.as_bytes());
        assert!(
            host.env
                .mp_sync
                .as_ref()
                .unwrap()
                .guest_items
                .contains_key(&2000),
            "non-owning peer must not be able to despawn another peer's vehicle"
        );

        // Spawn cap rejects births beyond MAX_MP_GUEST_ITEMS.
        for i in 1..=(MAX_MP_GUEST_ITEMS as i32 + 10) {
            let mut m = InetMessage::new();
            let mut r = rec.clone();
            r.net_id = 2000 + i * 10;
            r.vr_index = 100_001 + i;
            m.add_data_block(MSG_ITEM_BIRTH, &r.encode()).unwrap();
            host.process_incoming_net_packet(88, m.as_bytes());
        }
        assert_eq!(
            host.env.mp_sync.as_ref().unwrap().guest_items.len(),
            MAX_MP_GUEST_ITEMS
        );

        // Legitimate owner (peer 88) CAN despawn its own item 2010 via `IntPair { id: 2010, value: 0 }`.
        let mut owner_kill = InetMessage::new();
        let _ = owner_kill.add_int_pair_block(2010, 0);
        host.process_incoming_net_packet(88, owner_kill.as_bytes());
        assert!(
            !host
                .env
                .mp_sync
                .as_ref()
                .unwrap()
                .guest_items
                .contains_key(&2010)
        );

        // Peer 77 disconnects via transport -> its guest item 2000 is removed cleanly.
        struct LeaveOnceTransport(Option<TransportEvent>);
        impl SessionTransport for LeaveOnceTransport {
            fn configure(&mut self, _: u16, _: &str) {}
            fn host(&mut self, _: usize) -> openkor_net::transport::JoinResult {
                openkor_net::transport::JoinResult::Ready
            }
            fn join(&mut self) -> openkor_net::transport::JoinResult {
                openkor_net::transport::JoinResult::Ready
            }
            fn close(&mut self) {}
            fn local_player_id(&self) -> u32 {
                1
            }
            fn remote_players(&self) -> Vec<u32> {
                vec![88]
            }
            fn send(&mut self, _: u32, _: &[u8]) {}
            fn receive(&mut self) -> Option<TransportEvent> {
                self.0.take()
            }
        }
        let mut tr = LeaveOnceTransport(Some(TransportEvent::PlayerLeft { player_id: 77 }));
        host.pump_multiplayer_transport(&mut tr);
        assert!(
            !host
                .env
                .mp_sync
                .as_ref()
                .unwrap()
                .guest_items
                .contains_key(&2000)
        );
        assert!(host.env.scene.graph.node(guest_nid).is_none());

        host.unload_world();
        assert!(!host.world.core.ai_drivers.net_game_1316);
    }

    /// Spawns a minimal vehicle + mover + cab on an asset-free `MemoryVfs` `NativeWorldHost`.
    fn spawn_minimal_test_car(
        host: &mut NativeWorldHost,
        net_cmd_id: i32,
        vr_id: i32,
        pos: [f32; 3],
    ) -> (TruckCarId, MoverId) {
        let mut mat = Mat3x4::IDENTITY;
        mat.m[9] = pos[0];
        mat.m[10] = pos[1];
        mat.m[11] = pos[2];
        let cab_id = host.world.core.spawn_cab(
            HostNodeHandle::NULL,
            mat,
            0,
            Mat3x4::IDENTITY,
            None,
            &mut host.env,
        );
        let params = SpawnMoverParams {
            kind: MoverKind::VehicleBody,
            host_node: HostNodeHandle::NULL,
            room: HostNodeHandle::NULL,
            parent_mat: mat,
            local_mat: mat,
            scale: 2.0,
            net_id: net_cmd_id,
            resource_id: vr_id,
            preallocated_object_id: None,
            node_name: format!("test_car_{vr_id}"),
            resource_cluster_name: String::new(),
        };
        let mover = host.world.core.spawn_mover(&params, &mut host.env);
        let car = host.world.core.vehicles.spawn_vehicle_full(
            mover,
            cab_id,
            0,
            None,
            vr_id,
            VehicleKind::Standard,
            CabDispatchKind::PhysicsOnly,
            &mut host.world.core.cabs,
            &host.world.core.catalog,
            &mut host.env,
        );
        if let Some(m) = host.world.core.fleet.get_mut(mover) {
            m.item.net_id_1188 = net_cmd_id;
        }
        (car, mover)
    }

    #[test]
    fn ring_trial_finish_broadcasts_992_before_952_in_single_packet() {
        let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
        let mut host = NativeWorldHost::new(vfs);
        host.env.mp_sync = Some(MpWorldSyncState::new(MultiplayerStartConfig {
            is_host: false,
            race_type: MultiplayerRaceType::Trial,
            local_transport_id: 2,
            remote_transport_ids: vec![HOST_PLAYER_ID],
            ..MultiplayerStartConfig::default()
        }));

        let pid = host.world.ai.add_player("ClientFinisher".to_owned());
        if let Some(pl) = host.world.ai.players.get_mut(&pid) {
            pl.kind = 1;
            pl.flags = 0x4000;
            pl.dw712 = 2;
            pl.d800 = 42.5;
            pl.dirty_sync = false;
            pl.last_synced_flags = 0x4000;
            pl.last_synced_state = pl.state;
        }
        host.world.ai.globals.i6e0 = 1;
        let (pcar, _mover) = spawn_minimal_test_car(&mut host, 1003, 100_001, [0.0, 0.0, 0.0]);
        host.world.core.vehicles.get_mut(pcar).unwrap().player = Some(pid);

        let ev = |b: i32| crate::host::WorldEventItem {
            a: 7,
            b,
            has_data: false,
            data: [0.0; 4],
        };
        let mat = Mat3x4::IDENTITY.m;
        host.handle_player_world_event(pcar, &mat, &ev(0));
        host.handle_player_world_event(pcar, &mat, &ev(1));
        host.handle_player_world_event(pcar, &mat, &ev(2));

        let mp = host.env.mp_sync.as_ref().unwrap();
        assert_eq!(mp.pending_mp_end_game, Some(END_GAME_PHASE_NET_RESTART));
        let (_, raw) = mp
            .outgoing_immediate
            .back()
            .expect("finish must enqueue broadcast");
        let msg = InetMessage::from_bytes(raw).expect("valid InetMessage");
        let mut saw_992 = None;
        let mut saw_952 = None;
        for (idx, b) in msg.blocks().enumerate() {
            if let InetBlock::Data { id, payload } = b {
                if id == MSG_PLAYER_STATE {
                    saw_992 = Some((idx, payload.to_vec()));
                } else if id == MSG_END_GAME {
                    let rec = EndGameRecord::decode(payload).expect("952");
                    saw_952 = Some((idx, rec.phase));
                }
            }
        }
        let (idx_992, payload_992) = saw_992.expect("MSG_PLAYER_STATE 992 must be present");
        let (idx_952, phase) = saw_952.expect("MSG_END_GAME 952 must be present");
        assert!(idx_992 < idx_952, "992 must precede 952 in same packet");
        assert_eq!(phase, END_GAME_PHASE_NET_RESTART);
        assert_eq!(
            AiWorld::peek_player_net_savex_name(&payload_992).as_deref(),
            Some("ClientFinisher")
        );
        // Must contain `PLYD` (with `NBLK` carrying `d800`), not `PLYX`.
        assert!(
            payload_992.windows(4).any(|w| w == b"PLYD"),
            "finish 992 must force PLYD/NBLK encoding so peers receive d800"
        );
    }

    #[test]
    fn mp_wreck_and_water_triggers_recover_without_singleplayer_gameover() {
        let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
        let mut host = NativeWorldHost::new(vfs);
        host.env.mp_sync = Some(MpWorldSyncState::new(MultiplayerStartConfig {
            is_host: true,
            race_type: MultiplayerRaceType::Trial,
            ..MultiplayerStartConfig::default()
        }));

        let (pcar, mover) = spawn_minimal_test_car(&mut host, 1003, 100_000, [10.0, 20.0, 2.0]);
        host.world.core.player_view.player_car = Some(pcar);

        // Water trigger (`ev 16`) with water plane at z = 5.0 while car is at z = 2.0.
        let mut mat = Mat3x4::IDENTITY.m;
        mat[9] = 10.0;
        mat[10] = 20.0;
        mat[11] = 2.0;
        let water_ev = crate::host::WorldEventItem {
            a: 16,
            b: 0,
            has_data: true,
            data: [5.0, 0.0, 0.0, 0.0],
        };
        host.handle_player_world_event(pcar, &mat, &water_ev);
        assert!(!host.env.play_trirr_movie);
        assert_eq!(host.env.ui_events.pending_end_game, None);
        let z_after = host.world.core.fleet.get(mover).unwrap().item.mat500.m[11];
        assert!(
            z_after >= 5.0,
            "water recovery must lift vehicle above water plane (got z={z_after})"
        );

        // Out-of-world trigger (`ev 3264`) also recovers without Game Over.
        let oow_ev = crate::host::WorldEventItem {
            a: 3264,
            b: 0,
            has_data: false,
            data: [0.0; 4],
        };
        host.handle_player_world_event(pcar, &mat, &oow_ev);
        assert!(!host.env.play_trirr_movie);
        assert_eq!(host.env.ui_events.pending_end_game, None);
    }

    #[test]
    fn incoming_packet_ownership_host_authority_and_980_hardening() {
        let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
        let mut host = NativeWorldHost::new(vfs);
        host.env.mp_sync = Some(MpWorldSyncState::new(MultiplayerStartConfig {
            is_host: true,
            race_type: MultiplayerRaceType::Truckball,
            local_transport_id: HOST_PLAYER_ID,
            remote_transport_ids: vec![2, 3],
            ..MultiplayerStartConfig::default()
        }));

        // Host vehicle (net_id=1000, cmd_id=1003) and Peer 2 guest vehicle (net_id=2000, cmd_id=2003).
        let (host_car, host_mover) =
            spawn_minimal_test_car(&mut host, 1003, 100_000, [0.0, 0.0, 0.0]);
        let (guest_car, guest_mover) =
            spawn_minimal_test_car(&mut host, 2003, 100_001, [50.0, 0.0, 0.0]);
        let (_unreg_car, unreg_mover) =
            spawn_minimal_test_car(&mut host, 0, 100_099, [99.0, 0.0, 0.0]);
        host.world
            .core
            .vehicles
            .get_mut(host_car)
            .unwrap()
            .fuel_20988 = 1.0;
        // Clear setup-only missing-catalog fatal so we assert strictly on incoming packet handling.
        host.env.log.fatal_message = None;

        if let Some(mp) = host.env.mp_sync.as_mut() {
            mp.hosted_items.insert(
                1000,
                HostedNetKind::Vehicle {
                    car: host_car,
                    mover: host_mover,
                    vr_id: 100_000,
                    car_type: 0,
                    color: 0,
                },
            );
            mp.guest_items.insert(
                2000,
                GuestNetKind::Vehicle {
                    owner_peer: 2,
                    car: guest_car,
                    mover: guest_mover,
                    vr_id: 100_001,
                    vr_slot: 1,
                    color: 0,
                },
            );
        }

        // Foreign AI player owned by Peer 2 + local AI player owned by Host.
        let host_ai = host.world.ai.add_player("HostAI".to_owned());
        host.world.ai.players.get_mut(&host_ai).unwrap().dw712 = HOST_PLAYER_ID;
        host.world.ai.players.get_mut(&host_ai).unwrap().d800 = 11.0;
        let peer2_ai = host.world.ai.add_player("Peer2AI".to_owned());
        {
            let pl = host.world.ai.players.get_mut(&peer2_ai).unwrap();
            pl.flags |= 0x100;
            pl.dw712 = 2;
            pl.d800 = 22.0;
        }

        // 1. Peer 3 spoofing Pose, +3 vel, +4 flags, 980/9 on Peer 2's guest item must be rejected.
        let mut spoof = InetMessage::new();
        spoof.add_pose_block(2001, [123.0, 0.0, 0.0, 0.0, 0.0, 0.0], 0);
        let mut vel_bytes = [0u8; 24];
        vel_bytes[0..4].copy_from_slice(&55.0f32.to_le_bytes());
        spoof.add_data_block(2003, &vel_bytes).unwrap();
        spoof
            .add_data_block(2004, &0x1234_i32.to_le_bytes())
            .unwrap();
        // 2. Client spoofing host-only control messages (952/4, 952/6, 954, 955, 981, 994, 980/10, 900 ball).
        spoof
            .add_data_block(
                MSG_END_GAME,
                &EndGameRecord {
                    phase: END_GAME_PHASE_HOST_LEFT,
                }
                .encode(),
            )
            .unwrap();
        spoof
            .add_data_block(
                MSG_END_GAME,
                &EndGameRecord {
                    phase: END_GAME_PHASE_EXIT_TO_MENU,
                }
                .encode(),
            )
            .unwrap();
        spoof
            .add_data_block(MSG_RESTART_RACE, &RestartRaceRecord.encode())
            .unwrap();
        spoof
            .add_data_block(MSG_SERVER_ID, &3u32.to_le_bytes())
            .unwrap();
        let goal = TruckballGoalMsg {
            net_cmd_id: net_command_id(compute_vr_net_id(TRUCKBALL_BALL_VR_ID)),
            scorer_vr_slot: 1,
            amount: 500.0,
            gate_switch_name: "tbLamp1Key".to_owned(),
        };
        spoof.add_data_block(MSG_ITEM_BASE, &goal.encode()).unwrap();
        let spoof_ball = NetItemBirthRecord {
            module_name: b"tb".to_vec(),
            container_name: b"room_tb_000".to_vec(),
            node_name: b"ball".to_vec(),
            pose: Mat3x4::IDENTITY.m,
            node_radius: 1.5,
            task_id: 0,
            vr_index: TRUCKBALL_BALL_VR_ID,
            net_id: 9990,
        };
        spoof
            .add_data_block(MSG_ITEM_BIRTH, &spoof_ball.encode())
            .unwrap();
        // 3. Spoofed 980/9 draining host fuel (off=20988) and out-of-range offset (>= 21880).
        let mut drain_fuel = Vec::new();
        drain_fuel.extend_from_slice(&1003_i32.to_le_bytes());
        drain_fuel.extend_from_slice(&9_i32.to_le_bytes());
        drain_fuel.extend_from_slice(&20988_i32.to_le_bytes());
        drain_fuel.extend_from_slice(&4_i32.to_le_bytes());
        drain_fuel.extend_from_slice(&0.0_f32.to_le_bytes());
        spoof.add_data_block(MSG_ITEM_BASE, &drain_fuel).unwrap();

        let mut oob_guest = Vec::new();
        oob_guest.extend_from_slice(&2003_i32.to_le_bytes());
        oob_guest.extend_from_slice(&9_i32.to_le_bytes());
        oob_guest.extend_from_slice(&99_999_i32.to_le_bytes());
        oob_guest.extend_from_slice(&4_i32.to_le_bytes());
        oob_guest.extend_from_slice(&0_i32.to_le_bytes());
        spoof.add_data_block(MSG_ITEM_BASE, &oob_guest).unwrap();

        // 4. Spoofed 980 with cmd_id == 0 and kind == 12 (`SceneObj_PlaceByName`).
        let mut zero_cmd = Vec::new();
        zero_cmd.extend_from_slice(&0_i32.to_le_bytes());
        zero_cmd.extend_from_slice(&12_i32.to_le_bytes());
        zero_cmd.extend_from_slice(b"no_nul_terminator");
        spoof.add_data_block(MSG_ITEM_BASE, &zero_cmd).unwrap();

        // 5. Spoofed 980/1 with wild velocity (1e30) against host vehicle (must NOT call on_fatal).
        let mut wild_hit = vec![0u8; 296];
        wild_hit[0..4].copy_from_slice(&1003_i32.to_le_bytes());
        wild_hit[4..8].copy_from_slice(&1_i32.to_le_bytes());
        wild_hit[8..12].copy_from_slice(&2003_i32.to_le_bytes());
        wild_hit[272..276].copy_from_slice(&1e30_f32.to_le_bytes());
        spoof.add_data_block(MSG_ITEM_BASE, &wild_hit).unwrap();

        // 6. Peer 3 spoofing 992 for HostAI and Peer2AI.
        host.world.ai.players.get_mut(&host_ai).unwrap().dirty_sync = true;
        let host_savex = host.world.ai.encode_player_net_savex(host_ai).unwrap();
        spoof.add_data_block(MSG_PLAYER_STATE, &host_savex).unwrap();
        host.world.ai.players.get_mut(&peer2_ai).unwrap().dirty_sync = true;
        let peer2_savex = host.world.ai.encode_player_net_savex(peer2_ai).unwrap();
        spoof
            .add_data_block(MSG_PLAYER_STATE, &peer2_savex)
            .unwrap();

        host.process_incoming_net_packet(3, spoof.as_bytes());

        // Also test Peer 2 (owner of guest 2003) sending out-of-range 980/9 and kind==12 on its own guest.
        let mut own_bad = InetMessage::new();
        own_bad.add_data_block(MSG_ITEM_BASE, &oob_guest).unwrap();
        let mut own_place = Vec::new();
        own_place.extend_from_slice(&2003_i32.to_le_bytes());
        own_place.extend_from_slice(&12_i32.to_le_bytes());
        own_place.extend_from_slice(b"unterminated");
        own_bad.add_data_block(MSG_ITEM_BASE, &own_place).unwrap();
        host.process_incoming_net_packet(2, own_bad.as_bytes());

        let mp = host.env.mp_sync.as_ref().unwrap();
        assert_eq!(mp.pending_mp_end_game, None);
        assert!(!mp.pending_mp_restart);
        assert!(mp.truckball.ball_mover.is_none());
        assert_eq!(mp.truckball_scores[1], 0.0);
        assert!(mp.guest_pose_tracks.is_empty());
        assert_eq!(
            host.world.core.fleet.get(guest_mover).unwrap().item.vel,
            [0.0; 3]
        );
        assert_eq!(
            host.world
                .core
                .fleet
                .get(guest_mover)
                .unwrap()
                .item
                .flags_900,
            0
        );
        assert_eq!(
            host.world.core.fleet.get(unreg_mover).unwrap().item.vel,
            [0.0; 3]
        );
        assert_eq!(
            host.world.core.vehicles.get(host_car).unwrap().fuel_20988,
            1.0
        );
        assert!(
            host.env.log.fatal_message.is_none(),
            "hostile 980 packets must never trigger on_fatal: {:?}",
            host.env.log.fatal_message
        );
    }

    #[test]
    fn player_left_cleans_foreign_ai_and_lobby_slot_and_long_nick_wins_truckball() {
        let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
        let mut host = NativeWorldHost::new(vfs);
        host.env.mp_sync = Some(MpWorldSyncState::new(MultiplayerStartConfig {
            is_host: true,
            race_type: MultiplayerRaceType::Trial,
            players_count: 3,
            lobby_nicknames: vec![
                "Host".to_owned(),
                "ClientB".to_owned(),
                "ClientC".to_owned(),
            ],
            local_transport_id: HOST_PLAYER_ID,
            remote_transport_ids: vec![2, 3],
            peer_slots: BTreeMap::from([(HOST_PLAYER_ID, 0), (2, 1), (3, 2)]),
            ..MultiplayerStartConfig::default()
        }));
        host.env.mp_sync.as_mut().unwrap().loaded_flags[1] = true;

        let local_pid = host.world.ai.add_player("Host".to_owned());
        host.world.ai.players.get_mut(&local_pid).unwrap().dw712 = HOST_PLAYER_ID;
        let peer2_pid = host.world.ai.add_player("ClientB".to_owned());
        {
            let pl = host.world.ai.players.get_mut(&peer2_pid).unwrap();
            pl.flags |= 0x100;
            pl.dw712 = 2;
        }
        let rng_before = host.world.ai.world_rng;

        struct LeavePeer2(Option<TransportEvent>);
        impl SessionTransport for LeavePeer2 {
            fn configure(&mut self, _: u16, _: &str) {}
            fn host(&mut self, _: usize) -> openkor_net::transport::JoinResult {
                openkor_net::transport::JoinResult::Ready
            }
            fn join(&mut self) -> openkor_net::transport::JoinResult {
                openkor_net::transport::JoinResult::Ready
            }
            fn close(&mut self) {}
            fn local_player_id(&self) -> u32 {
                HOST_PLAYER_ID
            }
            fn remote_players(&self) -> Vec<u32> {
                vec![3]
            }
            fn send(&mut self, _: u32, _: &[u8]) {}
            fn receive(&mut self) -> Option<TransportEvent> {
                self.0.take()
            }
        }

        let mut tr = LeavePeer2(Some(TransportEvent::PlayerLeft { player_id: 2 }));
        host.pump_multiplayer_incoming(&mut tr);

        assert!(host.world.ai.players.contains_key(&local_pid));
        assert!(!host.world.ai.players.contains_key(&peer2_pid));
        assert_eq!(host.world.ai.world_rng, rng_before);
        let mp = host.env.mp_sync.as_ref().unwrap();
        assert_eq!(mp.config.lobby_nicknames[1], "");
        assert_eq!(mp.config.lobby_nicknames[2], "ClientC");
        assert!(!mp.loaded_flags[1]);
        assert_eq!(mp.config.players_count, 3);

        // Long driver name (>15 bytes) matches 15-byte truncated Truckball lobby nickname and skips empty slots.
        let mut scores = [0.0; MAX_LOBBY_PLAYERS];
        scores[0] = 500.0;
        scores[1] = 999.0; // empty departed slot must be skipped
        scores[2] = 200.0;
        let (entries, res) = build_net_race_results(
            MultiplayerRaceType::Truckball,
            &host.world.ai,
            &[
                "VeryLongDriverN".to_owned(),
                String::new(),
                "ClientC".to_owned(),
            ],
            &scores,
            "VeryLongDriverName123",
        );
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0].name, "VeryLongDriverN");
        assert_eq!(res, MpMatchResult::Won);
    }

    #[test]
    fn outbound_hazard_and_sparks_broadcasts_and_incoming_963_956_no_echo() {
        use crate::native_host::InteractiveWorldItem;
        use crate::player_view::VehicleHost;

        let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
        let mut host = NativeWorldHost::new(vfs);
        host.env.mp_sync = Some(MpWorldSyncState::new(MultiplayerStartConfig::default()));

        // Seed armed local mine (1001), radar (3001), and gas station (4001).
        host.env.world_items.insert(
            1001,
            InteractiveWorldItem {
                kind: 1,
                resource_id: 1001,
                item_id: 1,
                state: 1,
                lit_mask: 0,
                is_local: 1,
                trigger_time: 0.0,
                mod_name: String::new(),
                item_name: String::new(),
                node: HostNodeHandle::NULL,
            },
        );
        host.env.world_items.insert(
            3001,
            InteractiveWorldItem {
                kind: 3,
                resource_id: 3001,
                item_id: 1,
                state: 0,
                lit_mask: 0,
                is_local: 1,
                trigger_time: 0.0,
                mod_name: String::new(),
                item_name: String::new(),
                node: HostNodeHandle::NULL,
            },
        );
        host.env.world_items.insert(
            4001,
            InteractiveWorldItem {
                kind: 4,
                resource_id: 4001,
                item_id: 1,
                state: 0,
                lit_mask: 0,
                is_local: 1,
                trigger_time: 0.0,
                mod_name: String::new(),
                item_name: String::new(),
                node: HostNodeHandle::NULL,
            },
        );

        // 1. Local mine detonation broadcasts MSG_MINE_STATE(1001, 2) only (no double EFFECT_BLOW).
        host.env.on_mine_explode(1001);
        assert_eq!(host.env.world_items[&1001].state, 2);
        let mine_pkts: Vec<Vec<u8>> = host
            .env
            .mp_sync
            .as_mut()
            .unwrap()
            .outgoing_immediate
            .drain(..)
            .map(|(_, b)| b)
            .collect();
        assert_eq!(mine_pkts.len(), 1);
        let msg = InetMessage::from_bytes(&mine_pkts[0]).unwrap();
        let rec =
            ItemStateSyncRecord::decode(msg.find_data_block(MSG_MINE_STATE).unwrap()).unwrap();
        assert_eq!(rec.vr_id, 1001);
        assert_eq!(rec.value, 2);
        assert!(msg.find_data_block(MSG_EFFECT_AT_POS).is_none());

        // 2. Local radar alarm (1) and cooldown (0) broadcast MSG_RADAR_STATE.
        host.env.update_hazard_entry_state(3001, 1, false, true);
        host.env.update_hazard_entry_state(3001, 0, false, true);
        assert_eq!(
            host.env.mp_sync.as_ref().unwrap().outgoing_immediate.len(),
            2
        );
        host.env
            .mp_sync
            .as_mut()
            .unwrap()
            .outgoing_immediate
            .clear();

        // 3. Incoming MSG_BENZO_STATE updates lit_mask (is_gate_reset=true) with ZERO echo.
        let mut benzo_msg = InetMessage::new();
        benzo_msg
            .add_data_block(
                MSG_BENZO_STATE,
                &ItemStateSyncRecord {
                    vr_id: 4001,
                    value: 0b0101,
                }
                .encode(),
            )
            .unwrap();
        host.process_incoming_net_packet(2, benzo_msg.as_bytes());
        assert_eq!(host.env.world_items[&4001].lit_mask, 0b0101);
        assert_eq!(host.env.world_items[&4001].state, 0);
        assert!(
            host.env
                .mp_sync
                .as_ref()
                .unwrap()
                .outgoing_immediate
                .is_empty(),
            "incoming hazard state must never echo back"
        );

        // 4. Local on_skid_fx broadcasts EFFECT_SPARKS throttled to 100 ms.
        host.env.clock.frame_now_ms = 500.0;
        host.env
            .on_skid_fx(Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.0, 1.0, 0.0));
        host.env.clock.frame_now_ms = 550.0;
        host.env
            .on_skid_fx(Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.0, 1.0, 0.0));
        host.env.clock.frame_now_ms = 605.0;
        host.env
            .on_skid_fx(Vec3::new(1.0, 2.0, 3.0), Vec3::new(0.0, 1.0, 0.0));
        assert_eq!(
            host.env.mp_sync.as_ref().unwrap().outgoing_immediate.len(),
            2,
            "second skid within 100 ms must be throttled"
        );
    }

    #[test]
    fn lean_frame_sync_batched_birth_death_and_shared_wheel_mats() {
        let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
        let mut host = NativeWorldHost::new(vfs);
        host.env.mp_sync = Some(MpWorldSyncState::new(MultiplayerStartConfig::default()));

        // 1. Batched vehicle birth produces ONE InetMessage with 900 + 904 + two 980/8 blocks.
        host.env.mp_broadcast_item_birth(
            1000,
            100_000,
            "tr",
            "room_tr_000",
            "Peterbilt",
            Mat3x4::IDENTITY,
            3.0,
            0,
            Some((0, 2)),
        );
        let birth_pkts: Vec<Vec<u8>> = host
            .env
            .mp_sync
            .as_mut()
            .unwrap()
            .outgoing_immediate
            .drain(..)
            .map(|(_, b)| b)
            .collect();
        assert_eq!(birth_pkts.len(), 1);
        let birth_msg = InetMessage::from_bytes(&birth_pkts[0]).unwrap();
        let block_ids: Vec<i32> = birth_msg
            .blocks()
            .filter_map(|b| match b {
                InetBlock::Data { id, .. } => Some(id),
                _ => None,
            })
            .collect();
        assert_eq!(
            block_ids,
            vec![MSG_ITEM_BIRTH, MSG_ITEM_STATE, MSG_ITEM_BASE, MSG_ITEM_BASE]
        );

        // 2. Stationary scenery prop emitted on tick 1 and skipped on tick 2; Truckball ball always emitted;
        //    room payload (+2) suppressed until 1000 ms refresh.
        let prop_params = SpawnMoverParams {
            kind: MoverKind::SceneryEvent,
            host_node: HostNodeHandle::NULL,
            room: HostNodeHandle::NULL,
            parent_mat: Mat3x4::IDENTITY,
            local_mat: Mat3x4::IDENTITY,
            scale: 1.0,
            net_id: 3003,
            resource_id: 205_000,
            preallocated_object_id: None,
            node_name: "prop".to_owned(),
            resource_cluster_name: String::new(),
        };
        let prop_mover = host.world.core.spawn_mover(&prop_params, &mut host.env);
        host.world
            .core
            .fleet
            .get_mut(prop_mover)
            .unwrap()
            .item
            .state_1200 = 0;

        let ball_params = SpawnMoverParams {
            net_id: 4003,
            resource_id: TRUCKBALL_BALL_VR_ID,
            node_name: "ball".to_owned(),
            ..prop_params
        };
        let ball_mover = host.world.core.spawn_mover(&ball_params, &mut host.env);
        host.world
            .core
            .fleet
            .get_mut(ball_mover)
            .unwrap()
            .item
            .state_1200 = 0;

        if let Some(mp) = host.env.mp_sync.as_mut() {
            mp.hosted_items.insert(
                3000,
                HostedNetKind::Ball {
                    mover: prop_mover,
                    vr_id: 205_000,
                },
            );
            mp.hosted_items.insert(
                4000,
                HostedNetKind::Ball {
                    mover: ball_mover,
                    vr_id: TRUCKBALL_BALL_VR_ID,
                },
            );
        }

        // Tick 1 at t=100 ms: both prop (first tick) and ball emitted, including +2 room payloads.
        host.env.clock.frame_now_ms = 100.0;
        host.append_hosted_items_to_frame_packet();
        {
            let fp = &mut host.env.mp_sync.as_mut().unwrap().frame_packet;
            assert!(fp.find_data_block(3002).is_some(), "prop room on tick 1");
            assert!(fp.find_data_block(4002).is_some(), "ball room on tick 1");
            fp.reset();
        }

        // Tick 2 at t=133 ms: sleeping prop skipped completely; ball emitted WITHOUT +2 room payload.
        host.env.clock.frame_now_ms = 133.0;
        host.append_hosted_items_to_frame_packet();
        {
            let fp = &mut host.env.mp_sync.as_mut().unwrap().frame_packet;
            assert!(fp.find_data_block(3003).is_none(), "sleeping prop skipped");
            assert!(
                fp.find_data_block(4003).is_some(),
                "Truckball ball always sent"
            );
            assert!(
                fp.find_data_block(4002).is_none(),
                "unchanged room suppressed"
            );
            fp.reset();
        }

        // Tick 3 at t=1150 ms (>= 1000 ms later): ball +2 room payload refreshes.
        host.env.clock.frame_now_ms = 1150.0;
        host.append_hosted_items_to_frame_packet();
        {
            let fp = &mut host.env.mp_sync.as_mut().unwrap().frame_packet;
            assert!(
                fp.find_data_block(4002).is_some(),
                "room payload refreshes at 1 Hz"
            );
            fp.reset();
        }

        // 3. Batched death produces ONE InetMessage (IntPair + 904 alive=false) and cleans tracking maps.
        host.env.mp_broadcast_item_death_for_vr(205_000);
        let mp = host.env.mp_sync.as_ref().unwrap();
        assert!(!mp.hosted_items.contains_key(&3000));
        assert!(!mp.last_sent_room.contains_key(&3000));
        assert!(!mp.last_prop_pose.contains_key(&3000));
        assert_eq!(mp.outgoing_immediate.len(), 1);
        let death_msg = InetMessage::from_bytes(&mp.outgoing_immediate[0].1).unwrap();
        let has_int_pair = death_msg
            .blocks()
            .any(|b| matches!(b, InetBlock::IntPair { id: 3000, value: 0 }));
        let state_rec =
            NetItemStateRecord::decode(death_msg.find_data_block(MSG_ITEM_STATE).unwrap()).unwrap();
        assert!(has_int_pair);
        assert_eq!(state_rec.net_id, 3000);
        assert!(!state_rec.alive);
    }

    #[test]
    fn ponytail_review_regressions_radar_slots_scores_ai_pinning_and_980_bounds() {
        use crate::native_host::InteractiveWorldItem;

        let vfs = Arc::new(openkor_vfs::MemoryVfs::new());
        let mut client = NativeWorldHost::new(vfs);
        client.env.mp_sync = Some(MpWorldSyncState::new(MultiplayerStartConfig {
            is_host: false,
            race_type: MultiplayerRaceType::Truckball,
            local_player_index: 1,
            lobby_slot: 1,
            players_count: 3,
            lobby_nicknames: vec![
                "Host".to_owned(),
                "ClientB".to_owned(),
                "ClientC".to_owned(),
            ],
            local_transport_id: 2,
            remote_transport_ids: vec![HOST_PLAYER_ID, 3],
            ..MultiplayerStartConfig::default()
        }));

        // 1. Incoming MSG_RADAR_STATE(1) refreshes trigger_time so radar does not expire & echo 0 on next tick.
        client.env.world_items.insert(
            3001,
            InteractiveWorldItem {
                kind: 3,
                resource_id: 3001,
                item_id: 1,
                state: 0,
                lit_mask: 0,
                is_local: 1,
                trigger_time: 0.0,
                mod_name: String::new(),
                item_name: String::new(),
                node: HostNodeHandle::NULL,
            },
        );
        client.env.clock.main_view_time = 20.0;
        let mut radar_msg = InetMessage::new();
        radar_msg
            .add_data_block(
                MSG_RADAR_STATE,
                &ItemStateSyncRecord {
                    vr_id: 3001,
                    value: 1,
                }
                .encode(),
            )
            .unwrap();
        client.process_incoming_net_packet(HOST_PLAYER_ID, radar_msg.as_bytes());
        client.step_traffic_light_and_radars();
        assert_eq!(
            client.env.world_items[&3001].state, 1,
            "remote radar alarm must remain lit for RADAR_COOLDOWN"
        );
        assert!(
            client
                .env
                .mp_sync
                .as_ref()
                .unwrap()
                .outgoing_immediate
                .is_empty(),
            "remote radar alarm must not immediately echo 0 back"
        );

        // 2. Peer 3 cannot steal host slot 0 or local slot 1 via MSG_PLAYER_LOADED (951).
        let mut steal_slots = InetMessage::new();
        steal_slots
            .add_data_block(
                MSG_PLAYER_LOADED,
                &PlayerLoadedRecord { lobby_slot: 0 }.encode().unwrap(),
            )
            .unwrap();
        steal_slots
            .add_data_block(
                MSG_PLAYER_LOADED,
                &PlayerLoadedRecord { lobby_slot: 1 }.encode().unwrap(),
            )
            .unwrap();
        client.process_incoming_net_packet(3, steal_slots.as_bytes());
        assert!(
            !client
                .env
                .mp_sync
                .as_ref()
                .unwrap()
                .peer_slots
                .contains_key(&3)
        );

        // 3. Peer 3 cannot spoof host score (slot 0), local score (slot 1), or negative score via MSG_RACE_SCORE (953).
        client.env.mp_sync.as_mut().unwrap().truckball_scores[0] = 400.0;
        client.env.mp_sync.as_mut().unwrap().truckball_scores[1] = 300.0;
        let mut bad_scores = InetMessage::new();
        bad_scores
            .add_data_block(
                MSG_RACE_SCORE,
                &RaceScoreRecord {
                    player_index: 0,
                    score: 0,
                }
                .encode()
                .unwrap(),
            )
            .unwrap();
        bad_scores
            .add_data_block(
                MSG_RACE_SCORE,
                &RaceScoreRecord {
                    player_index: 1,
                    score: 9999,
                }
                .encode()
                .unwrap(),
            )
            .unwrap();
        bad_scores
            .add_data_block(
                MSG_RACE_SCORE,
                &RaceScoreRecord {
                    player_index: 2,
                    score: -50,
                }
                .encode()
                .unwrap(),
            )
            .unwrap();
        client.process_incoming_net_packet(3, bad_scores.as_bytes());
        assert_eq!(
            client.env.mp_sync.as_ref().unwrap().truckball_scores[0],
            400.0
        );
        assert_eq!(
            client.env.mp_sync.as_ref().unwrap().truckball_scores[1],
            300.0
        );
        assert_eq!(
            client.env.mp_sync.as_ref().unwrap().truckball_scores[2],
            0.0
        );

        // 4. Peer 3 cannot squat on the Truckball ball's net_id with a normal prop vr_index.
        let ball_net_id = compute_vr_net_id(TRUCKBALL_BALL_VR_ID);
        let mut squat_msg = InetMessage::new();
        squat_msg
            .add_data_block(
                MSG_ITEM_BIRTH,
                &NetItemBirthRecord {
                    module_name: b"tb".to_vec(),
                    container_name: b"room_tb_000".to_vec(),
                    node_name: b"prop".to_vec(),
                    pose: Mat3x4::IDENTITY.m,
                    node_radius: 1.0,
                    task_id: 0,
                    vr_index: 205_000,
                    net_id: ball_net_id,
                }
                .encode(),
            )
            .unwrap();
        client.process_incoming_net_packet(3, squat_msg.as_bytes());
        assert!(
            !client
                .env
                .mp_sync
                .as_ref()
                .unwrap()
                .guest_items
                .contains_key(&ball_net_id)
        );

        // 5. 991 & 992 pin `dw712 = from` and `flags |= 0x100` so peers cannot hijack local ownership.
        let mut donor = AiWorld::new();
        let sp = donor.add_player("Spoofer".to_owned());
        {
            let pl = donor.players.get_mut(&sp).unwrap();
            pl.kind = 1;
            pl.dw712 = 2; // claim receiver's local_transport_id!
            pl.flags = 0;
            pl.dirty_sync = true;
        }
        let body_991 = donor.encode_player_net_save(sp).unwrap();
        let mut payload_991 = Vec::with_capacity(4 + body_991.len());
        payload_991.extend_from_slice(&openkor_ai::net::NET_PROTOCOL_VERSION.to_le_bytes());
        payload_991.extend_from_slice(&body_991);
        let mut msg_991 = InetMessage::new();
        msg_991
            .add_data_block(MSG_NEW_PLAYER, &payload_991)
            .unwrap();
        client.process_incoming_net_packet(3, msg_991.as_bytes());
        let sp_pid = client
            .world
            .ai
            .find_player_by_name("Spoofer")
            .expect("991 creates player");
        {
            let pl = &client.world.ai.players[&sp_pid];
            assert_eq!(pl.dw712, 3, "991 must pin dw712 to sender");
            assert_ne!(pl.flags & 0x100, 0, "991 must keep foreign flag 0x100");
        }
        donor.players.get_mut(&sp).unwrap().dirty_sync = true;
        let payload_992 = donor.encode_player_net_savex(sp).unwrap();
        let mut msg_992 = InetMessage::new();
        msg_992
            .add_data_block(MSG_PLAYER_STATE, &payload_992)
            .unwrap();
        client.process_incoming_net_packet(3, msg_992.as_bytes());
        {
            let pl = &client.world.ai.players[&sp_pid];
            assert_eq!(pl.dw712, 3, "992 must keep dw712 pinned to sender");
            assert_ne!(pl.flags & 0x100, 0, "992 must keep foreign flag 0x100");
        }

        // 6. 980/1 rejects spin > 25.0 (below Bodies_Impulse 30.0 fatal) and 980/5 rejects mass <= 1.0 / NaN.
        let (_hc, hm) = spawn_minimal_test_car(&mut client, 1003, 100_001, [0.0, 0.0, 0.0]);
        let (gc, gm) = spawn_minimal_test_car(&mut client, 2003, 100_002, [10.0, 0.0, 0.0]);
        if let Some(mp) = client.env.mp_sync.as_mut() {
            mp.hosted_items.insert(
                1000,
                HostedNetKind::Ball {
                    mover: hm,
                    vr_id: 100_001,
                },
            );
            mp.guest_items.insert(
                2000,
                GuestNetKind::Vehicle {
                    owner_peer: 3,
                    car: gc,
                    mover: gm,
                    vr_id: 100_002,
                    vr_slot: 2,
                    color: 0,
                },
            );
        }
        let mut bad_spin_hit = vec![0u8; 296];
        bad_spin_hit[0..4].copy_from_slice(&1003_i32.to_le_bytes());
        bad_spin_hit[4..8].copy_from_slice(&1_i32.to_le_bytes());
        bad_spin_hit[8..12].copy_from_slice(&2003_i32.to_le_bytes());
        // Valid normal (0, 0, 1) and zero velocity, but spin = 500.0 > 25.0.
        bad_spin_hit[84..88].copy_from_slice(&1.0_f32.to_le_bytes());
        bad_spin_hit[284..288].copy_from_slice(&500.0_f32.to_le_bytes());
        assert!(!client.is_valid_remote_hit_update(3, &bad_spin_hit));

        let mut bad_place = vec![0u8; 72];
        bad_place[0..4].copy_from_slice(&2003_i32.to_le_bytes());
        bad_place[4..8].copy_from_slice(&5_i32.to_le_bytes());
        // mass = 0.0 -> must be rejected.
        assert!(!NativeWorldHost::is_valid_car_place_by_record(&bad_place));
    }
}
