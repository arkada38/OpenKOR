//! Retail and King Enhanced multiplayer message IDs (`900..=999`) and explicit
//! little-endian wire record codecs.
//!
//! All text fields remain raw CP1251 byte slices/vectors on the wire; UTF-8
//! conversion happens at the game boundary via `openkor-formats::encoding`.

use std::fmt;

// ---- Fixed message IDs (`InetMessage.h`, `0x384..=0x3E7`) ----

pub const MSG_ITEM_BIRTH: i32 = 900; // 0x384
pub const MSG_JOIN_ANSWER: i32 = 901; // 0x385
pub const MSG_JOIN_REQUEST: i32 = 902; // 0x386
pub const MSG_ITEM_BIRTH_BY_ID: i32 = 903; // 0x387
pub const MSG_ITEM_STATE: i32 = 904; // 0x388

pub const MSG_RACE_SETUP: i32 = 950; // 0x3B6
pub const MSG_PLAYER_LOADED: i32 = 951; // 0x3B7
pub const MSG_END_GAME: i32 = 952; // 0x3B8
pub const MSG_RACE_SCORE: i32 = 953; // 0x3B9
pub const MSG_RESTART_RACE: i32 = 954; // 0x3BA
pub const MSG_WEATHER: i32 = 955; // 0x3BB
pub const MSG_MINE_STATE: i32 = 956; // 0x3BC
pub const MSG_EFFECT_AT_POS: i32 = 957; // 0x3BD
pub const MSG_VEHICLE_SWITCH: i32 = 958; // 0x3BE
pub const MSG_PLAYER_VEHICLE: i32 = 959; // 0x3BF
pub const MSG_WIPERS: i32 = 960; // 0x3C0
pub const MSG_PIN_STATE: i32 = 961; // 0x3C1
pub const MSG_RADAR_STATE: i32 = 962; // 0x3C2
pub const MSG_BENZO_STATE: i32 = 963; // 0x3C3

pub const MSG_ITEM_BASE: i32 = 980; // 0x3D4
pub const MSG_TRAFFIC_LIGHT: i32 = 981; // 0x3D5

pub const MSG_MP_PLAYER_FIRST: i32 = 991; // 0x3DF
pub const MSG_NEW_PLAYER: i32 = 991; // 0x3DF
pub const MSG_PLAYER_STATE: i32 = 992; // 0x3E0
pub const MSG_SERVER_ID: i32 = 994; // 0x3E2
pub const MSG_MP_PLAYER_LAST: i32 = 999; // 0x3E7

// ---- Fixed wire sizes ----

pub const NET_ITEM_BIRTH_SIZE: usize = 250;
pub const NET_ITEM_STATE_SIZE: usize = 5;
pub const NET_ITEM_ROOM_PAYLOAD_SIZE: usize = 20;
pub const NET_ITEM_ROOM_MAX_DECODE: usize = 64;
pub const RACE_SETUP_SIZE: usize = 200;
pub const MAX_LOBBY_PLAYERS: usize = 8;
pub const MAX_NICK_BYTES: usize = 15;
pub const NO_LOBBY_SLOT: u8 = 0xFF;
pub const EFFECT_AT_POS_SHORT_SIZE: usize = 28;
pub const EFFECT_AT_POS_FULL_SIZE: usize = 52;
pub const VEHICLE_SWITCH_SHORT_SIZE: usize = 116;
pub const VEHICLE_SWITCH_FULL_SIZE: usize = 120;

// ---- Effect kinds (`MSG_EFFECT_AT_POS`) ----

pub const EFFECT_SPARKS: u8 = 1;
pub const EFFECT_SPARKS2: u8 = 2;
pub const EFFECT_CRASH_DEBRIS: u8 = 3;
pub const EFFECT_DAMAGE_SMOKE: u8 = 4;
pub const EFFECT_EXHAUST: u8 = 5;
pub const EFFECT_VAPOR: u8 = 6;
pub const EFFECT_SMOKE_PLUME: u8 = 9;
pub const EFFECT_BLOW: u8 = 10;

// ---- End-game phases (`MSG_END_GAME`) ----

pub const END_GAME_PHASE_NET_RESTART: u8 = 3;
pub const END_GAME_PHASE_HOST_LEFT: u8 = 4;
pub const END_GAME_PHASE_EXIT_TO_MENU: u8 = 6;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RecordError {
    TooShort {
        record: &'static str,
        expected: usize,
        actual: usize,
    },
    InvalidField {
        record: &'static str,
        detail: &'static str,
    },
    TooLong {
        record: &'static str,
        max: usize,
        actual: usize,
    },
}

impl fmt::Display for RecordError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort {
                record,
                expected,
                actual,
            } => write!(
                f,
                "{record}: expected at least {expected} bytes, got {actual}"
            ),
            Self::InvalidField { record, detail } => write!(f, "{record}: {detail}"),
            Self::TooLong {
                record,
                max,
                actual,
            } => write!(f, "{record}: payload {actual} bytes exceeds max {max}"),
        }
    }
}

impl std::error::Error for RecordError {}

fn read_i32_le(buf: &[u8], off: usize) -> i32 {
    i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn read_f32_le(buf: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

fn write_i32_le(buf: &mut [u8], off: usize, v: i32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn write_f32_le(buf: &mut [u8], off: usize, v: f32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

/// Extract a NUL-terminated (or full-slice) CP1251 byte string from a fixed field.
pub fn read_cstr_field(field: &[u8]) -> Vec<u8> {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    field[..end].to_vec()
}

/// Copy up to `dst.len()` bytes of a CP1251 string into a zero-initialized field
/// (matching `strncpy` without forcing a trailing NUL when `src.len() >= dst.len()`).
fn write_cstr_field(dst: &mut [u8], src: &[u8]) {
    let end = src.iter().position(|&b| b == 0).unwrap_or(src.len());
    let copy_len = end.min(dst.len());
    dst[..copy_len].copy_from_slice(&src[..copy_len]);
}

/// `MSG_ITEM_BIRTH` (`900`) / `MSG_ITEM_BIRTH_BY_ID` (`903`): exact 250-byte wire record.
#[derive(Debug, Clone, PartialEq)]
pub struct NetItemBirthRecord {
    pub module_name: Vec<u8>,
    pub container_name: Vec<u8>,
    pub node_name: Vec<u8>,
    pub pose: [f32; 12],
    pub node_radius: f32,
    pub task_id: i32,
    pub vr_index: i32,
    pub net_id: i32,
}

impl NetItemBirthRecord {
    pub fn encode(&self) -> [u8; NET_ITEM_BIRTH_SIZE] {
        let mut out = [0u8; NET_ITEM_BIRTH_SIZE];
        write_cstr_field(&mut out[0x00..0x18], &self.module_name);
        write_cstr_field(&mut out[0x18..0x30], &self.container_name);
        write_cstr_field(&mut out[0x30..0x48], &self.node_name);
        for (i, &val) in self.pose.iter().enumerate() {
            write_f32_le(&mut out, 0x48 + i * 4, val);
        }
        write_f32_le(&mut out, 0x82, self.node_radius);
        write_i32_le(&mut out, 0x8C, self.task_id);
        write_i32_le(&mut out, 0x96, self.vr_index);
        write_i32_le(&mut out, 0xA0, self.net_id);
        out
    }

    pub fn decode(data: &[u8]) -> Result<Self, RecordError> {
        if data.len() < NET_ITEM_BIRTH_SIZE {
            return Err(RecordError::TooShort {
                record: "NetItemBirthRecord",
                expected: NET_ITEM_BIRTH_SIZE,
                actual: data.len(),
            });
        }
        let mut pose = [0.0f32; 12];
        for (i, slot) in pose.iter_mut().enumerate() {
            *slot = read_f32_le(data, 0x48 + i * 4);
        }
        Ok(Self {
            module_name: read_cstr_field(&data[0x00..0x18]),
            container_name: read_cstr_field(&data[0x18..0x30]),
            node_name: read_cstr_field(&data[0x30..0x48]),
            pose,
            node_radius: read_f32_le(data, 0x82),
            task_id: read_i32_le(data, 0x8C),
            vr_index: read_i32_le(data, 0x96),
            net_id: read_i32_le(data, 0xA0),
        })
    }
}

/// `MSG_ITEM_BIRTH` (`900`) special-case 250-byte traffic light announcement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TrafficLightNetRecord {
    pub channel_id: i32,
}

impl TrafficLightNetRecord {
    pub const TAG: &'static [u8] = b"Traffic_Light";

    pub fn encode(&self) -> [u8; NET_ITEM_BIRTH_SIZE] {
        let mut out = [0u8; NET_ITEM_BIRTH_SIZE];
        out[..Self::TAG.len()].copy_from_slice(Self::TAG);
        write_i32_le(&mut out, 0xA0, self.channel_id);
        out
    }

    pub fn decode(data: &[u8]) -> Result<Option<Self>, RecordError> {
        if data.len() < NET_ITEM_BIRTH_SIZE {
            return Err(RecordError::TooShort {
                record: "TrafficLightNetRecord",
                expected: NET_ITEM_BIRTH_SIZE,
                actual: data.len(),
            });
        }
        let name = read_cstr_field(&data[0x00..0x18]);
        if name.as_slice() != Self::TAG {
            return Ok(None);
        }
        Ok(Some(Self {
            channel_id: read_i32_le(data, 0xA0),
        }))
    }
}

/// `MSG_ITEM_STATE` (`904`): 5-byte alive/hidden toggle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NetItemStateRecord {
    pub net_id: i32,
    pub alive: bool,
}

impl NetItemStateRecord {
    pub fn encode(&self) -> [u8; NET_ITEM_STATE_SIZE] {
        let mut out = [0u8; NET_ITEM_STATE_SIZE];
        write_i32_le(&mut out, 0, self.net_id);
        out[4] = u8::from(self.alive);
        out
    }

    pub fn decode(data: &[u8]) -> Result<Self, RecordError> {
        if data.len() < NET_ITEM_STATE_SIZE {
            return Err(RecordError::TooShort {
                record: "NetItemStateRecord",
                expected: NET_ITEM_STATE_SIZE,
                actual: data.len(),
            });
        }
        Ok(Self {
            net_id: read_i32_le(data, 0),
            alive: data[4] != 0,
        })
    }
}

/// `NetItem` room/module callback payload (`key + 2`): `room_name\0module_name\0` (20 bytes on wire).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NetItemRoomPayload {
    pub room_name: Vec<u8>,
    pub module_name: Vec<u8>,
}

impl NetItemRoomPayload {
    pub fn encode(&self) -> Result<[u8; NET_ITEM_ROOM_PAYLOAD_SIZE], RecordError> {
        let room_len = self
            .room_name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.room_name.len());
        let mod_len = self
            .module_name
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.module_name.len());
        let total = room_len + mod_len + 2;
        if total > NET_ITEM_ROOM_PAYLOAD_SIZE {
            return Err(RecordError::TooLong {
                record: "NetItemRoomPayload",
                max: NET_ITEM_ROOM_PAYLOAD_SIZE,
                actual: total,
            });
        }
        let mut out = [0u8; NET_ITEM_ROOM_PAYLOAD_SIZE];
        out[..room_len].copy_from_slice(&self.room_name[..room_len]);
        out[room_len] = 0;
        out[room_len + 1..room_len + 1 + mod_len].copy_from_slice(&self.module_name[..mod_len]);
        out[room_len + 1 + mod_len] = 0;
        Ok(out)
    }

    pub fn decode(data: &[u8]) -> Result<Self, RecordError> {
        let bounded = &data[..data.len().min(NET_ITEM_ROOM_MAX_DECODE)];
        let Some(room_end) = bounded.iter().position(|&b| b == 0) else {
            return Err(RecordError::InvalidField {
                record: "NetItemRoomPayload",
                detail: "missing room_name NUL terminator",
            });
        };
        let rest = &bounded[room_end + 1..];
        let Some(mod_end) = rest.iter().position(|&b| b == 0) else {
            return Err(RecordError::InvalidField {
                record: "NetItemRoomPayload",
                detail: "missing module_name NUL terminator",
            });
        };
        Ok(Self {
            room_name: bounded[..room_end].to_vec(),
            module_name: rest[..mod_end].to_vec(),
        })
    }
}

/// `MSG_JOIN_REQUEST` (`902`): NUL-terminated CP1251 player nickname.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinRequest {
    pub nickname: Vec<u8>,
}

impl JoinRequest {
    pub fn encode(&self) -> Vec<u8> {
        let end = self
            .nickname
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.nickname.len());
        let mut out = Vec::with_capacity(end + 1);
        out.extend_from_slice(&self.nickname[..end]);
        out.push(0);
        out
    }

    pub fn decode(data: &[u8]) -> Result<Self, RecordError> {
        if data.is_empty() {
            return Err(RecordError::TooShort {
                record: "JoinRequest",
                expected: 1,
                actual: 0,
            });
        }
        let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
        let clamped = end.min(MAX_NICK_BYTES);
        Ok(Self {
            nickname: data[..clamped].to_vec(),
        })
    }
}

/// `MSG_JOIN_ANSWER` (`901`): `[player_index: u8, lobby_slot: u8, host_nick..., 0]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JoinAnswer {
    pub player_index: u8,
    pub lobby_slot: u8,
    pub host_nickname: Vec<u8>,
}

impl JoinAnswer {
    pub const MAX_HOST_NICK_BYTES: usize = 64;

    pub fn is_rejected(&self) -> bool {
        self.lobby_slot == NO_LOBBY_SLOT
    }

    pub fn encode(&self) -> Result<Vec<u8>, RecordError> {
        let end = self
            .host_nickname
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(self.host_nickname.len());
        if end > Self::MAX_HOST_NICK_BYTES {
            return Err(RecordError::TooLong {
                record: "JoinAnswer",
                max: Self::MAX_HOST_NICK_BYTES,
                actual: end,
            });
        }
        let mut out = Vec::with_capacity(end + 3);
        out.push(self.player_index);
        out.push(self.lobby_slot);
        out.extend_from_slice(&self.host_nickname[..end]);
        out.push(0);
        Ok(out)
    }

    pub fn decode(data: &[u8]) -> Result<Self, RecordError> {
        if data.len() < 3 {
            return Err(RecordError::TooShort {
                record: "JoinAnswer",
                expected: 3,
                actual: data.len(),
            });
        }
        let nick_slice = &data[2..];
        let end = nick_slice
            .iter()
            .position(|&b| b == 0)
            .unwrap_or(nick_slice.len());
        let clamped = end.min(63);
        Ok(Self {
            player_index: data[0],
            lobby_slot: data[1],
            host_nickname: nick_slice[..clamped].to_vec(),
        })
    }
}

/// `MSG_RACE_SETUP` (`950`): exact 200-byte match configuration broadcast by host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RaceSetupRecord {
    pub race_type: u8,
    pub traffic_size: u8,
    pub weather: u8,
    pub day_size: u8,
    pub players_count: u8,
    pub nicknames: Vec<Vec<u8>>,
}

impl RaceSetupRecord {
    pub fn encode(&self) -> [u8; RACE_SETUP_SIZE] {
        let mut out = [0u8; RACE_SETUP_SIZE];
        let nick_count = self.nicknames.len().min(MAX_LOBBY_PLAYERS);
        out[0] = self.race_type;
        out[1] = self.traffic_size;
        out[2] = self.weather;
        out[3] = self.day_size;
        out[4] = self.players_count;
        out[5] = nick_count as u8;
        for (i, nick) in self.nicknames.iter().take(nick_count).enumerate() {
            let base = 10 + i * 20;
            write_cstr_field(&mut out[base..base + MAX_NICK_BYTES], nick);
        }
        out
    }

    pub fn decode(data: &[u8]) -> Result<Self, RecordError> {
        if data.len() < RACE_SETUP_SIZE {
            return Err(RecordError::TooShort {
                record: "RaceSetupRecord",
                expected: RACE_SETUP_SIZE,
                actual: data.len(),
            });
        }
        let count = usize::from(data[5]).min(MAX_LOBBY_PLAYERS);
        let mut nicknames = Vec::with_capacity(count);
        for i in 0..count {
            let base = 10 + i * 20;
            let slot = &data[base..base + MAX_NICK_BYTES];
            nicknames.push(read_cstr_field(slot));
        }
        Ok(Self {
            race_type: data[0],
            traffic_size: data[1],
            weather: data[2],
            day_size: data[3],
            players_count: data[4],
            nicknames,
        })
    }
}

/// `MSG_PLAYER_LOADED` (`951`): 3 bytes on wire `[lobby_slot, 0, 0]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlayerLoadedRecord {
    pub lobby_slot: u8,
}

impl PlayerLoadedRecord {
    pub fn encode(&self) -> Result<[u8; 3], RecordError> {
        if usize::from(self.lobby_slot) >= MAX_LOBBY_PLAYERS {
            return Err(RecordError::InvalidField {
                record: "PlayerLoadedRecord",
                detail: "lobby_slot out of range (0..8)",
            });
        }
        Ok([self.lobby_slot, 0, 0])
    }

    pub fn decode(data: &[u8]) -> Result<Self, RecordError> {
        if data.is_empty() {
            return Err(RecordError::TooShort {
                record: "PlayerLoadedRecord",
                expected: 1,
                actual: 0,
            });
        }
        let slot = data[0];
        if usize::from(slot) >= MAX_LOBBY_PLAYERS {
            return Err(RecordError::InvalidField {
                record: "PlayerLoadedRecord",
                detail: "lobby_slot out of range (0..8)",
            });
        }
        Ok(Self { lobby_slot: slot })
    }
}

/// `MSG_END_GAME` (`952`): 3 bytes on send `[phase, 0, 0]`, `>= 1` byte on decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EndGameRecord {
    pub phase: u8,
}

impl EndGameRecord {
    pub fn encode(&self) -> [u8; 3] {
        [self.phase, 0, 0]
    }

    pub fn decode(data: &[u8]) -> Result<Self, RecordError> {
        if data.is_empty() {
            return Err(RecordError::TooShort {
                record: "EndGameRecord",
                expected: 1,
                actual: 0,
            });
        }
        Ok(Self { phase: data[0] })
    }
}

/// `MSG_RACE_SCORE` (`953`): packed 5 bytes `[player_index: u8, score: i32 LE]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RaceScoreRecord {
    pub player_index: u8,
    pub score: i32,
}

impl RaceScoreRecord {
    pub fn encode(&self) -> Result<[u8; 5], RecordError> {
        if usize::from(self.player_index) >= MAX_LOBBY_PLAYERS {
            return Err(RecordError::InvalidField {
                record: "RaceScoreRecord",
                detail: "player_index out of range (0..8)",
            });
        }
        let mut out = [0u8; 5];
        out[0] = self.player_index;
        write_i32_le(&mut out, 1, self.score);
        Ok(out)
    }

    pub fn decode(data: &[u8]) -> Result<Self, RecordError> {
        if data.len() < 5 {
            return Err(RecordError::TooShort {
                record: "RaceScoreRecord",
                expected: 5,
                actual: data.len(),
            });
        }
        let player_index = data[0];
        if usize::from(player_index) >= MAX_LOBBY_PLAYERS {
            return Err(RecordError::InvalidField {
                record: "RaceScoreRecord",
                detail: "player_index out of range (0..8)",
            });
        }
        Ok(Self {
            player_index,
            score: read_i32_le(data, 1),
        })
    }
}

/// `MSG_RESTART_RACE` (`954`): 5 zero bytes on send; receiver ignores payload content.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RestartRaceRecord;

impl RestartRaceRecord {
    pub fn encode(&self) -> [u8; 5] {
        [0u8; 5]
    }

    pub fn decode(_data: &[u8]) -> Self {
        Self
    }
}

/// `MSG_WEATHER` (`955`): 12 bytes on send, accepts 8 or >= 12 bytes on decode.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeatherSyncRecord {
    pub time_start: f32,
    pub weather_start: f32,
    pub weather_target: Option<f32>,
}

impl WeatherSyncRecord {
    pub fn encode(&self) -> [u8; 12] {
        let mut out = [0u8; 12];
        write_f32_le(&mut out, 0, self.time_start);
        write_f32_le(&mut out, 4, self.weather_start);
        write_f32_le(
            &mut out,
            8,
            self.weather_target.unwrap_or(self.weather_start),
        );
        out
    }

    pub fn decode(data: &[u8]) -> Result<Self, RecordError> {
        if data.len() < 8 {
            return Err(RecordError::TooShort {
                record: "WeatherSyncRecord",
                expected: 8,
                actual: data.len(),
            });
        }
        let weather_target = if data.len() >= 12 {
            Some(read_f32_le(data, 8))
        } else {
            None
        };
        Ok(Self {
            time_start: read_f32_le(data, 0),
            weather_start: read_f32_le(data, 4),
            weather_target,
        })
    }
}

/// `MSG_MINE_STATE` (`956`), `MSG_PIN_STATE` (`961`), `MSG_RADAR_STATE` (`962`),
/// `MSG_BENZO_STATE` (`963`): 8 bytes `[vr_id: i32 LE, value: i32 LE]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ItemStateSyncRecord {
    pub vr_id: i32,
    pub value: i32,
}

impl ItemStateSyncRecord {
    pub fn encode(&self) -> [u8; 8] {
        let mut out = [0u8; 8];
        write_i32_le(&mut out, 0, self.vr_id);
        write_i32_le(&mut out, 4, self.value);
        out
    }

    pub fn decode(data: &[u8]) -> Result<Self, RecordError> {
        if data.len() < 8 {
            return Err(RecordError::TooShort {
                record: "ItemStateSyncRecord",
                expected: 8,
                actual: data.len(),
            });
        }
        Ok(Self {
            vr_id: read_i32_le(data, 0),
            value: read_i32_le(data, 4),
        })
    }
}

/// `MSG_EFFECT_AT_POS` (`957`): variable-length C++ struct (`28 B` short / `52 B` full)
/// with 3-byte alignment padding at `0x01..0x03`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectAtPosRecord {
    pub kind: u8,
    pub pos: [f32; 3],
    pub dir: [f32; 3],
    pub dir2: [f32; 3],
    pub speed: f32,
    pub count: i32,
    pub size: f32,
}

impl EffectAtPosRecord {
    pub fn uses_short_wire_form(kind: u8) -> bool {
        matches!(
            kind,
            EFFECT_SPARKS | EFFECT_SPARKS2 | EFFECT_VAPOR | EFFECT_SMOKE_PLUME | EFFECT_BLOW
        )
    }

    pub fn encode(&self) -> Vec<u8> {
        let len = if Self::uses_short_wire_form(self.kind) {
            EFFECT_AT_POS_SHORT_SIZE
        } else {
            EFFECT_AT_POS_FULL_SIZE
        };
        let mut out = vec![0u8; len];
        out[0] = self.kind;
        // Bytes 1..4 are C++ struct alignment padding (zeroed).
        for i in 0..3 {
            write_f32_le(&mut out, 0x04 + i * 4, self.pos[i]);
            write_f32_le(&mut out, 0x10 + i * 4, self.dir[i]);
        }
        if len >= EFFECT_AT_POS_FULL_SIZE {
            for (i, &val) in self.dir2.iter().enumerate() {
                write_f32_le(&mut out, 0x1C + i * 4, val);
            }
            write_f32_le(&mut out, 0x28, self.speed);
            write_i32_le(&mut out, 0x2C, self.count);
            write_f32_le(&mut out, 0x30, self.size);
        }
        out
    }

    pub fn decode(data: &[u8]) -> Result<Self, RecordError> {
        if data.len() < EFFECT_AT_POS_SHORT_SIZE {
            return Err(RecordError::TooShort {
                record: "EffectAtPosRecord",
                expected: EFFECT_AT_POS_SHORT_SIZE,
                actual: data.len(),
            });
        }
        let kind = data[0];
        let pos = [
            read_f32_le(data, 0x04),
            read_f32_le(data, 0x08),
            read_f32_le(data, 0x0C),
        ];
        let dir = [
            read_f32_le(data, 0x10),
            read_f32_le(data, 0x14),
            read_f32_le(data, 0x18),
        ];
        let (dir2, speed, count, size) = if data.len() >= EFFECT_AT_POS_FULL_SIZE {
            (
                [
                    read_f32_le(data, 0x1C),
                    read_f32_le(data, 0x20),
                    read_f32_le(data, 0x24),
                ],
                read_f32_le(data, 0x28),
                read_i32_le(data, 0x2C),
                read_f32_le(data, 0x30),
            )
        } else {
            let needs_full = matches!(
                kind,
                EFFECT_CRASH_DEBRIS | EFFECT_DAMAGE_SMOKE | EFFECT_EXHAUST
            );
            if needs_full {
                return Err(RecordError::TooShort {
                    record: "EffectAtPosRecord",
                    expected: EFFECT_AT_POS_FULL_SIZE,
                    actual: data.len(),
                });
            }
            ([0.0; 3], 0.0, 0, 0.0)
        };
        Ok(Self {
            kind,
            pos,
            dir,
            dir2,
            speed,
            count,
            size,
        })
    }
}

/// `MSG_VEHICLE_SWITCH` (`958`): 120 bytes on send (`>= 116` on decode).
#[derive(Debug, Clone, PartialEq)]
pub struct VehicleSwitchRecord {
    pub vr_id: i32,
    pub module_name: Vec<u8>,
    pub room_name: Vec<u8>,
    pub pose: [f32; 12],
    pub obj_id: i32,
}

impl VehicleSwitchRecord {
    pub fn encode(&self) -> [u8; VEHICLE_SWITCH_FULL_SIZE] {
        let mut out = [0u8; VEHICLE_SWITCH_FULL_SIZE];
        write_i32_le(&mut out, 0x00, self.vr_id);
        write_cstr_field(&mut out[0x04..0x24], &self.module_name);
        write_cstr_field(&mut out[0x24..0x44], &self.room_name);
        for (i, &val) in self.pose.iter().enumerate() {
            write_f32_le(&mut out, 0x44 + i * 4, val);
        }
        write_i32_le(&mut out, 0x74, self.obj_id);
        out
    }

    pub fn decode(data: &[u8]) -> Result<Self, RecordError> {
        if data.len() < VEHICLE_SWITCH_SHORT_SIZE {
            return Err(RecordError::TooShort {
                record: "VehicleSwitchRecord",
                expected: VEHICLE_SWITCH_SHORT_SIZE,
                actual: data.len(),
            });
        }
        let mut pose = [0.0f32; 12];
        for (i, slot) in pose.iter_mut().enumerate() {
            *slot = read_f32_le(data, 0x44 + i * 4);
        }
        let obj_id = if data.len() >= VEHICLE_SWITCH_FULL_SIZE {
            read_i32_le(data, 0x74)
        } else {
            0
        };
        Ok(Self {
            vr_id: read_i32_le(data, 0x00),
            module_name: read_cstr_field(&data[0x04..0x24]),
            room_name: read_cstr_field(&data[0x24..0x44]),
            pose,
            obj_id,
        })
    }
}

/// `MSG_PLAYER_VEHICLE` (`959`): 4 bytes `[vr_id: i32 LE]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlayerVehicleRecord {
    pub vr_id: i32,
}

impl PlayerVehicleRecord {
    pub fn encode(&self) -> [u8; 4] {
        self.vr_id.to_le_bytes()
    }

    pub fn decode(data: &[u8]) -> Result<Self, RecordError> {
        if data.len() < 4 {
            return Err(RecordError::TooShort {
                record: "PlayerVehicleRecord",
                expected: 4,
                actual: data.len(),
            });
        }
        Ok(Self {
            vr_id: read_i32_le(data, 0),
        })
    }
}

/// `MSG_WIPERS` (`960`): 2 bytes on send `[wipers_on: u8, 0]`, `>= 1` byte on decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WipersRecord {
    pub wipers_on: bool,
}

impl WipersRecord {
    pub fn encode(&self) -> [u8; 2] {
        [u8::from(self.wipers_on), 0]
    }

    pub fn decode(data: &[u8]) -> Result<Self, RecordError> {
        if data.is_empty() {
            return Err(RecordError::TooShort {
                record: "WipersRecord",
                expected: 1,
                actual: 0,
            });
        }
        Ok(Self {
            wipers_on: data[0] != 0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn net_item_birth_exact_250_byte_offsets() {
        let rec = NetItemBirthRecord {
            module_name: b"dr".to_vec(),
            container_name: b"room_dr_001".to_vec(),
            node_name: b"anmobj0100001".to_vec(),
            pose: [
                1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, -2250.0, 0.0, 10.0,
            ],
            node_radius: 4.5,
            task_id: 77,
            vr_index: 100001,
            net_id: 11000,
        };
        let bytes = rec.encode();
        assert_eq!(bytes.len(), 250);
        // Verify exact unaligned offsets from NetItemRecords.h
        assert_eq!(
            f32::from_le_bytes(bytes[0x48..0x4C].try_into().unwrap()),
            1.0
        );
        assert_eq!(
            f32::from_le_bytes(bytes[0x82..0x86].try_into().unwrap()),
            4.5
        );
        assert_eq!(
            i32::from_le_bytes(bytes[0x8C..0x90].try_into().unwrap()),
            77
        );
        assert_eq!(
            i32::from_le_bytes(bytes[0x96..0x9A].try_into().unwrap()),
            100001
        );
        assert_eq!(
            i32::from_le_bytes(bytes[0xA0..0xA4].try_into().unwrap()),
            11000
        );
        // Padding gaps must be zero
        assert!(bytes[0x78..0x82].iter().all(|&b| b == 0));
        assert!(bytes[0xA4..].iter().all(|&b| b == 0));

        assert_eq!(NetItemBirthRecord::decode(&bytes).unwrap(), rec);
        assert!(NetItemBirthRecord::decode(&bytes[..249]).is_err());
    }

    #[test]
    fn traffic_light_birth_roundtrip() {
        let rec = TrafficLightNetRecord {
            channel_id: MSG_TRAFFIC_LIGHT,
        };
        let bytes = rec.encode();
        assert_eq!(bytes.len(), 250);
        assert_eq!(TrafficLightNetRecord::decode(&bytes).unwrap(), Some(rec));

        let other = NetItemBirthRecord {
            module_name: b"tb".to_vec(),
            container_name: b"room_tb_000".to_vec(),
            node_name: b"ball".to_vec(),
            pose: [0.0; 12],
            node_radius: 1.0,
            task_id: 0,
            vr_index: 251000,
            net_id: 1000,
        };
        assert_eq!(
            TrafficLightNetRecord::decode(&other.encode()).unwrap(),
            None
        );
    }

    #[test]
    fn room_payload_is_room_then_module() {
        let p = NetItemRoomPayload {
            room_name: b"room_dr_001".to_vec(),
            module_name: b"dr".to_vec(),
        };
        let bytes = p.encode().unwrap();
        assert_eq!(bytes.len(), 20);
        assert_eq!(&bytes[..15], b"room_dr_001\0dr\0");
        assert_eq!(NetItemRoomPayload::decode(&bytes).unwrap(), p);

        let too_long = NetItemRoomPayload {
            room_name: b"very_long_room_name".to_vec(),
            module_name: b"dr".to_vec(),
        };
        assert!(too_long.encode().is_err());
    }

    #[test]
    fn race_setup_exact_200_bytes() {
        let setup = RaceSetupRecord {
            race_type: 2,
            traffic_size: 50,
            weather: 60,
            day_size: 40,
            players_count: 2,
            nicknames: vec![b"HostPlayer".to_vec(), b"ClientName123456789".to_vec()],
        };
        let bytes = setup.encode();
        assert_eq!(bytes.len(), 200);
        assert_eq!(bytes[0..6], [2, 50, 60, 40, 2, 2]);
        assert_eq!(&bytes[10..21], b"HostPlayer\0");
        assert_eq!(&bytes[30..46], b"ClientName12345\0");

        let decoded = RaceSetupRecord::decode(&bytes).unwrap();
        assert_eq!(decoded.race_type, 2);
        assert_eq!(decoded.nicknames[0], b"HostPlayer");
        assert_eq!(decoded.nicknames[1], b"ClientName12345");
    }

    #[test]
    fn effect_at_pos_short_and_full_with_padding() {
        let sparks = EffectAtPosRecord {
            kind: EFFECT_SPARKS,
            pos: [1.0, 2.0, 3.0],
            dir: [4.0, 5.0, 6.0],
            dir2: [0.0; 3],
            speed: 0.0,
            count: 0,
            size: 0.0,
        };
        let short_bytes = sparks.encode();
        assert_eq!(short_bytes.len(), 28);
        assert_eq!(&short_bytes[1..4], &[0, 0, 0]);
        assert_eq!(EffectAtPosRecord::decode(&short_bytes).unwrap(), sparks);

        let debris = EffectAtPosRecord {
            kind: EFFECT_CRASH_DEBRIS,
            pos: [10.0, 20.0, 30.0],
            dir: [1.0, 0.0, 0.0],
            dir2: [0.0, 1.0, 0.0],
            speed: 12.5,
            count: 6,
            size: 0.75,
        };
        let full_bytes = debris.encode();
        assert_eq!(full_bytes.len(), 52);
        assert_eq!(EffectAtPosRecord::decode(&full_bytes).unwrap(), debris);
        // CrashDebris truncated to 28 bytes must fail closed
        assert!(EffectAtPosRecord::decode(&full_bytes[..28]).is_err());
    }

    #[test]
    fn variable_and_packed_records_roundtrip() {
        let score = RaceScoreRecord {
            player_index: 3,
            score: 450,
        };
        let score_bytes = score.encode().unwrap();
        assert_eq!(score_bytes.len(), 5);
        assert_eq!(RaceScoreRecord::decode(&score_bytes).unwrap(), score);
        assert!(
            RaceScoreRecord {
                player_index: 8,
                score: 0
            }
            .encode()
            .is_err()
        );

        let w = WeatherSyncRecord {
            time_start: 12.5,
            weather_start: 0.25,
            weather_target: Some(0.8),
        };
        let wb = w.encode();
        assert_eq!(WeatherSyncRecord::decode(&wb).unwrap(), w);
        assert_eq!(
            WeatherSyncRecord::decode(&wb[..8]).unwrap(),
            WeatherSyncRecord {
                time_start: 12.5,
                weather_start: 0.25,
                weather_target: None,
            }
        );

        let vs = VehicleSwitchRecord {
            vr_id: 100001,
            module_name: b"dr".to_vec(),
            room_name: b"room_dr_002".to_vec(),
            pose: [1.0; 12],
            obj_id: 99,
        };
        let vsb = vs.encode();
        assert_eq!(vsb.len(), 120);
        assert_eq!(VehicleSwitchRecord::decode(&vsb).unwrap(), vs);
        let vs_short = VehicleSwitchRecord::decode(&vsb[..116]).unwrap();
        assert_eq!(vs_short.obj_id, 0);

        // EndGame tolerates non-zero trailing bytes (TrashFactory pattern)
        assert_eq!(
            EndGameRecord::decode(&[3, 0xE8, 0x03]).unwrap(),
            EndGameRecord { phase: 3 }
        );
        assert_eq!(
            PlayerLoadedRecord::decode(&[7, 0, 0]).unwrap(),
            PlayerLoadedRecord { lobby_slot: 7 }
        );
        assert!(PlayerLoadedRecord::decode(&[8, 0, 0]).is_err());
    }
}
