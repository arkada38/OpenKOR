//! Owned pure-Rust `PlayerView` (`g_6d2078`), start-lights state machine
//! (`VehLightObj88`), keyboard/mouse/cheat input state (`Game_Input`), and
//! lean headless [`VehicleHost`] seam (`#![forbid(unsafe_code)]`, Stage `4b-7b2-3b`).
//!
//! Directly composes [`openkor_physics::cab_dynamics`], [`crate::truck_world::HistoryRegistry`],
//! [`crate::sparks::SparksPool`], [`crate::cab::CabFleet`], and [`crate::vehicle::VehicleFleet`]
//! with 1:1 `src/truck/vehicle.cpp` parity and zero FFI or D3D7/audio dependencies.

use openkor_ai::host::AiHost;
use openkor_ai::world::AiWorld;
use openkor_math::{Mat3x4, Vec3, safe_sqrt};
use openkor_physics::cab_dynamics::{
    CabEyeFrameInput, CabSwayInput, CabViewSwayBounceInput, CabViewUpdateInput, cab_eye_frame,
    cab_felt_gravity, cab_sway, cab_view_sway_apply_filters, cab_view_sway_bounce,
    cab_view_sway_lean_angles, cab_view_sway_lean_apply, cab_view_update,
};

use openkor_scene::{CamProbeResult, ChaseCamera, ChaseCameraInput};

use crate::cab::{AXIS_Z, CabFleet};
use crate::catalog::CarCatalog;
use crate::fleet::MoverFleet;
use crate::history::FilterWindow;
use crate::host::{HostNodeHandle, SceneHost, SceneQueryHit, SceneQueryKind};
use crate::ids::{MoverId, TruckCarId};
use crate::object_ids::{matrix_from_pose, matrix_to_angles};
use crate::sparks::SparksPool;
use crate::truck_world::HistoryRegistry;
use crate::vehicle::{VehicleFleet, VehicleKind};
use crate::{arr3, le_or_unordered, v3};

/// Retail cheat code sequences (`g_6d2084..6d209c`, uppercase ASCII).
pub const CHEAT_CODES: [&[u8]; 7] = [
    b"SLALLCHEATS",
    b"SLREPAIR",
    b"SLFILLUP",
    b"SLMAP",
    b"SLROADS",
    b"SLTURBINE",
    b"SLRECOVER",
];

/// Retail default world-down vector (`-g_702630 = (0, 0, -1)`).
const GRAVITY_DOWN: [f32; 3] = [0.0, 0.0, -1.0];

// Bit-exact retail constants from `src/truck/vehicle.cpp`.
const PF_LAG_DT: f64 = f64::from_bits(0x3fae_b851_eb85_1eb8); // 0.06
const PF_FLIP_SCALE: f64 = f64::from_bits(0xc024_0000_0000_0000); // -10.0
const PF_ROAD_VEL_K: f64 = f64::from_bits(0x3fd3_3333_3333_3333); // 0.3
const PF_CHASE_DAMP: f32 = f32::from_bits(0x3f59_999a); // 0.85f
const PF_LEAN_SCALE: f64 = f64::from_bits(0x3fe3_3333_3333_3333); // 0.6
const PF_HALF: f64 = f64::from_bits(0x3fe0_0000_0000_0000); // 0.5
const AV_SINK_THRESH: f64 = f64::from_bits(0x3ff8_0000_0000_0000); // 1.5
const AV_SINK_CAP_H: f64 = f64::from_bits(0x4008_0000_0000_0000); // 3.0
const AV_SINK_SCALE: f64 = f64::from_bits(0x3fe5_5555_5555_5555); // 2/3
const PC_STEER_BLEND_K: f64 = f64::from_bits(0x4008_0000_0000_0000); // 3.0
const PC_STEER_BLEND_BASE: f64 = f64::from_bits(0x3fb9_9999_9999_999a); // 0.1
const PC_HALF: f64 = f64::from_bits(0x3fe0_0000_0000_0000); // 0.5
const PC_C1_A: f64 = f64::from_bits(0x3fd9_9999_9999_999a); // 0.4
const PC_C1_B: f64 = f64::from_bits(0x3fe3_3333_3333_3333); // 0.6
const PC_C1_C: f64 = f64::from_bits(0x3fb9_9999_9999_999a); // 0.1
const PC_C2_A: f64 = f64::from_bits(0xc020_0000_0000_0000); // -8.0
const PC_C2_B: f64 = f64::from_bits(0x4031_0000_0000_0000); // 17.0
const PC_C2_C: f64 = f64::from_bits(0xc024_0000_0000_0000); // -10.0
const PC_C2_D: f64 = f64::from_bits(0x4000_0000_0000_0000); // 2.0
const SL_BLINK_RATE: f64 = f64::from_bits(0x4008_0000_0000_0000); // 3.0
const SL_BLINK_EPS: f64 = f64::from_bits(0x3f84_7ae1_47ae_147b); // 0.01

/// Non-reentrant scene event payload returned by [`VehicleHost::query_light_set_events`]
/// and dispatched to `VehicleFleet::car_handle_event` (`Car_HandleEvent`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CarSceneEvent {
    /// Event `4`: sets `i20320 = 1`, `f5164 = speed_arg * 0.1`.
    SpeedLimit { speed_arg: i32 },
    /// Event `9`: sets `i20324 = 1`.
    EdgeHold,
    /// Event `12`: `value == 0` clears `i20316`, otherwise sets `i4000 = 1`.
    RoadFlag { value: i32 },
    /// Event `31`: cab rope / speed-bump quad strip (`a`, `b`, width `r`).
    RopeStrip { a: Vec3, b: Vec3, width: f32 },
    /// Event `32`: gas-station fire trigger zone (`lit_mask`, station world matrix).
    FireZone { mask: i32, station_mat: Mat3x4 },
}

/// Abstract audio/UX sound event emitted by vehicle and player-view simulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VehicleSoundEvent {
    /// `Sound_PlayVolume(g_sound6d1d2c, 0.4f)` on repair / `King_53b3c0`.
    Repair { volume: f32 },
    /// `Sound_PlayIf3` start-lights countdown beep (`i36 == 2`).
    StartLightBeep,
    /// Start-lights green go chime (`i36 == 3`).
    StartLightGo,
    /// Flipped-vehicle warning chime in `Player_Frame`.
    FlipWarning,
    /// Off-ground wheel scrape (`Sound_56ef60`) in `Vehicle_FrameStep`.
    WheelScrape { speed: f32, flags: i32 },
}

/// Lean headless host seam extending [`SceneHost`] for `VehicleFleet` and
/// `PlayerViewState` operations whose presentation/input/scene backends remain
/// in C++ until Stages `4c`/`4d`.
///
/// Reuses already-owned Rust subsystems directly (no duplicate hooks for debris
/// bursts, sparks pool, `AiWorld::hit_player`, or AI road queries).
pub trait VehicleHost: SceneHost {
    /// Viewport dimensions `(width, height)` for `CabView_Update` / mouse axis mapping.
    fn screen_size(&self) -> (i32, i32) {
        (800, 600)
    }

    /// Sound/control screen sliders `(pedal_sens_388, grip_ease_390)` in percent (`0..=100`).
    fn control_sliders_pct(&self) -> (i16, i16) {
        (40, 60)
    }

    /// Sound/control screen automatic gearbox preference (`s394`).
    fn controls_auto_gearbox(&self) -> i32 {
        1
    }

    /// Network session mode (`CWnd6cec6c::m_1316`: `0` SP, `1` host, `2` client).
    fn net_game_mode(&self) -> i32 {
        0
    }

    /// Single-player / multiplayer count (`CWnd6cec6c::m_1300`: `<= 1` single-player).
    fn net_player_count(&self) -> i32 {
        1
    }

    /// Full simulation flag (`CWnd6cec6c::m_1304 == 0`).
    fn full_sim_enabled(&self) -> bool {
        true
    }

    /// Whether 3D interior cab view (`g_6cec68`) is active.
    fn has_3d_cab_view(&self) -> bool {
        false
    }

    /// Current mouse/head look angle (`Camera_ViewAngle`, `g_696d10`).
    fn camera_view_angle(&self) -> f32 {
        0.0
    }

    /// Pristine steering-wheel (`<type>RuleSpace`) local base transform (`EffView3D::ruleMats[ev->i4720]`).
    fn cab_rule_mat(&self) -> Mat3x4 {
        Mat3x4::IDENTITY
    }

    /// Whether `TRUCK.INI [INSTALL] source` matches a dev build allowing cheat index 5.
    fn dev_cheat_source_allowed(&self) -> bool {
        false
    }

    /// Queries bound digital control action state (`Controls_ActionState(action_id)`).
    fn action_state(&self, _action_id: i32) -> i32 {
        0
    }

    /// Queries bound analog control axis (`Controls_Axis(axis_id)` in `[-1.0, 1.0]`).
    fn axis_value(&self, _axis_id: i32) -> f64 {
        0.0
    }

    /// Key profile gearbox-hold flag (`KeyProfile::i692 == 1`, `Controls_530100`).
    fn key_profile_flag_692(&self) -> i32 {
        0
    }

    /// Non-reentrant spatial scene-event query replacing `Light_Set(..., Obj_Call72, car)`.
    fn query_light_set_events(&mut self, _room: HostNodeHandle, _pos: Vec3) -> Vec<CarSceneEvent> {
        Vec::new()
    }

    /// Checks static scene shape overlap at `(room, mat)` (`SceneObj_CollideShape` in `Car_PlaceOnRoad`).
    fn query_shape_overlap(
        &mut self,
        _car: TruckCarId,
        _room: HostNodeHandle,
        _mat: &Mat3x4,
    ) -> bool {
        false
    }

    /// Applies updated camera pose and room to viewport (`View_SetCamera`).
    fn on_view_set_camera(&mut self, _room: HostNodeHandle, _mat: &Mat3x4) {}

    /// Applies updated 3D cab eye and seat frames (`Frame_ApplyChecked` in `Cab_ViewSway`).
    fn on_cab_view_sway_frames(&mut self, _cam_mat: &Mat3x4, _seat_mat: &Mat3x4) {}

    /// Centers mouse cursor in fullscreen mode (`Input_SetCursorPos`).
    fn on_center_cursor(&mut self) {}

    /// Dispatches force-feedback / joystick command (`Joy_SendCommand`).
    fn on_joy_command(&mut self, _cmd: i32) {}

    /// Emits a vehicle/start-light sound event.
    fn on_sound_event(&mut self, _event: VehicleSoundEvent) {}

    /// Triggers non-reentrant mine explosion (`Mine_Explode` visual/sound body;
    /// `!ignore_police && ai.ai_true()` guard runs in Rust before calling).
    fn on_mine_explode(&mut self, _mine_id: i32) {}

    /// Records a tire trail sample (`Trail_Follow`) in `Car_TakeContacts` (strictly non-reentrant).
    fn on_trail_follow(
        &mut self,
        _wheel_idx: usize,
        _speed: f32,
        _trail_kind: i32,
        _hit: &SceneQueryHit,
    ) {
    }

    /// Emits scrape/skid FX (`Veh_54ef90` / `Fx_Skid1`) in `Car_AfterPhysics`.
    fn on_skid_fx(&mut self, _point: Vec3, _vel: Vec3) {}

    /// Emits crash burst FX (`Fx_CrashBurst`) in `Vehicle_FrameStep` (strictly non-reentrant;
    /// `weather.world_stillness() > 0.2` guard runs in Rust before calling).
    fn on_crash_burst(&mut self, _point: Vec3, _vel: Vec3, _dir: Vec3, _flags: i32, _size: f32) {}

    /// Returns whether wheel spray fountains on ice/sand are enabled (`g_6ce388 != 0`).
    fn wheel_spray_enabled(&mut self) -> bool {
        false
    }

    /// Emits a per-wheel ice/sand spray fountain (`Gauge_Create`).
    fn on_wheel_spray(&mut self, _pos: Vec3, _dir: Vec3, _span: f32, _alt: bool) {}

    /// Sends a pre-packed vehicle network message via `Car_Send(bytes)` (consolidates
    /// `Car_SendLamps`, `Car_SendCargoMsg`, `Veh_Car_SendState`, and `Car_SendKind`).
    fn on_car_net_send(&mut self, _bytes: &[u8]) {}

    /// Notifies model cluster reference-count transitions (`vcall 9` unload / `vcall 10` load).
    fn on_model_cluster_ref(&mut self, _car_type: i32, _sub_model: i32, _acquire: bool) {}

    /// Mirrors camera mode toggle to shell (`g_6cec6c->m_1352`).
    fn on_camera_mode_changed(&mut self, _camera_mode: i32) {}

    /// Posts task reschedule event (`Queue_PostEvent`).
    fn on_queue_post_event(&mut self, _tag: i32) {}

    /// Reads an existing resource entry `(module_name, raw_bytes)` (`Resources_Get`).
    fn read_resource_entry(&self, _resource_id: i32) -> Option<(String, Vec<u8>)> {
        None
    }

    /// Writes/updates a resource entry (`Resources_SetData` when `!in_place`, or patches
    /// `FwResEntry::data` in-place when `in_place == true` for `Fx_PlaceObjects`).
    fn write_resource_entry(
        &mut self,
        _resource_id: i32,
        _kind: i32,
        _module_name: &str,
        _data: &[u8],
        _in_place: bool,
    ) {
    }

    /// Moves a resource entry to a new module table (`Resources_AddRecord` in `Fx_PlaceObjects`).
    fn rehome_resource_entry(
        &mut self,
        _resource_id: i32,
        _old_module: &str,
        _new_module: &str,
        _kind: i32,
        _data: &[u8],
    ) {
    }
}

/// Start-lights countdown state (`VehLightObj88` in `src/truck/vehicle.cpp`).
#[derive(Debug, Clone, PartialEq)]
pub struct StartLightsState {
    /// Active start-lights flag (`i32`: true when `net_mode == 0 || net_mode == 1`).
    pub enabled_32: bool,
    /// Last selected switch index (`i36`: `-1`, `0`, `1`, `2`, `3`).
    pub selected_36: i32,
    /// Go signal already fired (`i40`).
    pub go_fired_40: bool,
    /// Red/amber/green scene switch nodes (`switches44[0..3]`).
    pub switches_44: [HostNodeHandle; 3],
    /// Wait-phase end time (`f56`).
    pub t_wait_56: f32,
    /// Red-phase end time (`f60`).
    pub t_red_60: f32,
    /// Amber-phase end time (`f64`).
    pub t_amber_64: f32,
    /// Green-phase end time (`f68`).
    pub t_green_68: f32,
    /// State machine phase (`i72`: `0`=wait, `1`=red, `2`=amber, `3`=green, `4`=done).
    pub phase_72: i32,
    /// Countdown active / start-hold flag (`i80`).
    pub hold_active_80: bool,
    /// Suspended / disabled flag (`i84`).
    pub suspended_84: bool,
}

impl Default for StartLightsState {
    fn default() -> Self {
        Self {
            enabled_32: false,
            selected_36: 1,
            go_fired_40: false,
            switches_44: [HostNodeHandle::NULL; 3],
            t_wait_56: 2.0,
            t_red_60: 2.0,
            t_amber_64: 5.0,
            t_green_68: 0.0,
            phase_72: 0,
            hold_active_80: false,
            suspended_84: false,
        }
    }
}

/// Outcome of one [`PlayerViewState::start_lights_update`] step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StartLightsOutput {
    /// Whether `Sl_Go()` triggered (unlocking player cab `b9984 = 2` and resetting police pursuit).
    pub triggered_go: bool,
    /// Switch index selected (`-1`, `0`, `1`, `2`, `3`), if updated.
    pub selected_switch: Option<i32>,
    /// Whether the start-light task should repost (`Queue_PostEvent`).
    pub repost_event: bool,
}

/// Retail `Sl_Blink` helper (`src/truck/vehicle.cpp:3789`).
#[inline]
#[must_use]
fn sl_blink(t: f64, from: f32, rem_target: i32, max_n: i32, on_val: i32) -> i32 {
    let n = ((t - f64::from(from)) * SL_BLINK_RATE + SL_BLINK_EPS) as i32;
    if n < max_n && (n % 3) == rem_target {
        on_val
    } else {
        0
    }
}

/// Input event dispatched to [`GameInputState::process_event`] (`Game_Input`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GameInputEvent {
    /// Windows `WM_KEYDOWN` (`256`) with virtual key code `0..256`.
    KeyDown { key: u8 },
    /// Windows `WM_KEYUP` (`257`) with virtual key code `0..256`.
    KeyUp { key: u8 },
    /// Windows `WM_MOUSEMOVE` (`512`).
    MouseMove { x: i32, y: i32 },
    /// Windows `WM_LBUTTONDOWN` (`513`) / `WM_LBUTTONUP` (`514`).
    LeftButton { down: bool },
    /// Windows `WM_RBUTTONDOWN` (`516`) / `WM_RBUTTONUP` (`517`).
    RightButton { down: bool },
}

/// Pure-Rust keyboard, mouse, and cheat-code input state (`Game_Input`).
#[derive(Debug, Clone, PartialEq)]
pub struct GameInputState {
    /// Down state for 256 virtual key slots (`keys[k * 2]`).
    pub key_down: [u8; 256],
    /// Latch/release mask for 256 virtual key slots (`keys[k * 2 + 1]`).
    pub key_latch: [u8; 256],
    /// Normalized mouse X axis (`g_6d1b98` in `[-1.0, 1.0]`).
    pub mouse_x: f32,
    /// Normalized mouse Y axis (`g_6d1ba4` in `[-1.0, 1.0]`).
    pub mouse_y: f32,
    /// Mouse axis sensitivity scale.
    pub mouse_scale_x: f32,
    pub mouse_scale_y: f32,
    pub mouse_flip_x: bool,
    pub mouse_flip_y: bool,
    /// Left/right mouse buttons (`g_6d1b48`, `g_6d1b4c`).
    pub lbutton_down: bool,
    pub rbutton_down: bool,
    /// Cheat progress counters (`g_6d20a0[0..7]`).
    pub cheat_progress: [usize; 7],
    /// Latched cheat triggers (`g_6d2084..6d209c`).
    pub cheat_triggered: [bool; 7],
    /// Per-cheat forward matching flags (`g_678764[0..7]`: `true` = forward, `false` = reverse).
    pub cheat_forward_match: [bool; 7],
}

impl Default for GameInputState {
    fn default() -> Self {
        Self {
            key_down: [0; 256],
            key_latch: [1; 256],
            mouse_x: 0.0,
            mouse_y: 0.0,
            mouse_scale_x: 1.0,
            mouse_scale_y: 1.0,
            mouse_flip_x: false,
            mouse_flip_y: false,
            lbutton_down: false,
            rbutton_down: false,
            cheat_progress: [0; 7],
            cheat_triggered: [false; 7],
            cheat_forward_match: [true; 7],
        }
    }
}

impl GameInputState {
    /// Retail `Ck_Axis(v, size, scale, flip)` (`src/truck/vehicle.cpp:4470`).
    #[must_use]
    #[inline]
    pub fn map_mouse_axis(v: i32, size: i32, scale: f32, flip: bool) -> f32 {
        if size <= 0 {
            return 0.0;
        }
        let mut norm = (f64::from(v) / f64::from(size) - 0.5) * 2.0 * f64::from(scale);
        if flip {
            norm = -norm;
        }
        (norm as f32).clamp(-1.0, 1.0)
    }

    /// Resets cheat matching progress (`Car_Construct`).
    pub fn reset_cheats(&mut self) {
        self.cheat_progress = [0; 7];
        self.cheat_triggered = [false; 7];
    }

    /// Processes one Windows input message (`Game_Input`, `src/truck/vehicle.cpp:4431`).
    /// Returns `Some(cheat_idx)` if a cheat code completed on this keydown.
    pub fn process_event<H: VehicleHost>(
        &mut self,
        event: GameInputEvent,
        host: &mut H,
    ) -> Option<usize> {
        match event {
            GameInputEvent::KeyDown { key } => {
                let idx = usize::from(key);
                self.key_down[idx] = 1;
                let upper = key.to_ascii_uppercase();
                let mut fired = None;
                for (ci, code) in CHEAT_CODES.iter().enumerate() {
                    if self.cheat_triggered[ci] {
                        self.cheat_progress[ci] = 0;
                        continue;
                    }
                    let pos = self.cheat_progress[ci];
                    let expected = if self.cheat_forward_match[ci] {
                        code[pos]
                    } else {
                        code[code.len() - 1 - pos]
                    };
                    if upper != expected {
                        self.cheat_progress[ci] = 0;
                        continue;
                    }
                    let next = pos + 1;
                    self.cheat_progress[ci] = next;
                    if next != code.len() {
                        continue;
                    }
                    if ci == 5 && !host.dev_cheat_source_allowed() {
                        self.cheat_progress[ci] = 0;
                        continue;
                    }
                    self.cheat_progress[ci] = 0;
                    self.cheat_triggered[ci] = true;
                    fired = Some(ci);
                }
                fired
            }
            GameInputEvent::KeyUp { key } => {
                let idx = usize::from(key);
                if self.key_latch[idx] != 0 {
                    self.key_down[idx] = 0;
                }
                None
            }
            GameInputEvent::MouseMove { x, y } => {
                let (w, h) = host.screen_size();
                self.mouse_x = Self::map_mouse_axis(x, w, self.mouse_scale_x, self.mouse_flip_x);
                self.mouse_y = Self::map_mouse_axis(y, h, self.mouse_scale_y, self.mouse_flip_y);
                None
            }
            GameInputEvent::LeftButton { down } => {
                self.lbutton_down = down;
                if down && host.net_player_count() <= 1 {
                    host.on_center_cursor();
                }
                None
            }
            GameInputEvent::RightButton { down } => {
                self.rbutton_down = down;
                if down && host.net_player_count() <= 1 {
                    host.on_center_cursor();
                }
                None
            }
        }
    }
}

/// Control inputs supplied to [`PlayerViewState::player_controls`] (`Player_Controls`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PlayerControlInput {
    /// Split pedals enabled (`g_6d2068 != 0`).
    pub split_pedals: bool,
    /// Alternate gear-key binding (`g_6d206c == 1`).
    pub alt_gear_keys: bool,
    /// Primary gas/gear button (`g_67879c`).
    pub gas_btn: i16,
    /// Primary brake/handbrake button (`g_6787a0`).
    pub brake_btn: i16,
    /// Boost/modifier flag promoting `gas_btn`/`brake_btn` to `2` (`g_6787a4`).
    pub pedal_boost: bool,
    /// Raw steering axis input (`g_6787b8` in `[-1.0, 1.0]`).
    pub steer_axis: f32,
    /// Gas/combined pedal axis (`axis(2)`).
    pub gas_axis: f32,
    /// Split brake pedal axis (`axis(1)`).
    pub brake_axis: f32,
    /// Key-hold / key-up / key-down flags (`b9985`/`b9986`/`b9987`).
    pub key_hold: u8,
    pub key_up: u8,
    pub key_down: u8,
    /// Active frame tick counter (`pv->count != 0`).
    pub active_count: i32,
}

/// Summary output of [`PlayerViewState::player_frame`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PlayerFrameOutput {
    pub had_player_car: bool,
    pub camera_room: HostNodeHandle,
    pub camera_mat: Mat3x4,
    pub felt_gravity: [f32; 3],
    pub triggered_auto_recover: bool,
}

/// Pure-Rust owned `PlayerView` (`g_6d2078`) state stored inside [`crate::truck_world::TruckCore`].
#[derive(Debug, Clone, PartialEq)]
pub struct PlayerViewState {
    /// Attached player vehicle (`pb616`).
    pub player_car: Option<TruckCarId>,
    /// Attached cab/car type index (`i104`, `-1` when detached).
    pub car_type_104: i32,
    /// Detach/init sentinel flag (`i112`).
    pub flag_112: i32,
    /// Cached brake active flag (`i116 = cab.snap.brake_active_15440`).
    pub brake_active_116: i32,
    /// Attach timestamp (`f48`).
    pub attach_time_48: f32,
    /// Flipped-vehicle recovery timer start (`f44`, `1e6` when upright).
    pub flip_timer_44: f32,
    /// Flipped-vehicle countdown (`i1392`).
    pub flip_counter_1392: i32,
    /// Initial/active camera matrix (`cam52`).
    pub cam_mat_52: Mat3x4,
    /// Initial/active camera room (`camNode100`).
    pub cam_room_100: HostNodeHandle,
    /// Head pitch/roll matrix (`m472`).
    pub head_mat_472: Mat3x4,
    /// Eye mount matrix A (`m520`, translation = `f556..f564`).
    pub eye_mat_520: Mat3x4,
    /// Eye mount matrix B (`m568`, translation = `f604..f612`).
    pub eye_mat_568: Mat3x4,
    /// Pitch angle from catalog (`i200` as `f32`, `Obj_Float200`).
    pub head_pitch_200: f32,
    /// Current world camera matrix (`m1424`).
    pub cam_mat_1424: Mat3x4,
    /// Inverse world camera matrix (`m1472`).
    pub cam_inv_1472: Mat3x4,
    /// Cab sway local matrix (`m1520`).
    pub cab_sway_mat_1520: Mat3x4,
    /// Cab eye frame matrix (`m1568`).
    pub eye_frame_mat_1568: Mat3x4,
    /// Cab sway bounce height (`f1616`).
    pub bounce_h_1616: f32,
    /// Cab sway eased offset (`f1620..f1628`).
    pub sway_offset_1620: [f32; 3],
    /// 3D interior cab lean state (`EffView3D::f5084/f5088`).
    pub cab_lean_x_5084: f32,
    pub cab_lean_y_5088: f32,
    /// Camera mode (`i1400`: `0`=inside cab, `1`=chase/outside, `2`=flipped outside).
    pub camera_mode_1400: i32,
    /// Cab look direction (`i1396` in `-2..=2`).
    pub look_dir_1396: i32,
    /// Per-frame counter (`pv->count`) and last look-step frame (`pv->i108`).
    pub frame_count: i32,
    pub look_last_frame_108: i32,
    /// Player view feature bitmask (`dw1404`, default `254`).
    pub flags_1404: u32,
    /// Dashboard needle frame (`i1060` in `0..39`).
    pub needle_1060: i32,
    /// 2D cab lean / sway pixels (`i1368..i1388`).
    pub lean_x_1368: i32,
    pub lean_y_1372: i32,
    pub sway_x_1376: i32,
    pub sway_y_1380: i32,
    pub max_sway_x_1384: i32,
    pub max_sway_y_1388: i32,
    /// Gauge display scales (`f1260..f1272`).
    pub gauge_scales: [f32; 4],
    /// Last safe road-return checkpoint position (`i204`/`f216..f224`).
    pub road_pos_204: Vec3,
    /// Last safe road-return room name (`roomName228`).
    pub room_name_228: String,
    /// Exhaust spark burst direction (`f456..f464`) and last burst time (`f468`).
    pub spark_dir_456: Vec3,
    pub spark_last_time_468: f32,
    /// Keyboard pedal/cruise preference flags (`g_6d205c`, `g_6d2060`).
    pub engine_key_auto_6d205c: bool,
    pub engine_key_cruise_6d2060: bool,
    /// 5 `HistoryRegistry` handles matching `pv->hist[0..5]`:
    /// `(Ramp 1.0, Parabola 0.2, Root 1.0, Ramp 0.3, Ramp 0.3)`.
    pub hist_handles: [u64; 5],
    /// 3 `HistoryRegistry` handles for `Cab_ViewSway` (`hist4724`, `hist4756`, `hist4788`).
    pub view_sway_hist: [u64; 3],
    /// Start-lights countdown state (`pb1632` / `VehLightObj88`).
    pub start_lights: StartLightsState,
    /// Keyboard/mouse/cheat input state (`Game_Input`).
    pub input: GameInputState,
    /// Owned pure-Rust chase camera (`g_6f6968` / `WobChase`) + `CamAvoidState`.
    pub chase_camera: ChaseCamera,
    /// Single-frame TV monitor override (`g_cc6f6918 == 2 && tvCam->mode != 3`),
    /// pushed pre-frame so `player_frame` skips chase stepping and arms `reset_flag`.
    pub tv_override: Option<(HostNodeHandle, Mat3x4)>,
}

impl Default for PlayerViewState {
    fn default() -> Self {
        Self {
            player_car: None,
            car_type_104: -1,
            flag_112: 1,
            brake_active_116: 0,
            attach_time_48: 0.0,
            flip_timer_44: 1_000_000.0,
            flip_counter_1392: 0,
            cam_mat_52: Mat3x4::IDENTITY,
            cam_room_100: HostNodeHandle::NULL,
            head_mat_472: Mat3x4::IDENTITY,
            eye_mat_520: Mat3x4::IDENTITY,
            eye_mat_568: Mat3x4::IDENTITY,
            head_pitch_200: 0.0,
            cam_mat_1424: Mat3x4::IDENTITY,
            cam_inv_1472: Mat3x4::IDENTITY,
            cab_sway_mat_1520: Mat3x4::IDENTITY,
            eye_frame_mat_1568: Mat3x4::IDENTITY,
            bounce_h_1616: 0.0,
            sway_offset_1620: [0.0; 3],
            cab_lean_x_5084: 0.0,
            cab_lean_y_5088: 0.0,
            camera_mode_1400: 0,
            look_dir_1396: 0,
            frame_count: 0,
            look_last_frame_108: 0,
            flags_1404: 254,
            needle_1060: 19,
            lean_x_1368: 0,
            lean_y_1372: 0,
            sway_x_1376: 0,
            sway_y_1380: 0,
            max_sway_x_1384: 30,
            max_sway_y_1388: 30,
            gauge_scales: [40.0, 4.2, 100.0, 4.2],
            road_pos_204: Vec3::ZERO,
            room_name_228: String::new(),
            spark_dir_456: Vec3::new(0.0, -1.0, 0.0),
            spark_last_time_468: -100.0,
            engine_key_auto_6d205c: false,
            engine_key_cruise_6d2060: false,
            hist_handles: [0; 5],
            view_sway_hist: [0; 3],
            start_lights: StartLightsState::default(),
            input: GameInputState::default(),
            chase_camera: ChaseCamera::new(),
            tv_override: None,
        }
    }
}

impl PlayerViewState {
    /// Allocates the 5 retail `PlayerView` history filters (`Car_Construct`) and
    /// 3 `Cab_ViewSway` history filters inside `histories` if not already allocated.
    pub fn init_histories(&mut self, histories: &mut HistoryRegistry) {
        const PV_SPECS: [(FilterWindow, f32); 5] = [
            (FilterWindow::Ramp, 1.0),
            (FilterWindow::Parabola, 0.2),
            (FilterWindow::Root, 1.0),
            (FilterWindow::Ramp, 0.3),
            (FilterWindow::Ramp, 0.3),
        ];
        for (slot, (win, len)) in self.hist_handles.iter_mut().zip(PV_SPECS) {
            if *slot == 0 {
                *slot = histories.create(win, len, None, 0).unwrap_or(0);
            }
        }
        const VIEW_SWAY_SPECS: [(FilterWindow, f32, Option<FilterWindow>); 3] = [
            (FilterWindow::Ramp, 0.3, None),
            (FilterWindow::Ramp, 1.0, Some(FilterWindow::Ramp)),
            (FilterWindow::Ramp, 0.5, Some(FilterWindow::Ramp)),
        ];
        for (slot, (win, len, win2)) in self.view_sway_hist.iter_mut().zip(VIEW_SWAY_SPECS) {
            if *slot == 0 {
                *slot = histories.create(win, len, win2, 0).unwrap_or(0);
            }
        }
    }

    /// Destroys all owned history handles in `histories`.
    pub fn release_histories(&mut self, histories: &mut HistoryRegistry) {
        for slot in &mut self.hist_handles {
            if *slot != 0 {
                histories.destroy(*slot);
                *slot = 0;
            }
        }
        for slot in &mut self.view_sway_hist {
            if *slot != 0 {
                histories.destroy(*slot);
                *slot = 0;
            }
        }
    }

    /// Returns the validated live player vehicle (`Vehicle_GetValidatedPlayerCar`).
    #[must_use]
    pub fn validated_player_car(&self, vehicles: &VehicleFleet) -> Option<TruckCarId> {
        let id = self.player_car?;
        if vehicles.contains(id) {
            Some(id)
        } else {
            None
        }
    }

    /// Computes `PlayerView_GetCameraDelta556` (`m520.pos - m568.pos` via `f64`).
    #[must_use]
    pub fn camera_delta_556(&self) -> [f32; 3] {
        [
            (f64::from(self.eye_mat_520.m[9]) - f64::from(self.eye_mat_568.m[9])) as f32,
            (f64::from(self.eye_mat_520.m[10]) - f64::from(self.eye_mat_568.m[10])) as f32,
            (f64::from(self.eye_mat_520.m[11]) - f64::from(self.eye_mat_568.m[11])) as f32,
        ]
    }

    /// Returns `PlayerView_GetCameraOrigin604` (`m568.pos`).
    #[must_use]
    pub fn camera_origin_604(&self) -> [f32; 3] {
        [
            self.eye_mat_568.m[9],
            self.eye_mat_568.m[10],
            self.eye_mat_568.m[11],
        ]
    }

    /// Synchronizes safe road-return checkpoint onto both `PlayerView` and `car`
    /// (`PlayerView_SyncRoadCheckpoint`).
    pub fn sync_road_checkpoint(
        &mut self,
        vehicles: &mut VehicleFleet,
        car_id: TruckCarId,
        mat: &Mat3x4,
        room_name: Option<&str>,
    ) {
        let Some(car) = vehicles.get_mut(car_id) else {
            return;
        };
        self.road_pos_204 = Vec3::new(mat.m[9], mat.m[10], mat.m[11]);
        car.reset_mat_20212 = *mat;
        if let Some(name) = room_name
            && !name.is_empty()
        {
            self.room_name_228 = name.to_owned();
            car.reset_room_20260 = name.to_owned();
        }
    }

    /// Retail `King_53b130`: applies `engine_key_auto_6d205c` and `engine_key_cruise_6d2060`
    /// onto the attached player vehicle's cab via `CabFleet::engine_set_keys`.
    pub fn apply_engine_keys(&self, vehicles: &VehicleFleet, cabs: &mut CabFleet) {
        let Some(car_id) = self.player_car else {
            return;
        };
        let Some(cab_id) = vehicles.get(car_id).and_then(|c| c.cab) else {
            return;
        };
        cabs.engine_set_keys(
            cab_id,
            self.engine_key_auto_6d205c,
            self.engine_key_cruise_6d2060,
        );
    }

    /// Detaches the current player vehicle (`Player_DetachCar`, `vehicle.cpp:1622`).
    pub fn detach_car(
        &mut self,
        vehicles: &mut VehicleFleet,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
    ) {
        if let Some(car_id) = self.player_car {
            let trailer_opt = vehicles.get(car_id).and_then(|c| c.hitch_partner);
            vehicles.set_hidden_flag_with_trailer(car_id, false);
            if let Some(car) = vehicles.get_mut(car_id) {
                car.sync_flags_20900 &= 0xffff_ffcb; // clears bits 2, 4, 5
            }
            vehicles.car_set_flag_1204(car_id, 0, fleet, cabs);
            if let Some(tid) = trailer_opt {
                vehicles.car_set_flag_1204(tid, 0, fleet, cabs);
            }
        }
        self.player_car = None;
        self.car_type_104 = 0;
    }

    /// Retail `Av_Sink(v, h)`: lowers eye Z by `(h - 1.5) * 2/3` when `h < 3.0`, else by `1.0`
    /// (`vehicle.cpp:12587`).
    #[inline]
    fn av_sink(v: f32, h: f32) -> f32 {
        let hd = f64::from(h);
        if hd < AV_SINK_CAP_H {
            (f64::from(v) - (hd - AV_SINK_THRESH) * AV_SINK_SCALE) as f32
        } else {
            (f64::from(v) - 1.0) as f32
        }
    }

    /// Attaches a vehicle to `PlayerView` (`Viewer_AttachVehicle`, `vehicle.cpp:12602`).
    #[allow(clippy::too_many_arguments)]
    pub fn attach_vehicle<H: VehicleHost>(
        &mut self,
        car_id: TruckCarId,
        vehicles: &mut VehicleFleet,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        histories: &mut HistoryRegistry,
        host: &mut H,
    ) -> bool {
        self.detach_car(vehicles, fleet, cabs);
        if !vehicles.contains(car_id) {
            host.on_fatal("Viewer_AttachVehicle: null/invalid vehicle handle");
            return false;
        }
        self.init_histories(histories);
        self.player_car = Some(car_id);

        let (body_id, cab_opt, car_type, trailer_opt) = {
            let car = vehicles.get_mut(car_id).expect("checked contains");
            car.sync_flags_20900 |= 52; // bits 2, 4, 5
            (car.body, car.cab, car.car_type, car.hitch_partner)
        };
        // Retail `Ht2_VCall(v, 27, 1)` (`Car_Member156` -> `Car_SetFlag1204` + hitched trailer).
        vehicles.car_set_flag_1204(car_id, 1, fleet, cabs);
        if let Some(tid) = trailer_opt {
            vehicles.car_set_flag_1204(tid, 1, fleet, cabs);
        }

        if let Some(cab_id) = cab_opt {
            // Retail `Ht2_VCall(v, 28, 3)` (`Car_Forward21600` -> `Body_SetMode(3)` + hitched trailer).
            cabs.set_mode(cab_id, 3);
            if let Some(tid) = trailer_opt
                && let Some(tcab) = vehicles.get(tid).and_then(|t| t.cab)
            {
                cabs.set_mode(tcab, 3);
            }
            let (cab_type, mat6888, room6884, brake_active) = {
                let (s388, s390) = host.control_sliders_pct();
                let auto_gb = host.controls_auto_gearbox();
                let full_sim = if host.full_sim_enabled() { 1 } else { 0 };
                let mode = host.net_game_mode();
                let b9984 = if mode == 0 {
                    2
                } else if mode == 2
                    || ((self.flags_1404 & 1) != 0 && self.start_lights.hold_active_80)
                {
                    0
                } else {
                    2
                };
                cabs.set_auto_gearbox(cab_id, auto_gb);
                if let Some(cab) = cabs.get_mut(cab_id) {
                    cab.engine.full_sim_10088 = full_sim;
                    cab.engine.pedal_sens_10020 = (f64::from(s388) * 0.01) as f32;
                    cab.engine.grip_ease_10024 = (f64::from(s390) * 0.01) as f32;
                    cab.engine.b9984 = b9984;
                    cab.engine.f10084 = 0.5;
                    (
                        cab.pose.car_type_2252,
                        cab.pose.mat6888,
                        cab.pose.room6884,
                        cab.snap.brake_active_15440,
                    )
                } else {
                    (car_type, Mat3x4::IDENTITY, HostNodeHandle::NULL, 0)
                }
            };
            self.car_type_104 = cab_type;
            self.cam_mat_52 = mat6888;
            self.cam_room_100 = room6884;
            self.brake_active_116 = brake_active;
            self.apply_engine_keys(vehicles, cabs);
        } else {
            self.car_type_104 = car_type;
        }

        // Head and eye frames from `CarTypeRecord` (`spec = g_697914 + i104 * 2416`).
        if let Ok(idx) = usize::try_from(self.car_type_104)
            && let Some(rec) = catalog.types.records.get(idx)
        {
            let pitch = rec.cg_pitch_408;
            self.head_pitch_200 = pitch;
            self.head_mat_472 = Mat3x4::rotation_x(pitch);
            let mut eye = Vec3::new(
                rec.cg_offset_396[0],
                rec.cg_offset_396[1],
                rec.cg_offset_396[2],
            );
            let m692 = fleet
                .get(body_id)
                .map_or(Mat3x4::IDENTITY, |b| b.item.mat692);
            let rest_h = vehicles.get(car_id).map_or(0.0, |c| c.rest_height_21048);
            let h = (f64::from(m692.m[8]) * f64::from(eye.z)
                + f64::from(m692.m[5]) * f64::from(eye.y)
                + f64::from(m692.m[2]) * f64::from(eye.x)
                + f64::from(m692.m[11])
                - f64::from(rest_h)) as f32;
            if f64::from(h) > AV_SINK_THRESH {
                eye.z = Self::av_sink(eye.z, h);
            }
            let t = Mat3x4::translation(eye);
            self.eye_mat_520 = t;
            self.eye_mat_568 = t;
        } else {
            self.head_pitch_200 = 0.0;
            self.head_mat_472 = Mat3x4::IDENTITY;
            self.eye_mat_520 = Mat3x4::IDENTITY;
            self.eye_mat_568 = Mat3x4::IDENTITY;
        }

        self.reset_chase_camera_for_car(car_id, vehicles, fleet, catalog, host);
        let now = host.game_time();
        self.attach_time_48 = now as f32;
        self.flag_112 = 0;
        host.on_joy_command(4);

        if let Some(body) = fleet.get(body_id) {
            let m = body.active_matrix();
            self.cam_mat_1424 = m;
            self.road_pos_204 = Vec3::new(m.m[9], m.m[10], m.m[11]);
            if let Some(name) = host.node_name(body.item.room) {
                self.room_name_228 = name;
            }
        }

        // Fill all 5 history buffers in exact retail order `[2, 0, 1, 3, 4]` and the 3
        // `Cab_ViewSway` buffers (`Cv_FillNow` uses `Game_Time()`).
        let mv_time_bits = (host.main_view_time() as f32).to_bits();
        for idx in [2usize, 0, 1, 3, 4] {
            let h = self.hist_handles[idx];
            if h != 0 {
                histories.fill(h, mv_time_bits, 0);
            }
        }
        let gt_bits = (now as f32).to_bits();
        for &h in &self.view_sway_hist {
            if h != 0 {
                histories.fill(h, gt_bits, 0);
            }
        }

        host.on_center_cursor();
        self.input.mouse_x = 0.0;
        self.look_dir_1396 = 0;
        self.spark_dir_456 = Vec3::new(0.0, -1.0, 0.0);
        self.spark_last_time_468 = (now - 100.0) as f32;
        true
    }

    /// Computes cab sway matrix and bounce offset (`Cab_Sway`, `vehicle.cpp:14625`).
    pub fn step_cab_sway<H: VehicleHost>(
        &mut self,
        vehicles: &VehicleFleet,
        cabs: &CabFleet,
        host: &mut H,
    ) -> Mat3x4 {
        let cab_opt = self
            .validated_player_car(vehicles)
            .and_then(|id| vehicles.get(id))
            .and_then(|v| v.cab)
            .and_then(|cid| cabs.get(cid));

        let inp = if let Some(cab) = cab_opt {
            let mut wheel_arms = [[0.0_f32; 3]; 4];
            let mut wheel_loads = [0.0_f32; 4];
            for j in 0..4 {
                wheel_arms[j] = arr3(cab.snap.saved_mass_hubs_13252[j]);
                wheel_loads[j] = cab.wheels.wheel_loads_15248[j];
            }
            CabSwayInput {
                has_cab: true,
                pull_fwd_13228: cab.snap.local_eff_grav_13228.x,
                pull_side_13232: cab.snap.local_eff_grav_13228.y,
                frame_dt: host.frame_time(),
                speed_13100: cab.snap.saved_proj_speed_13100,
                speed_signed_13104: cab.snap.saved_fwd_speed_13104,
                hang_flag_10092: cab.engine.game_mode_10092,
                hang_state_16204: cab.wear.ramps[2].range,
                cam_lean_x_5084: self.cab_lean_x_5084,
                cam_lean_y_5088: self.cab_lean_y_5088,
                wheel_arms_13252: wheel_arms,
                wheel_loads_15248: wheel_loads,
                gravity: arr3(AXIS_Z),
                prev_bounce_h_1616: self.bounce_h_1616,
                prev_offset_1620: self.sway_offset_1620,
            }
        } else {
            CabSwayInput {
                has_cab: false,
                cam_lean_x_5084: self.cab_lean_x_5084,
                cam_lean_y_5088: self.cab_lean_y_5088,
                prev_bounce_h_1616: self.bounce_h_1616,
                prev_offset_1620: self.sway_offset_1620,
                ..CabSwayInput::default()
            }
        };

        let out = cab_sway(&inp);
        self.cab_sway_mat_1520 = out.cab_mat_1520;
        if cab_opt.is_some() {
            self.cab_lean_x_5084 = out.cam_lean_x_5084;
            self.cab_lean_y_5088 = out.cam_lean_y_5088;
            self.bounce_h_1616 = out.bounce_h_1616;
            self.sway_offset_1620 = out.offset_1620;
        }
        out.cab_mat_1520
    }

    /// Computes felt gravity direction inside the cab (`Cab_FeltGravity`, `vehicle.cpp:15180`).
    #[must_use]
    pub fn felt_gravity(&self, vehicles: &VehicleFleet, cabs: &CabFleet) -> [f32; 3] {
        let cab_opt = self
            .validated_player_car(vehicles)
            .and_then(|id| vehicles.get(id))
            .and_then(|v| v.cab)
            .and_then(|cid| cabs.get(cid));
        match cab_opt {
            Some(cab) => cab_felt_gravity(
                true,
                cab.snap.tipped_13124 != 0,
                arr3(cab.snap.local_eff_grav_13228),
                GRAVITY_DOWN,
            ),
            None => cab_felt_gravity(false, false, [0.0; 3], GRAVITY_DOWN),
        }
    }

    /// Computes the cab camera eye frame (`Cab_EyeFrame`, `vehicle.cpp:14688`).
    #[must_use]
    pub fn eye_frame<H: VehicleHost>(
        &self,
        keep: bool,
        vehicles: &VehicleFleet,
        host: &H,
    ) -> Mat3x4 {
        let car_opt = self
            .validated_player_car(vehicles)
            .and_then(|id| vehicles.get(id));
        let eye_h = car_opt.map_or(0.0, |c| c.eye_height_556650());
        let free_view = host.has_3d_cab_view();
        cab_eye_frame(&CabEyeFrameInput {
            has_car: car_opt.is_some(),
            free_view,
            keep,
            look_angle: host.camera_view_angle(),
            eye_height_1: eye_h,
            eye_height_2: eye_h,
            obj_float_200: if free_view && !keep {
                f64::from(self.head_pitch_200)
            } else {
                0.0
            },
            look_dir_1396: self.look_dir_1396,
            gravity: arr3(AXIS_Z),
            head_mat_472: self.head_mat_472,
            cab_mat_1520: self.cab_sway_mat_1520,
        })
    }

    /// Updates speedometer needle frame, 2D sway, shake, and lean (`CabView_Update`, `vehicle.cpp:4605`).
    pub fn update_cab_view<H: VehicleHost>(
        &mut self,
        vehicles: &VehicleFleet,
        cabs: &CabFleet,
        host: &mut H,
    ) {
        let car_opt = self
            .validated_player_car(vehicles)
            .and_then(|id| vehicles.get(id));
        let cab_opt = car_opt.and_then(|v| v.cab).and_then(|cid| cabs.get(cid));
        let (screen_w, screen_h) = host.screen_size();
        let mut wheel_loads = [0.0_f32; 4];
        if let Some(cab) = cab_opt {
            wheel_loads.copy_from_slice(&cab.wheels.wheel_loads_15248[..4]);
        }
        let inp = CabViewUpdateInput {
            has_car: car_opt.is_some(),
            has_cab: cab_opt.is_some(),
            is_outside_view_1400: self.camera_mode_1400 != 0,
            prev_needle_1060: self.needle_1060,
            car_speed_20960: car_opt.map_or(0.0, |c| c.speed_20960),
            default_tilt_702650: GRAVITY_DOWN,
            cab_tilt_13228: cab_opt.map_or([0.0; 3], |c| arr3(c.snap.local_eff_grav_13228)),
            wheel_loads_15248: wheel_loads,
            frame_dt: host.frame_time() as f32,
            eye_height_556650: car_opt.map_or(0.0, |c| c.eye_height_556650()),
            prev_sway_x_1376: self.sway_x_1376,
            prev_sway_y_1380: self.sway_y_1380,
            max_sway_x_1384: self.max_sway_x_1384,
            max_sway_y_1388: self.max_sway_y_1388,
            screen_w,
            screen_h,
            look_dir_1396: self.look_dir_1396,
        };
        let out = cab_view_update(&inp, || host.rng_i32());
        self.needle_1060 = out.needle_1060;
        if self.camera_mode_1400 == 0 {
            self.sway_x_1376 = out.sway_x_1376;
            self.sway_y_1380 = out.sway_y_1380;
            self.lean_x_1368 = out.lean_x_1368;
            self.lean_y_1372 = out.lean_y_1372;
        }
    }

    /// Updates 3D cab view sway and seat rotation (`Cab_ViewSway`, `vehicle.cpp:7552`).
    pub fn step_cab_view_sway<H: VehicleHost>(
        &mut self,
        rule_mat: Mat3x4,
        vehicles: &VehicleFleet,
        fleet: &MoverFleet,
        cabs: &CabFleet,
        histories: &mut HistoryRegistry,
        host: &mut H,
    ) -> Option<(Mat3x4, Mat3x4)> {
        if !host.has_3d_cab_view() || self.camera_mode_1400 != 0 {
            return None;
        }
        let car_id = self.validated_player_car(vehicles)?;
        let car = vehicles.get(car_id)?;
        let body = fleet.get(car.body)?;
        let cab_opt = car.cab.and_then(|cid| cabs.get(cid));
        self.init_histories(histories);

        let mut cam_c = self.eye_frame(true, vehicles, host);
        let bounce = cab_view_sway_bounce(&CabViewSwayBounceInput {
            has_cab: cab_opt.is_some(),
            rule_mat,
            cab_tilt_10720: cab_opt.map_or(0.0, |c| c.engine.pedal_10720),
            cab_pull_13228: cab_opt.map_or([0.0; 3], |c| arr3(c.snap.local_eff_grav_13228)),
            body_mat_692: body.item.mat692,
            cab_vel_10868: cab_opt.map_or([0.0; 3], |c| arr3(c.snap.saved_body_spin_10868)),
            eye_offset_556: [
                self.eye_mat_520.m[9],
                self.eye_mat_520.m[10],
                self.eye_mat_520.m[11],
            ],
        });

        let mv_now = host.main_view_time();
        let mv_dt = host.main_view_dt();
        let gt = host.game_time();
        if cab_opt.is_some() {
            let h_bounce = self.view_sway_hist[1];
            let h_roll = self.view_sway_hist[2];
            if let Err(msg) = histories.record(
                h_bounce,
                mv_now,
                bounce.bounce_xf.to_bits(),
                "cab_view_sway_bounce",
                || (mv_dt, gt),
            ) {
                host.on_fatal(&msg);
            }
            if let Err(msg) = histories.record(
                h_roll,
                mv_now,
                bounce.roll_yf.to_bits(),
                "cab_view_sway_roll",
                || (mv_dt, gt),
            ) {
                host.on_fatal(&msg);
            }
            let f1 = f64::from(histories.filter_value(h_bounce, mv_now));
            let f2 = f64::from(histories.filter_value(h_roll, mv_now));
            cam_c = cab_view_sway_apply_filters(cam_c, f1, f2);
        }

        if (self.flags_1404 & 0x100) != 0 {
            let (p1, p2) = cab_view_sway_lean_angles(
                host.camera_view_angle(),
                body.item.saved_mat_3336.m[2],
                body.item.saved_mat_3336.m[5],
            );
            let h_lean = self.view_sway_hist[0];
            if let Err(msg) =
                histories.record(h_lean, mv_now, p1.to_bits(), "cab_view_sway_lean", || {
                    (mv_dt, gt)
                })
            {
                host.on_fatal(&msg);
            }
            let f3 = f64::from(histories.filter_value(h_lean, mv_now));
            cam_c = cab_view_sway_lean_apply(cam_c, p2, f3);
        }

        host.on_cab_view_sway_frames(&cam_c, &bounce.seat_mat);
        Some((cam_c, bounce.seat_mat))
    }

    /// Routes player pedal, steering, gearbox, diff-lock, and horn controls into the
    /// attached vehicle's cab (`Player_Controls`, `vehicle.cpp:11345`).
    pub fn player_controls<H: VehicleHost>(
        &mut self,
        inp: &PlayerControlInput,
        vehicles: &mut VehicleFleet,
        fleet: &MoverFleet,
        cabs: &mut CabFleet,
        histories: &mut HistoryRegistry,
        host: &mut H,
    ) -> f64 {
        let Some(car_id) = self.validated_player_car(vehicles) else {
            return 0.0;
        };
        let Some(cab_id) = vehicles.get(car_id).and_then(|v| v.cab) else {
            return 0.0;
        };
        let pass_obj = i32::from(host.has_3d_cab_view());
        if let Some(cab) = cabs.get_mut(cab_id) {
            cab.engine.pass_obj_10076 = pass_obj;
        }
        if inp.active_count == 0 {
            return 0.0;
        }
        self.init_histories(histories);

        let mv_now = host.main_view_time();
        let mv_dt = host.main_view_dt();
        let gt = host.game_time();

        // Pedals (`hist[0]`).
        let h_pedal = self.hist_handles[0];
        if let Err(msg) = histories.record(h_pedal, mv_now, inp.gas_axis.to_bits(), "pedal", || {
            (mv_dt, gt)
        }) {
            host.on_fatal(&msg);
        }
        let filtered_pedal = f64::from(histories.filter_value(h_pedal, mv_now));
        let (throttle, mut brake) = if inp.split_pedals {
            (
                ((filtered_pedal + 1.0) * PC_HALF) as f32,
                ((f64::from(inp.brake_axis) + 1.0) * PC_HALF) as f32,
            )
        } else if filtered_pedal >= 0.0 {
            (filtered_pedal as f32, 0.0)
        } else {
            let v3 = filtered_pedal * filtered_pedal * filtered_pedal;
            (0.0, (-v3) as f32)
        };

        // Steering (`hist[1]`): preserves signed `fv < 0.5` branch and `!(mf > 0.0)` sign flip.
        let h_steer = self.hist_handles[1];
        if let Err(msg) =
            histories.record(h_steer, mv_now, inp.steer_axis.to_bits(), "steer", || {
                (mv_dt, gt)
            })
        {
            host.on_fatal(&msg);
        }
        let fv = f64::from(histories.filter_value(h_steer, mv_now));
        let x = f64::from(inp.steer_axis);
        let t = (safe_sqrt((x - fv).abs()) * PC_STEER_BLEND_K + PC_STEER_BLEND_BASE).min(1.0);
        let m = (1.0 - t) * fv + t * x;
        let mf = m as f32;
        let am = m.abs();
        let mut mag = if fv < PC_HALF {
            ((PC_C1_A * am + PC_C1_B) * am + PC_C1_C) * am
        } else {
            ((PC_C2_A * am + PC_C2_B) * am + PC_C2_C) * am + PC_C2_D
        };
        if le_or_unordered(mf, 0.0) {
            mag = -mag;
        }
        let steer_out = mag as f32;

        let mut gas_btn = inp.gas_btn;
        let mut brake_btn = inp.brake_btn;
        if inp.pedal_boost {
            if gas_btn != 0 {
                gas_btn = 2;
            }
            if brake_btn != 0 {
                brake_btn = 2;
            }
        }

        // Read gearbox, horn, and diff-lock actions from host before borrowing cab mutably.
        let is_auto = cabs
            .get(cab_id)
            .is_some_and(|c| c.drivetrain.auto_gearbox_7188 != 0);
        let (up_act, dn_act) = if is_auto && inp.alt_gear_keys {
            (host.action_state(10), host.action_state(11))
        } else {
            (host.action_state(5), host.action_state(6))
        };
        let rev_act = host.action_state(7);
        let neutral_act = host.action_state(17);
        let diff_act = host.action_state(41);
        let horn_act = host.action_state(22);
        let kp_692 = host.key_profile_flag_692();

        if let Some(cab) = cabs.get_mut(cab_id) {
            cab.engine.pass_obj_10076 = pass_obj;
            cab.engine.manual_gas_10004 = gas_btn;
            cab.engine.brake_key_10006 = brake_btn;
            cab.engine.manual_throttle_9996 = throttle;
            cab.engine.pedal_brake_10000 = brake;
            if cab.engine.b9984 == 0 {
                cab.engine.brake_key_10006 = 1;
                brake = 1.0;
                cab.engine.pedal_brake_10000 = brake;
            }
            cab.engine.cruise_target_10012 = steer_out;
            cab.engine.key_hold_9985 = inp.key_hold;
            cab.engine.key_up_9986 = inp.key_up;
            cab.engine.key_down_9987 = inp.key_down;

            if cab.engine.b9984 == 2 {
                if cab.drivetrain.auto_gearbox_7188 != 0 {
                    let up = up_act;
                    let dn = if rev_act != 0 { 2 } else { dn_act };
                    cab.engine.gear_req_10054 = if up != 0 {
                        if dn != 0 { 21 } else { 100 }
                    } else if dn != 0 {
                        20
                    } else if neutral_act != 0 || inp.alt_gear_keys {
                        21
                    } else {
                        0
                    };
                } else {
                    let up = up_act;
                    let dn = if rev_act != 0 { 2 } else { dn_act };
                    if up != 0 {
                        cab.engine.gear_req_10054 = if dn != 0 {
                            21
                        } else if up == 2 {
                            22
                        } else {
                            1
                        };
                    } else if dn != 0 {
                        cab.engine.gear_req_10054 = if dn == 2 { 20 } else { -1 };
                    } else if neutral_act != 0 {
                        cab.engine.gear_req_10054 = 21;
                    } else {
                        let n = (cab.snap.saved_gear_max_15324 - 1).max(0);
                        let mut matched = false;
                        for i in 0..n {
                            if host.action_state(8 + i) != 0 {
                                cab.engine.gear_req_10054 = (22 + i) as i16;
                                matched = true;
                                break;
                            }
                        }
                        if !matched {
                            cab.engine.gear_req_10054 = if rev_act != 0 {
                                20
                            } else if kp_692 == 1 {
                                21
                            } else {
                                0
                            };
                        }
                    }
                }
            }

            if diff_act != 0 {
                cab.engine.starter_req_10108 = if cab.snap.saved_clutch_15488 == 2 {
                    -1
                } else {
                    1
                };
            }
            cab.engine.rev_key_10010 = horn_act as u16;
        }

        let _ = vehicles.car_557000(car_id, fleet, cabs);
        vehicles.car_working_order(car_id, fleet)
    }

    /// Sets or clears the single-frame TV monitor override (`g_cc6f6918 == 2 && tvCam->mode != 3`).
    pub fn set_tv_override(&mut self, override_pose: Option<(HostNodeHandle, Mat3x4)>) {
        self.tv_override = override_pose;
    }

    /// Executes one retail `Car_AskNear` (`world_objects.cpp:538-568`) probe via `SceneHost::query_scene`.
    #[allow(clippy::too_many_arguments)]
    fn ask_near_scene<H: SceneHost>(
        fleet: &MoverFleet,
        contact_slots: &[Option<MoverId>; 6],
        skip_trailer: Option<MoverId>,
        probe_room: HostNodeHandle,
        start: Vec3,
        end: Vec3,
        radius: f32,
        use_skip_in_room: bool,
        host: &mut H,
    ) -> CamProbeResult<HostNodeHandle> {
        let room_skip = if use_skip_in_room { skip_trailer } else { None };
        let to_probe = |hit: SceneQueryHit, flags: u32, default_room: HostNodeHandle| {
            let hit_room = if hit.hit_node.is_null() {
                default_room
            } else {
                hit.hit_node
            };
            CamProbeResult {
                flags,
                hit_room,
                hit_point: hit.point,
                hit_normal: hit.normal,
                hit_mat: hit.rel_mat,
            }
        };

        // 1. Up to 6 neighbor movers (`MovingItem_GetSlot`), stopping at first `None`.
        for &slot_opt in contact_slots {
            let Some(neighbor_id) = slot_opt else {
                break;
            };
            if Some(neighbor_id) == skip_trailer {
                continue;
            }
            let neighbor_node = fleet
                .get(neighbor_id)
                .map_or(HostNodeHandle::NULL, |m| m.item.host_node);
            if !neighbor_node.is_null()
                && let Some(hit) = host.query_scene(
                    SceneQueryKind::CamAvoidNeighbor,
                    room_skip,
                    neighbor_node,
                    start,
                    end,
                    radius,
                )
                && hit.raw_flags != 0
            {
                return to_probe(hit, hit.raw_flags, probe_room);
            }
        }

        // 2. Room secondary parts (`Model_FindPart2(room)`).
        if let Some(hit) = host.query_scene(
            SceneQueryKind::CamAvoidPart2,
            room_skip,
            probe_room,
            start,
            end,
            radius,
        ) && hit.raw_flags != 0
        {
            return to_probe(hit, hit.raw_flags, probe_room);
        }

        // 3. Room primary parts (`Model_FindPart1(room)`).
        if let Some(hit) = host.query_scene(
            SceneQueryKind::CamAvoidPart1,
            room_skip,
            probe_room,
            start,
            end,
            radius,
        ) && hit.raw_flags != 0
        {
            return to_probe(hit, hit.raw_flags, probe_room);
        }

        // 4. Room portal check (`vcall(room, 13, 0, q)`).
        let room_hit = host.query_scene(
            SceneQueryKind::CamAvoidRoom,
            room_skip,
            probe_room,
            start,
            end,
            radius,
        );
        let r = room_hit.map_or(0, |h| h.raw_flags);
        let next_room = room_hit
            .map(|h| h.hit_node)
            .filter(|n| !n.is_null())
            .unwrap_or(probe_room);
        if (r & 2) == 0 {
            return room_hit.map_or(
                CamProbeResult {
                    flags: r,
                    hit_room: next_room,
                    hit_point: Vec3::ZERO,
                    hit_normal: Vec3::new(0.0, 0.0, 1.0),
                    hit_mat: Mat3x4::IDENTITY,
                },
                |h| to_probe(h, r, next_room),
            );
        }

        // 5. Crossed into `next_room`: probe `Model_FindPart2(next_room)` then `Model_FindPart1(next_room)`.
        if let Some(hit) = host.query_scene(
            SceneQueryKind::CamAvoidPart2,
            room_skip,
            next_room,
            start,
            end,
            radius,
        ) && hit.raw_flags != 0
        {
            return to_probe(hit, hit.raw_flags | r, next_room);
        }
        if let Some(hit) = host.query_scene(
            SceneQueryKind::CamAvoidPart1,
            room_skip,
            next_room,
            start,
            end,
            radius,
        ) && hit.raw_flags != 0
        {
            return to_probe(hit, hit.raw_flags | r, next_room);
        }
        room_hit.map_or(
            CamProbeResult {
                flags: r,
                hit_room: next_room,
                hit_point: Vec3::ZERO,
                hit_normal: Vec3::new(0.0, 0.0, 1.0),
                hit_mat: Mat3x4::IDENTITY,
            },
            |h| to_probe(h, r, next_room),
        )
    }

    /// Gathers retail `Cam_ChaseStep` inputs for `car_id` (distinct `car_node_mat` vs `car_body_mat`,
    /// `car_point_1`, `skip_trailer`, `has_trailer_zoom`, `car_room`, and `contact_slots`).
    #[allow(clippy::type_complexity)]
    fn chase_car_context<H: VehicleHost>(
        &self,
        car_id: TruckCarId,
        vehicles: &VehicleFleet,
        fleet: &MoverFleet,
        catalog: &CarCatalog,
        host: &mut H,
    ) -> Option<(
        Mat3x4,
        Mat3x4,
        Vec3,
        Option<MoverId>,
        bool,
        HostNodeHandle,
        [Option<MoverId>; 6],
        ChaseCameraInput,
    )> {
        let car = vehicles.get(car_id)?;
        let body = fleet.get(car.body)?;
        let car_body_mat = body.item.mat500;
        let car_node_mat = if body.item.host_node.is_null() {
            body.item.mat692 * car_body_mat
        } else {
            host.node_get_world_matrix(body.item.host_node)
        };
        let car_room = if body.item.host_node.is_null() {
            body.item.room
        } else {
            host.node_root(body.item.host_node)
        };
        let car_point_1 = usize::try_from(car.car_type)
            .ok()
            .and_then(|idx| catalog.types.records.get(idx))
            .and_then(|rec| rec.point(1))
            .map_or(Vec3::ZERO, v3);
        let is_tractor = car.kind == VehicleKind::Tractor;
        let skip_trailer = if is_tractor {
            car.hitch_partner
                .and_then(|tid| vehicles.get(tid))
                .map(|t| t.body)
        } else {
            None
        };
        // Deviation DEV-007: enable 18..25 m trailer chase zoom for the player's own hitched
        // semitrailer too (retail only checked networked `flag_21028 != 0`).
        let has_trailer_zoom = is_tractor && (car.flag_21028 != 0 || skip_trailer.is_some());
        let input = ChaseCameraInput {
            zoom_in: host.action_state(24) != 0,
            zoom_out: host.action_state(25) != 0,
            orbit_left: host.action_state(26) != 0,
            orbit_right: host.action_state(27) != 0,
            allow_zoom: self.camera_mode_1400 != 0,
        };
        Some((
            car_node_mat,
            car_body_mat,
            car_point_1,
            skip_trailer,
            has_trailer_zoom,
            car_room,
            body.item.contact_slots,
            input,
        ))
    }

    /// Resets `self.chase_camera` (`WorldObj_Reset`, `world_objects.cpp:1485-1503`).
    pub fn reset_chase_camera_for_car<H: VehicleHost>(
        &mut self,
        car_id: TruckCarId,
        vehicles: &VehicleFleet,
        fleet: &MoverFleet,
        catalog: &CarCatalog,
        host: &mut H,
    ) {
        let Some((
            car_node_mat,
            car_body_mat,
            car_point_1,
            skip_trailer,
            has_trailer_zoom,
            car_room,
            contact_slots,
            input,
        )) = self.chase_car_context(car_id, vehicles, fleet, catalog, host)
        else {
            self.chase_camera.reset(11.5);
            return;
        };
        let mv_dt = host.main_view_dt();
        let _ = self.chase_camera.reset_with(
            mv_dt,
            input,
            &car_node_mat,
            &car_body_mat,
            car_point_1,
            has_trailer_zoom,
            car_room,
            |probe_room, start, end, radius, use_skip| {
                Self::ask_near_scene(
                    fleet,
                    &contact_slots,
                    skip_trailer,
                    probe_room,
                    start,
                    end,
                    radius,
                    use_skip,
                    host,
                )
            },
        );
    }

    /// Executes one core `Player_Frame` simulation tick (`vehicle.cpp:10571`), updating
    /// look direction, camera toggle, flipped auto-recovery, camera matrix, safe road
    /// checkpoint, felt gravity, cab view, and exhaust spark burst (excluding 2D HUD blitting).
    #[allow(clippy::too_many_arguments)]
    pub fn player_frame<H: VehicleHost>(
        &mut self,
        vehicles: &mut VehicleFleet,
        fleet: &mut MoverFleet,
        cabs: &mut CabFleet,
        catalog: &CarCatalog,
        sparks: &mut SparksPool,
        histories: &mut HistoryRegistry,
        ai: &mut AiWorld,
        ai_host: &mut dyn AiHost,
        host: &mut H,
    ) -> PlayerFrameOutput {
        let tv_override = self.tv_override.take();
        let Some(car_id) = self.validated_player_car(vehicles) else {
            self.player_car = None;
            host.on_queue_post_event(1);
            return PlayerFrameOutput {
                had_player_car: false,
                camera_room: self.cam_room_100,
                camera_mat: self.cam_mat_1424,
                felt_gravity: GRAVITY_DOWN,
                triggered_auto_recover: false,
            };
        };

        self.init_histories(histories);
        self.frame_count = self.frame_count.wrapping_add(1);
        let dt = host.frame_time();
        let now = host.game_time();

        // 1. Look direction (`i1396` in `-2..=2`) with frame-lag debounce (`vehicle.cpp:10581-10625`).
        if self.camera_mode_1400 == 0 {
            let lag = if dt < PF_LAG_DT { 1 } else { 0 };
            if self.look_dir_1396 == 0 {
                self.look_last_frame_108 = self.frame_count;
            }
            let right = host.action_state(26) != 0;
            let left = host.action_state(27) != 0;
            if (right || left) && host.net_player_count() <= 1 {
                host.on_center_cursor();
            }
            if right {
                let v = self.look_dir_1396;
                if v < 0 {
                    self.look_dir_1396 = 0;
                } else if v == 0 || self.frame_count.wrapping_sub(self.look_last_frame_108) > lag {
                    self.look_last_frame_108 = self.frame_count;
                    self.look_dir_1396 = v + 1;
                }
            } else if left {
                let v = self.look_dir_1396;
                if v > 0 {
                    self.look_dir_1396 = 0;
                } else if v == 0 || self.frame_count.wrapping_sub(self.look_last_frame_108) > lag {
                    self.look_last_frame_108 = self.frame_count;
                    self.look_dir_1396 = v - 1;
                }
            } else {
                let v = self.look_dir_1396;
                self.look_dir_1396 = if v == 2 {
                    1
                } else if v == -2 {
                    -1
                } else {
                    0
                };
            }
            self.look_dir_1396 = self.look_dir_1396.clamp(-2, 2);
        } else {
            self.look_dir_1396 = 0;
        }

        // 2. Camera mode toggle (`Act(20) == 1` when `flags_1404 & 2`, `vehicle.cpp:10627-10644`).
        if (self.flags_1404 & 2) != 0 && host.action_state(20) == 1 {
            self.camera_mode_1400 = if self.camera_mode_1400 == 0 { 1 } else { 0 };
            if host.net_player_count() <= 1 {
                host.on_center_cursor();
            }
            if self.camera_mode_1400 != 0 {
                self.reset_chase_camera_for_car(car_id, vehicles, fleet, catalog, host);
            }
            host.on_camera_mode_changed(self.camera_mode_1400);
        }

        // 3. Cab sliders & flipped auto-recovery (`vehicle.cpp:10646-10684`).
        let mut triggered_auto_recover = false;
        let (body_id, cab_opt, player_opt) = {
            let car = vehicles.get(car_id).expect("validated");
            (car.body, car.cab, car.player)
        };
        let mut cab_tipped = false;
        if let Some(cab_id) = cab_opt {
            let (s388, s390) = host.control_sliders_pct();
            if let Some(cab) = cabs.get_mut(cab_id) {
                cab.engine.pedal_sens_10020 = (f64::from(s388) * 0.01) as f32;
                cab.engine.grip_ease_10024 = (f64::from(s390) * 0.01) as f32;
                cab.engine.f10084 = 0.3;
                cab_tipped = cab.snap.tipped_13124 != 0;
            }
            if !cab_tipped && self.camera_mode_1400 == 2 {
                self.camera_mode_1400 = 0;
            }
            if cab_tipped {
                if now < f64::from(self.flip_timer_44) {
                    self.flip_timer_44 = now as f32;
                    if (self.flags_1404 & 16) != 0 {
                        host.on_sound_event(VehicleSoundEvent::FlipWarning);
                    }
                }
                let cnt = 1 - ((now - f64::from(self.flip_timer_44)) * PF_FLIP_SCALE) as i32;
                self.flip_counter_1392 = cnt;
                if !(0..=100_000).contains(&cnt) {
                    self.flip_counter_1392 = 0;
                    triggered_auto_recover = true;
                }
            } else {
                self.flip_timer_44 = 1_000_000.0;
                self.flip_counter_1392 = 0;
            }
        }

        // 4. Camera update (`m1424`, `m1472`, `vehicle.cpp:10694-10788`).
        let mv_now = host.main_view_time();
        let mv_dt = host.main_view_dt();
        let body_room = fleet
            .get(body_id)
            .map_or(HostNodeHandle::NULL, |b| b.item.room);
        let body_mat = fleet
            .get(body_id)
            .map_or(Mat3x4::IDENTITY, |b| b.active_matrix());
        let mut cam_room = body_room;
        if self.camera_mode_1400 != 0 {
            vehicles.set_hidden_flag_with_trailer(car_id, false);
            if let Some((tv_room, tv_mat)) = tv_override {
                // Retail `Cam_ChaseStep` (`world_objects.cpp:3579-3584`): TV monitor override
                // skips chase zoom/orbit/avoidance/smoothing and arms `reset_flag`.
                self.chase_camera.reset_flag = true;
                self.cam_mat_1424 = tv_mat;
                cam_room = tv_room;
            } else if let Some((
                car_node_mat,
                car_body_mat,
                car_point_1,
                skip_trailer,
                has_trailer_zoom,
                car_room,
                contact_slots,
                input,
            )) = self.chase_car_context(car_id, vehicles, fleet, catalog, host)
            {
                let (chase_room, chase_mat) = self.chase_camera.step_with(
                    mv_dt,
                    f64::from(PF_CHASE_DAMP),
                    input,
                    &car_node_mat,
                    &car_body_mat,
                    car_point_1,
                    has_trailer_zoom,
                    car_room,
                    |probe_room, start, end, radius, use_skip| {
                        Self::ask_near_scene(
                            fleet,
                            &contact_slots,
                            skip_trailer,
                            probe_room,
                            start,
                            end,
                            radius,
                            use_skip,
                            host,
                        )
                    },
                );
                self.cam_mat_1424 = chase_mat;
                cam_room = chase_room;
            }
            self.cab_sway_mat_1520 = Mat3x4::IDENTITY;
            self.eye_frame_mat_1568 = Mat3x4::IDENTITY;
            self.bounce_h_1616 = 0.0;
            self.sway_offset_1620 = [0.0; 3];
            if host.has_3d_cab_view() {
                // Retail `Cab_Update` (`vehicle.cpp:1147-1151`): zero cab lean and feed 0 into the 3 cab-view-sway filters while in exterior view.
                self.cab_lean_x_5084 = 0.0;
                self.cab_lean_y_5088 = 0.0;
                for &h in &self.view_sway_hist {
                    if h != 0
                        && let Err(msg) = histories.record(h, mv_now, 0, "cab_out", || (mv_dt, now))
                    {
                        host.on_fatal(&msg);
                    }
                }
            }
            for idx in [3usize, 4] {
                let h = self.hist_handles[idx];
                if let Err(msg) =
                    histories.record(h, mv_now, 0.0_f32.to_bits(), "cam_out", || (mv_dt, now))
                {
                    host.on_fatal(&msg);
                }
            }
        } else {
            vehicles.set_hidden_flag_with_trailer(car_id, true);
            let _ = self.step_cab_sway(vehicles, cabs, host);
            self.eye_frame_mat_1568 = self.eye_frame(false, vehicles, host);
            // Retail `Player_Frame` (`vehicle.cpp:10753`) uses `SceneObj_Matrix324`
            // (the scene node's local matrix = `mat692 * mat500`), not raw `mat500`.
            let mut v_mat = fleet.get(body_id).map_or(body_mat, |b| {
                if b.item.host_node.is_null() {
                    b.item.mat692 * body_mat
                } else {
                    host.node_get_local_matrix(b.item.host_node)
                }
            });
            let mut cam = self.eye_frame_mat_1568 * self.eye_mat_520;
            let cos_a = f64::from(host.camera_view_angle()).cos().abs() as f32;
            if (self.flags_1404 & 0x100) != 0 {
                let p = matrix_to_angles(&v_mat);
                let r_in = (p[5] * PF_LEAN_SCALE) as f32;
                let p_in = (p[4] * PF_LEAN_SCALE) as f32;
                let h3 = self.hist_handles[3];
                let h4 = self.hist_handles[4];
                if let Err(msg) =
                    histories.record(h3, mv_now, r_in.to_bits(), "cam_lean3", || (mv_dt, now))
                {
                    host.on_fatal(&msg);
                }
                if let Err(msg) =
                    histories.record(h4, mv_now, p_in.to_bits(), "cam_lean4", || (mv_dt, now))
                {
                    host.on_fatal(&msg);
                }
                let f3 = histories.filter_value(h3, mv_now);
                let f4 = histories.filter_value(h4, mv_now);
                let b = (p[4] - f64::from(f4) * f64::from(cos_a)) as f32;
                let c = (f64::from(cos_a) + 1.0) * p[5] * PF_HALF;
                let c2 = c - f64::from(f3) * f64::from(cos_a) * PF_HALF;
                v_mat = matrix_from_pose(p[0], p[1], p[2], p[3], f64::from(b), c2);
            }
            cam = cam * v_mat;
            let body_pos = Vec3::new(body_mat.m[9], body_mat.m[10], body_mat.m[11]);
            let cam_pos = Vec3::new(cam.m[9], cam.m[10], cam.m[11]);
            if let Some(next_room) = host.query_room_transition(body_room, body_pos, cam_pos) {
                cam_room = next_room;
            }
            self.cam_mat_1424 = cam;
            let rule_mat = host.cab_rule_mat();
            let _ = self.step_cab_view_sway(rule_mat, vehicles, fleet, cabs, histories, host);
        }

        self.cam_room_100 = cam_room;
        self.cam_inv_1472 = self.cam_mat_1424.inverse();
        host.on_view_set_camera(cam_room, &self.cam_mat_1424);

        // 5. Update safe road checkpoint when upright and on-road (`saved_proj_speed * 0.3 > |pos - roadPt| - width`).
        if !cab_tipped
            && player_opt.is_some()
            && let Some(cab_id) = cab_opt
            && let Some(cab) = cabs.get(cab_id)
            && let Some(body) = fleet.get(body_id)
        {
            let pos = Vec3::new(body_mat.m[9], body_mat.m[10], body_mat.m[11]);
            let rpos = ai.get_position_id_v(pos.x, pos.y, pos.z, ai_host);
            if rpos.road >= 0 {
                let road_pt = v3(ai.road_coordinates_f32(rpos, ai_host));
                let width = ai.road_get_parameters(rpos, ai_host).width;
                let dist = (pos - road_pt).length();
                let spd = f64::from(cab.snap.saved_proj_speed_13100);
                if spd * PF_ROAD_VEL_K > dist - width {
                    let rname = host.node_name(body.item.room);
                    self.sync_road_checkpoint(vehicles, car_id, &body_mat, rname.as_deref());
                }
            }
        }

        // 6. Felt gravity, 2D cab view update, and exhaust spark burst.
        let felt_gravity = self.felt_gravity(vehicles, cabs);
        if !host.has_3d_cab_view() {
            self.update_cab_view(vehicles, cabs, host);
        }
        if now >= f64::from(self.spark_last_time_468)
            && now <= f64::from(self.spark_last_time_468) + 0.5
        {
            let origin = Vec3::new(body_mat.m[9], body_mat.m[10], body_mat.m[11]);
            let _ = sparks.burst(
                arr3(origin),
                arr3(self.spark_dir_456),
                2,
                mv_now,
                &mut || host.rng_i32(),
            );
        }

        host.on_queue_post_event(1);
        PlayerFrameOutput {
            had_player_car: true,
            camera_room: cam_room,
            camera_mat: self.cam_mat_1424,
            felt_gravity,
            triggered_auto_recover,
        }
    }

    /// Restarts the start-lights sequence (`Obj53e490_Restart`, `vehicle.cpp:214`).
    pub fn start_lights_restart<H: VehicleHost>(&mut self, host: &mut H) {
        let now = host.game_time();
        self.start_lights.t_wait_56 = (now + 2.0) as f32;
        self.start_lights.t_red_60 = (now + 4.0) as f32;
        self.start_lights.phase_72 = 0;
        self.start_lights.go_fired_40 = false;
        self.start_lights.t_amber_64 = (now + 6.0) as f32;
        host.on_queue_post_event(1);
    }

    /// Applies switch selection to the 3 start-light nodes (`Obj53e4d0_Select`, `vehicle.cpp:225`).
    fn select_start_light_switches<H: SceneHost>(&self, sel: i32, host: &mut H) {
        for (i, &node) in self.start_lights.switches_44.iter().enumerate() {
            if !node.is_null() {
                host.switch_select(node, i32::from(sel == (i as i32 + 1)), true);
            }
        }
    }

    /// Executes one start-lights state machine step (`StartLights_Update`, `vehicle.cpp:3789`).
    ///
    /// Preserves exact retail top-down single-frame evaluation (`3 -> 4`, `2 -> 3`, `1 -> 2`,
    /// `0 -> 2` skipping phase `1`), `Sl_Blink` cadence, and `Sl_Go` unlock (`cab.engine.b9984 = 2`).
    pub fn start_lights_update<H: VehicleHost>(
        &mut self,
        vehicles: &VehicleFleet,
        cabs: &mut CabFleet,
        host: &mut H,
    ) -> StartLightsOutput {
        let mut out = StartLightsOutput::default();
        if !self.start_lights.suspended_84 && (self.flags_1404 & 1) == 0 {
            if self.start_lights.hold_active_80 {
                self.fire_start_lights_go(vehicles, cabs);
                out.triggered_go = true;
            }
            return out;
        }

        let t = host.game_time();
        if self.start_lights.enabled_32
            && !self.start_lights.suspended_84
            && self.start_lights.phase_72 < 4
        {
            // Evaluated strictly top-down matching retail `vehicle.cpp:3810-3840`.
            if self.start_lights.phase_72 == 3 {
                if t > f64::from(self.start_lights.t_green_68) {
                    self.start_lights.phase_72 = 4;
                    self.start_lights.selected_36 = -1;
                } else {
                    self.start_lights.selected_36 = 3;
                }
            }
            if self.start_lights.phase_72 == 2 {
                if t > f64::from(self.start_lights.t_amber_64) {
                    self.start_lights.phase_72 = 3;
                    self.start_lights.t_amber_64 = t as f32;
                    self.start_lights.selected_36 = 3;
                    self.start_lights.t_green_68 = (t + 5.0) as f32;
                } else {
                    self.start_lights.selected_36 =
                        sl_blink(t, self.start_lights.t_red_60, 2, 9, 2);
                }
            }
            if self.start_lights.phase_72 == 1 {
                if t > f64::from(self.start_lights.t_red_60) {
                    self.start_lights.phase_72 = 2;
                    self.start_lights.t_red_60 = t as f32;
                    self.start_lights.selected_36 = 2;
                    self.start_lights.t_amber_64 = (t + 3.0) as f32;
                } else {
                    self.start_lights.selected_36 =
                        sl_blink(t, self.start_lights.t_wait_56, 0, 5, 1);
                }
            }
            if self.start_lights.phase_72 == 0 && t >= f64::from(self.start_lights.t_wait_56) {
                self.start_lights.phase_72 = 2;
                self.start_lights.t_wait_56 = t as f32;
                self.start_lights.t_red_60 = t as f32;
                self.start_lights.selected_36 = 0;
                self.start_lights.t_amber_64 = (t + 3.5) as f32;
            }
        }

        let sel = self.start_lights.selected_36;
        out.selected_switch = Some(sel);
        if sel == 2 {
            host.on_sound_event(VehicleSoundEvent::StartLightBeep);
        }
        if sel == -1 {
            self.select_start_light_switches(3, host);
            if self.start_lights.suspended_84 {
                host.on_queue_post_event(1);
                out.repost_event = true;
            }
            return out;
        }
        if sel == 3 {
            if !self.start_lights.go_fired_40 {
                self.start_lights.go_fired_40 = true;
                host.on_sound_event(VehicleSoundEvent::StartLightGo);
                if self.start_lights.hold_active_80 {
                    self.fire_start_lights_go(vehicles, cabs);
                    out.triggered_go = true;
                }
            }
            self.select_start_light_switches(3, host);
        } else {
            self.select_start_light_switches(sel, host);
        }
        host.on_queue_post_event(1);
        out.repost_event = true;
        out
    }

    fn fire_start_lights_go(&mut self, vehicles: &VehicleFleet, cabs: &mut CabFleet) {
        self.start_lights.hold_active_80 = false;
        if let Some(car_id) = self.validated_player_car(vehicles)
            && let Some(cab_id) = vehicles.get(car_id).and_then(|v| v.cab)
            && let Some(cab) = cabs.get_mut(cab_id)
        {
            cab.engine.b9984 = 2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::catalog::CarTypeRecord;
    use crate::fleet::{MoverKind, SpawnMoverParams};
    use crate::host::{SceneFxEvent, SceneKnockOverCmd, SceneQueryHit, SceneQueryKind};
    use crate::truck_world::TruckWorld;
    use crate::vehicle::{SpawnVehicleParams, VehicleKind};
    use openkor_ai::host::NullAiHost;
    use openkor_ai::ids::PlayerId;
    use openkor_ai::world::types::ModuleRecord;
    use openkor_math::DVec3;
    use openkor_road::{RoadEdgeGeom, RoadNodeGeom, RoadObjectGeom, RoadObjectShape, RoomGeom};

    struct TestVehicleHost {
        game_t: f64,
        frame_dt: f64,
        mv_t: f64,
        mv_dt: f64,
        rng: u32,
        actions: [i32; 64],
        dev_cheats: bool,
        has_3d_cab: bool,
        net_mode: i32,
        net_players: i32,
        centered: usize,
        sounds: Vec<VehicleSoundEvent>,
        switches: Vec<(HostNodeHandle, i32)>,
        cam_sets: usize,
        sway_frames: usize,
        rule_mat: Mat3x4,
        last_seat_mat: Mat3x4,
        fatals: Vec<String>,
    }

    impl Default for TestVehicleHost {
        fn default() -> Self {
            Self {
                game_t: 10.0,
                frame_dt: 0.05,
                mv_t: 10.0,
                mv_dt: 0.05,
                rng: 12345,
                actions: [0; 64],
                dev_cheats: false,
                has_3d_cab: false,
                net_mode: 0,
                net_players: 1,
                centered: 0,
                sounds: Vec::new(),
                switches: Vec::new(),
                cam_sets: 0,
                sway_frames: 0,
                rule_mat: Mat3x4::IDENTITY,
                last_seat_mat: Mat3x4::IDENTITY,
                fatals: Vec::new(),
            }
        }
    }

    impl SceneHost for TestVehicleHost {
        fn node_root(&mut self, node: HostNodeHandle) -> HostNodeHandle {
            node
        }
        fn node_parent(&mut self, _node: HostNodeHandle) -> HostNodeHandle {
            HostNodeHandle::NULL
        }
        fn node_name(&mut self, node: HostNodeHandle) -> Option<String> {
            (!node.is_null()).then(|| "room_test".to_owned())
        }
        fn query_room_transition(
            &mut self,
            room: HostNodeHandle,
            _from: Vec3,
            _to: Vec3,
        ) -> Option<HostNodeHandle> {
            Some(room)
        }
        fn lookup_room_with_flag(
            &mut self,
            room: HostNodeHandle,
            _from: Vec3,
            _to: Vec3,
        ) -> (Option<HostNodeHandle>, bool) {
            (Some(room), false)
        }
        fn node_get_local_matrix(&mut self, _node: HostNodeHandle) -> Mat3x4 {
            Mat3x4::IDENTITY
        }
        fn node_get_world_matrix(&mut self, _node: HostNodeHandle) -> Mat3x4 {
            Mat3x4::IDENTITY
        }
        fn node_apply_matrix(&mut self, _node: HostNodeHandle, _mat: Mat3x4, _checked: bool) {}
        fn switch_select(&mut self, node: HostNodeHandle, idx: i32, _checked: bool) {
            self.switches.push((node, idx));
        }
        fn query_scene(
            &mut self,
            kind: SceneQueryKind,
            _skip: Option<crate::ids::MoverId>,
            room: HostNodeHandle,
            from: Vec3,
            _to: Vec3,
            _radius: f32,
        ) -> Option<SceneQueryHit> {
            if matches!(
                kind,
                SceneQueryKind::CamAvoidNeighbor
                    | SceneQueryKind::CamAvoidPart2
                    | SceneQueryKind::CamAvoidPart1
                    | SceneQueryKind::CamAvoidRoom
            ) {
                return None;
            }
            Some(SceneQueryHit {
                point: Vec3::new(from.x, from.y, 0.0),
                normal: AXIS_Z,
                hit_node: room,
                raw_flags: 1,
                ..SceneQueryHit::default()
            })
        }
        fn game_time(&mut self) -> f64 {
            self.game_t
        }
        fn frame_time(&mut self) -> f64 {
            self.frame_dt
        }
        fn main_view_time(&mut self) -> f64 {
            self.mv_t
        }
        fn main_view_dt(&mut self) -> f64 {
            self.mv_dt
        }
        fn rng_i32(&mut self) -> i32 {
            self.rng = self.rng.wrapping_mul(214_013).wrapping_add(2_531_011);
            ((self.rng >> 16) & 0x7fff) as i32
        }
        fn gravity(&self) -> Vec3 {
            Vec3::new(0.0, 0.0, -9.8)
        }
        fn restitution(&self) -> f32 {
            0.5
        }
        fn camera_matrix(&self) -> Mat3x4 {
            Mat3x4::IDENTITY
        }
        fn is_net_guest(&self) -> bool {
            false
        }
        fn on_fx_event(&mut self, _event: SceneFxEvent) {}
        fn on_knock_over_node(&mut self, _cmd: SceneKnockOverCmd) {}
        fn on_fatal(&mut self, msg: &str) {
            self.fatals.push(msg.to_owned());
        }
    }

    impl VehicleHost for TestVehicleHost {
        fn net_game_mode(&self) -> i32 {
            self.net_mode
        }
        fn net_player_count(&self) -> i32 {
            self.net_players
        }
        fn has_3d_cab_view(&self) -> bool {
            self.has_3d_cab
        }
        fn cab_rule_mat(&self) -> Mat3x4 {
            self.rule_mat
        }
        fn dev_cheat_source_allowed(&self) -> bool {
            self.dev_cheats
        }
        fn action_state(&self, action_id: i32) -> i32 {
            usize::try_from(action_id)
                .ok()
                .and_then(|i| self.actions.get(i))
                .copied()
                .unwrap_or(0)
        }
        fn on_view_set_camera(&mut self, _room: HostNodeHandle, _mat: &Mat3x4) {
            self.cam_sets += 1;
        }
        fn on_cab_view_sway_frames(&mut self, _cam_mat: &Mat3x4, seat_mat: &Mat3x4) {
            self.sway_frames += 1;
            self.last_seat_mat = *seat_mat;
        }
        fn on_center_cursor(&mut self) {
            self.centered += 1;
        }
        fn on_sound_event(&mut self, event: VehicleSoundEvent) {
            self.sounds.push(event);
        }
    }

    fn seed_world_with_car(host: &mut TestVehicleHost) -> (TruckWorld, TruckCarId) {
        let mut tw = TruckWorld::new();
        let mut rec = CarTypeRecord {
            mass_96: 5000.0,
            inertia_412: [1.5, 2.5, 1.2],
            wheel_radius: 0.55,
            wheel_count_2144: 4,
            total_wheel_count_2148: 4,
            gear_count: 5,
            cg_offset_396: [0.0, 0.5, 2.1],
            cg_pitch_408: 0.1,
            bbox_size: [2.2, 6.0, 2.5],
            ..CarTypeRecord::default()
        };
        rec.gear_ratio[1] = -3.5;
        rec.gear_ratio[2] = 3.2;
        rec.gear_ratio[3] = 2.0;
        rec.gear_ratio[4] = 1.3;
        rec.gear_ratio[5] = 1.0;
        tw.core.catalog.types.records.push(rec);
        tw.core.catalog.types.type_groups[0] = 1;

        // Seed 1-edge road for `player_frame` checkpoint update.
        tw.ai.room_name_map.insert("room_test".to_owned(), 0);
        tw.ai.modules.push(ModuleRecord {
            name: "room_test".to_owned(),
            index: 0,
            total_len: 100.0,
        });
        tw.ai.road_net.rooms.push(RoomGeom {
            name: Some("room_test".to_owned()),
            module_name: Some("room_test".to_owned()),
            objects: vec![(0, 0)],
            edges: vec![0],
        });
        tw.ai.road_net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(0.0, 0.0, 0.0),
            room_id: 0,
            module_id: 0,
            room_name: Some("room_test".to_owned()),
            module_name: Some("room_test".to_owned()),
            edges_out: vec![0],
            ..Default::default()
        });
        tw.ai.road_net.nodes.push(RoadNodeGeom {
            pos: DVec3::new(0.0, 100.0, 0.0),
            room_id: 0,
            module_id: 0,
            room_name: Some("room_test".to_owned()),
            module_name: Some("room_test".to_owned()),
            edges_in: vec![0],
            ..Default::default()
        });
        let mut obj = RoadObjectGeom::new(
            0,
            0,
            RoadObjectShape::from_polyline(vec![
                DVec3::new(0.0, 0.0, 0.0),
                DVec3::new(0.0, 100.0, 0.0),
            ]),
        );
        obj.edge_id = 0;
        obj.width_range = [10.0, 10.0];
        let mut edge = RoadEdgeGeom {
            id: 0,
            from_node: 0,
            to_node: 1,
            length: 100.0,
            cumulative_length: 100.0,
            objects: vec![obj],
            ..Default::default()
        };
        edge.bounds.extend(DVec3::new(-20.0, -20.0, -20.0));
        edge.bounds.extend(DVec3::new(20.0, 120.0, 60.0));
        tw.ai.road_net.edges.push(edge);

        let init_mat = Mat3x4::translation(Vec3::new(0.0, 20.0, 0.5));
        let body = tw.core.fleet.spawn_body(
            &SpawnMoverParams {
                kind: MoverKind::VehicleBody,
                room: HostNodeHandle(1),
                host_node: HostNodeHandle(10),
                parent_mat: init_mat,
                ..SpawnMoverParams::default()
            },
            &mut tw.core.id_pool,
            host,
        );
        let cab = tw.core.cabs.spawn_cab(
            HostNodeHandle(1),
            init_mat,
            0,
            Mat3x4::IDENTITY,
            Some(body),
            &tw.core.catalog,
            &mut tw.core.histories,
            &tw.core.startup,
            host,
        );
        let car = tw.spawn_vehicle(SpawnVehicleParams {
            kind: VehicleKind::Standard,
            cab_dispatch: crate::vehicle::CabDispatchKind::PhysicsOnly,
            body,
            cab: Some(cab),
            car_type: 0,
            resource_id: 1001,
        });
        tw.core.vehicles.get_mut(car).unwrap().player = Some(PlayerId::new(1));
        (tw, car)
    }

    #[test]
    fn player_view_attach_detach_sway_controls_and_frame_parity() {
        let mut host = TestVehicleHost::default();
        let (mut tw, car) = seed_world_with_car(&mut host);

        assert!(tw.attach_player_vehicle(car, &mut host));
        assert_eq!(tw.core.player_view.player_car, Some(car));
        assert_eq!(tw.core.player_view.car_type_104, 0);
        // `Av_Sink(v=2.1, h = (mat692*eye).z - rest_height(-0.5) = 2.6)`:
        // lowers eye z by `(2.6 - 1.5) * 2/3 = 0.7333333` -> `1.3666667`.
        let origin = tw.core.player_view.camera_origin_604();
        let expected_z = (2.1_f64 - (2.6_f64 - 1.5_f64) * AV_SINK_SCALE) as f32;
        assert!(
            (origin[2] - expected_z).abs() < 1e-5,
            "origin={origin:?} expected_z={expected_z}"
        );
        assert_eq!(tw.core.player_view.camera_delta_556(), [0.0, 0.0, 0.0]);
        assert!(tw.core.player_view.hist_handles.iter().all(|&h| h != 0));

        // Combined pedal negative axis -> cubic brake (`-v^3`), signed `fv < 0.5` steering branch.
        let cab_id = tw.core.vehicles.get(car).unwrap().cab.unwrap();
        let ctl = PlayerControlInput {
            split_pedals: false,
            alt_gear_keys: false,
            gas_btn: 1,
            brake_btn: 0,
            pedal_boost: true,
            steer_axis: -0.4,
            gas_axis: -0.5,
            brake_axis: 0.0,
            key_hold: 1,
            key_up: 0,
            key_down: 0,
            active_count: 1,
        };
        let wo = tw.player_controls(&ctl, &mut host);
        assert!(wo > 0.0);
        {
            let cab = tw.core.cabs.get(cab_id).unwrap();
            assert_eq!(cab.engine.manual_gas_10004, 2);
            assert!(cab.engine.pedal_brake_10000 > 0.0);
            assert_eq!(cab.engine.manual_throttle_9996, 0.0);
            assert!(cab.engine.cruise_target_10012 < 0.0);
        }

        // Start-lights brake lock (`b9984 == 0`) forces `brake_key_10006 = 1`, `pedal_brake = 1.0`.
        tw.core.cabs.get_mut(cab_id).unwrap().engine.b9984 = 0;
        let _ = tw.player_controls(&ctl, &mut host);
        {
            let cab = tw.core.cabs.get(cab_id).unwrap();
            assert_eq!(cab.engine.brake_key_10006, 1);
            assert_eq!(cab.engine.pedal_brake_10000, 1.0);
        }

        // `player_frame` with 3D cab view exercises `step_cab_sway`, `step_cab_view_sway`,
        // road checkpoint sync, and spark burst, and forwards `cab_rule_mat()` into `seat_mat`.
        host.has_3d_cab = true;
        host.rule_mat = Mat3x4::from_array([
            1.0, 0.0, 0.0, 0.0, 0.809, 0.588, 0.0, -0.588, 0.809, 0.058, 1.5, -1.05,
        ]);
        host.actions[26] = 1; // look right
        tw.core.player_view.spark_last_time_468 = 9.9;
        let mut ai_host = NullAiHost::default();
        let pf = tw.player_frame(&mut ai_host, &mut host);
        assert!(pf.had_player_car);
        assert!(host.cam_sets >= 1);
        assert!(host.sway_frames >= 1);
        assert!((host.last_seat_mat.m[9] - 0.058).abs() < 1e-5);
        assert!((host.last_seat_mat.m[10] - 1.5).abs() < 1e-5);
        assert!((host.last_seat_mat.m[11] + 1.05).abs() < 1e-5);
        assert_eq!(tw.core.player_view.room_name_228, "room_test");
        assert!(tw.sparks.active_count() > 0);

        // Toggle to outside camera and verify detach clears bitmask.
        host.actions[26] = 0;
        host.actions[20] = 1;
        let _ = tw.player_frame(&mut ai_host, &mut host);
        assert_eq!(tw.core.player_view.camera_mode_1400, 1);

        tw.detach_player_vehicle();
        assert_eq!(tw.core.player_view.player_car, None);
        assert_eq!(tw.core.vehicles.get(car).unwrap().sync_flags_20900 & 52, 0);
        assert!(host.fatals.is_empty());
    }

    #[test]
    fn start_lights_state_machine_and_game_input_cheats_match_retail() {
        let mut host = TestVehicleHost::default();
        let (mut tw, car) = seed_world_with_car(&mut host);
        let cab_id = tw.core.vehicles.get(car).unwrap().cab.unwrap();
        tw.attach_player_vehicle(car, &mut host);

        tw.core.player_view.flags_1404 |= 1;
        tw.core.player_view.start_lights.enabled_32 = true;
        tw.core.player_view.start_lights.hold_active_80 = true;
        tw.core.player_view.start_lights.switches_44 = [
            HostNodeHandle(101),
            HostNodeHandle(102),
            HostNodeHandle(103),
        ];
        tw.core.cabs.get_mut(cab_id).unwrap().engine.b9984 = 0;
        tw.core.player_view.start_lights_restart(&mut host);
        assert_eq!(tw.core.player_view.start_lights.phase_72, 0);

        let mut ai_host = NullAiHost::default();
        // Phase 0 -> skips directly to phase 2 when `t >= t_wait_56` (12.0).
        host.game_t = 12.1;
        let s1 = tw.start_lights_update(&mut ai_host, &mut host);
        assert_eq!(tw.core.player_view.start_lights.phase_72, 2);
        assert!(!s1.triggered_go);

        // Phase 2 -> phase 3 (green) when `t > t_amber_64` (15.6) -> fires `Sl_Go` once.
        host.game_t = 16.0;
        let s2 = tw.start_lights_update(&mut ai_host, &mut host);
        assert_eq!(tw.core.player_view.start_lights.phase_72, 3);
        assert!(s2.triggered_go);
        assert_eq!(tw.core.cabs.get(cab_id).unwrap().engine.b9984, 2);
        assert!(host.sounds.contains(&VehicleSoundEvent::StartLightGo));

        // Phase 3 -> phase 4 (done) when `t > t_green_68` (21.0).
        host.game_t = 22.0;
        let s3 = tw.start_lights_update(&mut ai_host, &mut host);
        assert_eq!(tw.core.player_view.start_lights.phase_72, 4);
        assert_eq!(s3.selected_switch, Some(-1));
        assert!(!s3.repost_event);

        // `GameInputState`: cheat matching + dev cheat gate + mouse axis mapping.
        let mut inp = GameInputState::default();
        for &b in b"slrepair" {
            let fired = inp.process_event(GameInputEvent::KeyDown { key: b }, &mut host);
            if b == b'r' && inp.cheat_triggered[1] {
                assert_eq!(fired, Some(1));
            }
        }
        assert!(inp.cheat_triggered[1]);

        // Cheat index 5 (`SLTURBINE`) is blocked when `dev_cheats == false`, allowed when `true`.
        for &b in b"SLTURBINE" {
            let _ = inp.process_event(GameInputEvent::KeyDown { key: b }, &mut host);
        }
        assert!(!inp.cheat_triggered[5]);
        host.dev_cheats = true;
        for &b in b"SLTURBINE" {
            let _ = inp.process_event(GameInputEvent::KeyDown { key: b }, &mut host);
        }
        assert!(inp.cheat_triggered[5]);

        let _ = inp.process_event(GameInputEvent::MouseMove { x: 800, y: 0 }, &mut host);
        assert_eq!(inp.mouse_x, 1.0);
        assert_eq!(inp.mouse_y, -1.0);
    }

    #[test]
    fn regression_player_view_gearbox_camera_sp_lock_cursor_and_cheats() {
        let mut host = TestVehicleHost::default();
        let (mut tw, car) = seed_world_with_car(&mut host);
        let cab_id = tw.core.vehicles.get(car).unwrap().cab.unwrap();

        // 1. Single-player (`net_game_mode == 0`) NEVER locks `b9984` even with start-lights hold.
        tw.core.player_view.flags_1404 |= 1;
        tw.core.player_view.start_lights.hold_active_80 = true;
        host.net_mode = 0;
        assert!(tw.attach_player_vehicle(car, &mut host));
        assert_eq!(tw.core.cabs.get(cab_id).unwrap().engine.b9984, 2);

        // Net mode 1 with start-lights hold locks `b9984 == 0`; net mode 2 always locks `b9984 == 0`.
        host.net_mode = 1;
        assert!(tw.attach_player_vehicle(car, &mut host));
        assert_eq!(tw.core.cabs.get(cab_id).unwrap().engine.b9984, 0);
        tw.core.player_view.start_lights.hold_active_80 = false;
        host.net_mode = 2;
        assert!(tw.attach_player_vehicle(car, &mut host));
        assert_eq!(tw.core.cabs.get(cab_id).unwrap().engine.b9984, 0);
        host.net_mode = 0;
        assert!(tw.attach_player_vehicle(car, &mut host));

        // 2. `Av_Sink` caps drop at `1.0` when `h >= 3.0`.
        tw.core.vehicles.get_mut(car).unwrap().rest_height_21048 = -2.0; // h = 2.1 - (-2.0) = 4.1 >= 3.0
        assert!(tw.attach_player_vehicle(car, &mut host));
        assert!((tw.core.player_view.camera_origin_604()[2] - 1.1).abs() < 1e-5);

        // 3. `player_controls` auto & manual gearbox priority truth table (`vehicle.cpp:11432-11498`).
        let base_ctl = PlayerControlInput {
            active_count: 1,
            ..PlayerControlInput::default()
        };
        tw.core
            .cabs
            .get_mut(cab_id)
            .unwrap()
            .drivetrain
            .auto_gearbox_7188 = 1;
        // Auto: up && dn -> 21.
        host.actions[5] = 1;
        host.actions[6] = 1;
        let _ = tw.player_controls(&base_ctl, &mut host);
        assert_eq!(tw.core.cabs.get(cab_id).unwrap().engine.gear_req_10054, 21);
        // Auto: up beats neutral -> 100.
        host.actions[6] = 0;
        host.actions[17] = 1;
        let _ = tw.player_controls(&base_ctl, &mut host);
        assert_eq!(tw.core.cabs.get(cab_id).unwrap().engine.gear_req_10054, 100);
        // Auto: idle with alt_gear_keys -> 21, without -> 0.
        host.actions[5] = 0;
        host.actions[17] = 0;
        let _ = tw.player_controls(
            &PlayerControlInput {
                alt_gear_keys: true,
                ..base_ctl
            },
            &mut host,
        );
        assert_eq!(tw.core.cabs.get(cab_id).unwrap().engine.gear_req_10054, 21);
        let _ = tw.player_controls(&base_ctl, &mut host);
        assert_eq!(tw.core.cabs.get(cab_id).unwrap().engine.gear_req_10054, 0);

        // Manual: up == 1 NOT overwritten by direct gear `8 + 0`, direct gear runs in `else` up to `saved_gear_max_15324 - 1`.
        {
            let cab = tw.core.cabs.get_mut(cab_id).unwrap();
            cab.drivetrain.auto_gearbox_7188 = 0;
            cab.snap.saved_gear_max_15324 = 5;
        }
        host.actions[5] = 1;
        host.actions[8] = 1;
        let _ = tw.player_controls(&base_ctl, &mut host);
        assert_eq!(tw.core.cabs.get(cab_id).unwrap().engine.gear_req_10054, 1);
        host.actions[5] = 2;
        let _ = tw.player_controls(&base_ctl, &mut host);
        assert_eq!(tw.core.cabs.get(cab_id).unwrap().engine.gear_req_10054, 22);
        host.actions[5] = 0;
        host.actions[8] = 1; // direct gear 0 -> 22
        let _ = tw.player_controls(&base_ctl, &mut host);
        assert_eq!(tw.core.cabs.get(cab_id).unwrap().engine.gear_req_10054, 22);
        host.actions[8] = 0;

        // 4. `player_frame` cab camera row-vector order: `body_pos + R_body * eye_local`,
        //    and cursor is NOT centered when no look/camera-toggle key is pressed.
        let body_id = tw.core.vehicles.get(car).unwrap().body;
        let rotated_body = Mat3x4::rotation_z(std::f32::consts::FRAC_PI_2)
            * Mat3x4::translation(Vec3::new(100.0, 200.0, 10.0));
        tw.core
            .fleet
            .set_frame(body_id, HostNodeHandle(1), &rotated_body);
        if let Some(b) = tw.core.fleet.get_mut(body_id) {
            b.item.host_node = HostNodeHandle::NULL;
            b.item.mat692 = Mat3x4::IDENTITY;
        }
        tw.core.player_view.flags_1404 &= !0x100; // disable lean filter to test exact eye placement
        let center_before = host.centered;
        let mut ai_host = NullAiHost::default();
        let pf = tw.player_frame(&mut ai_host, &mut host);
        assert_eq!(
            host.centered, center_before,
            "cab frame without look/toggle must not recenter mouse cursor"
        );
        // Eye is at `(0, 0.5, 1.1)` in body space; with +90 deg Z rotation, `(0, 0.5, 1.1)` maps near `(-0.5, 0, 1.1)` + `(100, 200, 10)`.
        assert!(
            (pf.camera_mat.m[9] - 100.0).abs() < 2.0,
            "cam.x={}",
            pf.camera_mat.m[9]
        );
        assert!(
            (pf.camera_mat.m[10] - 200.0).abs() < 2.0,
            "cam.y={}",
            pf.camera_mat.m[10]
        );

        // Instant look reversal (`-2 -> 0` on right press) and immediate release (`1 -> 0`).
        tw.core.player_view.look_dir_1396 = -2;
        host.actions[26] = 1;
        let _ = tw.player_frame(&mut ai_host, &mut host);
        assert_eq!(tw.core.player_view.look_dir_1396, 0);
        assert_eq!(host.centered, center_before + 1);
        host.actions[26] = 0;

        // 5. `StartLightsState` does NOT fire `Sl_Go` if `hold_active_80 == false`,
        //    and `GameInputState` supports per-slot reverse matching, no re-trigger, and MP right-click guard.
        tw.core.player_view.start_lights.enabled_32 = true;
        tw.core.player_view.start_lights.hold_active_80 = false;
        tw.core.player_view.start_lights.go_fired_40 = false;
        tw.core.player_view.start_lights.phase_72 = 2;
        tw.core.player_view.start_lights.t_amber_64 = 1.0;
        tw.core.cabs.get_mut(cab_id).unwrap().engine.b9984 = 0;
        host.game_t = 5.0;
        let sl = tw.start_lights_update(&mut ai_host, &mut host);
        assert!(!sl.triggered_go);
        assert_eq!(tw.core.cabs.get(cab_id).unwrap().engine.b9984, 0);

        let mut inp = GameInputState::default();
        inp.cheat_forward_match[1] = false; // reverse match `RIAPERLS`
        let mut fired_count = 0;
        for &b in b"RIAPERLS" {
            if inp.process_event(GameInputEvent::KeyDown { key: b }, &mut host) == Some(1) {
                fired_count += 1;
            }
        }
        assert_eq!(fired_count, 1);
        // Repeating the same code does not re-trigger.
        for &b in b"RIAPERLS" {
            assert_eq!(
                inp.process_event(GameInputEvent::KeyDown { key: b }, &mut host),
                None
            );
        }
        // RightButton does not recenter when `net_player_count() > 1`.
        host.net_players = 2;
        let cc = host.centered;
        let _ = inp.process_event(GameInputEvent::RightButton { down: true }, &mut host);
        assert_eq!(host.centered, cc);
    }

    #[test]
    fn cutover2_review_chase_reset_exterior_sway_zero_and_single_cam_set() {
        let mut host = TestVehicleHost::default();
        let (mut tw, car) = seed_world_with_car(&mut host);
        assert!(tw.attach_player_vehicle(car, &mut host));
        let mut ai_host = NullAiHost::default();

        // Interior frame emits exactly one `on_view_set_camera`.
        host.cam_sets = 0;
        let _ = tw.player_frame(&mut ai_host, &mut host);
        assert_eq!(host.cam_sets, 1);

        // Seed non-zero sway history in slots 3 & 4, then toggle to exterior chase camera.
        let h3 = tw.core.player_view.hist_handles[3];
        let h4 = tw.core.player_view.hist_handles[4];
        tw.core
            .histories
            .record(h3, host.mv_t, 2.5_f32.to_bits(), "test", || {
                (host.mv_dt, host.game_t)
            })
            .unwrap();
        tw.core
            .histories
            .record(h4, host.mv_t, (-1.5_f32).to_bits(), "test", || {
                (host.mv_dt, host.game_t)
            })
            .unwrap();

        host.cam_sets = 0;
        host.has_3d_cab = true;
        host.actions[20] = 1; // toggle exterior camera
        let pf_ext = tw.player_frame(&mut ai_host, &mut host);
        assert_eq!(tw.core.player_view.camera_mode_1400, 1);
        assert!((tw.core.player_view.chase_camera.distance - 11.5).abs() < 1e-9);
        assert!(!tw.core.player_view.chase_camera.reset_flag);
        assert_eq!(host.cam_sets, 1);
        let car_y = tw
            .core
            .player_view
            .player_car
            .and_then(|c| tw.core.vehicles.get(c))
            .and_then(|v| tw.core.fleet.get(v.body))
            .map_or(0.0, |b| b.item.mat500.m[10]);
        assert!(pf_ext.camera_mat.m[10] < car_y - 5.0);
        host.actions[20] = 0;

        // Exterior frame zeroes view sway history slots 3 & 4 (`view_sway_hist`).
        host.mv_t += 1.0;
        host.game_t += 1.0;
        let _ = tw.player_frame(&mut ai_host, &mut host);
        assert_eq!(host.cam_sets, 2);
        assert!(tw.core.histories.filter_value(h3, host.mv_t).abs() < 1e-4);
        assert!(tw.core.histories.filter_value(h4, host.mv_t).abs() < 1e-4);

        // Pre-frame TV override skips chase stepping, arms `reset_flag`, and emits TV pose.
        let tv_mat = Mat3x4::translation(Vec3::new(50.0, 60.0, 7.0));
        tw.core
            .player_view
            .set_tv_override(Some((HostNodeHandle(777), tv_mat)));
        let pf_tv = tw.player_frame(&mut ai_host, &mut host);
        assert_eq!(pf_tv.camera_room, HostNodeHandle(777));
        assert_eq!(pf_tv.camera_mat, tv_mat);
        assert!(tw.core.player_view.chase_camera.reset_flag);
        assert!(tw.core.player_view.tv_override.is_none());
    }

    #[test]
    fn ask_near_scene_handles_neighbor_skip_phase_skip_and_portal_cross() {
        struct ProbeHost {
            base: TestVehicleHost,
            log: Vec<(SceneQueryKind, Option<MoverId>, HostNodeHandle)>,
            portal_room: HostNodeHandle,
            hit_part2_in_portal: bool,
        }
        impl SceneHost for ProbeHost {
            fn node_root(&mut self, n: HostNodeHandle) -> HostNodeHandle {
                self.base.node_root(n)
            }
            fn node_parent(&mut self, n: HostNodeHandle) -> HostNodeHandle {
                self.base.node_parent(n)
            }
            fn node_name(&mut self, n: HostNodeHandle) -> Option<String> {
                self.base.node_name(n)
            }
            fn query_room_transition(
                &mut self,
                r: HostNodeHandle,
                f: Vec3,
                t: Vec3,
            ) -> Option<HostNodeHandle> {
                self.base.query_room_transition(r, f, t)
            }
            fn lookup_room_with_flag(
                &mut self,
                r: HostNodeHandle,
                f: Vec3,
                t: Vec3,
            ) -> (Option<HostNodeHandle>, bool) {
                self.base.lookup_room_with_flag(r, f, t)
            }
            fn node_get_local_matrix(&mut self, n: HostNodeHandle) -> Mat3x4 {
                self.base.node_get_local_matrix(n)
            }
            fn node_get_world_matrix(&mut self, n: HostNodeHandle) -> Mat3x4 {
                self.base.node_get_world_matrix(n)
            }
            fn node_apply_matrix(&mut self, n: HostNodeHandle, m: Mat3x4, c: bool) {
                self.base.node_apply_matrix(n, m, c);
            }
            fn switch_select(&mut self, n: HostNodeHandle, i: i32, c: bool) {
                self.base.switch_select(n, i, c);
            }
            fn game_time(&mut self) -> f64 {
                self.base.game_time()
            }
            fn frame_time(&mut self) -> f64 {
                self.base.frame_time()
            }
            fn main_view_time(&mut self) -> f64 {
                self.base.main_view_time()
            }
            fn main_view_dt(&mut self) -> f64 {
                self.base.main_view_dt()
            }
            fn rng_i32(&mut self) -> i32 {
                self.base.rng_i32()
            }
            fn gravity(&self) -> Vec3 {
                self.base.gravity()
            }
            fn restitution(&self) -> f32 {
                self.base.restitution()
            }
            fn camera_matrix(&self) -> Mat3x4 {
                self.base.camera_matrix()
            }
            fn is_net_guest(&self) -> bool {
                self.base.is_net_guest()
            }
            fn on_fx_event(&mut self, e: SceneFxEvent) {
                self.base.on_fx_event(e);
            }
            fn on_knock_over_node(&mut self, c: SceneKnockOverCmd) {
                self.base.on_knock_over_node(c);
            }
            fn on_fatal(&mut self, m: &str) {
                self.base.on_fatal(m);
            }
            fn query_scene(
                &mut self,
                kind: SceneQueryKind,
                skip: Option<MoverId>,
                room: HostNodeHandle,
                _from: Vec3,
                _to: Vec3,
                _radius: f32,
            ) -> Option<SceneQueryHit> {
                self.log.push((kind, skip, room));
                match kind {
                    SceneQueryKind::CamAvoidRoom if room == HostNodeHandle(10) => {
                        Some(SceneQueryHit {
                            raw_flags: 2,
                            hit_node: self.portal_room,
                            ..SceneQueryHit::default()
                        })
                    }
                    SceneQueryKind::CamAvoidPart2
                        if self.hit_part2_in_portal && room == self.portal_room =>
                    {
                        Some(SceneQueryHit {
                            raw_flags: 1,
                            point: Vec3::new(3.0, 4.0, 5.0),
                            normal: Vec3::new(0.0, 1.0, 0.0),
                            ..SceneQueryHit::default()
                        })
                    }
                    _ => None,
                }
            }
        }

        let mut tw = crate::truck_world::TruckWorld::new();
        let mut host = ProbeHost {
            base: TestVehicleHost::default(),
            log: Vec::new(),
            portal_room: HostNodeHandle(20),
            hit_part2_in_portal: true,
        };
        let p_tr = crate::fleet::SpawnMoverParams {
            host_node: HostNodeHandle(501),
            ..crate::fleet::SpawnMoverParams::default()
        };
        let trailer = tw.core.spawn_mover(&p_tr, &mut host);
        let p_nb = crate::fleet::SpawnMoverParams {
            host_node: HostNodeHandle(502),
            ..crate::fleet::SpawnMoverParams::default()
        };
        let neighbor = tw.core.spawn_mover(&p_nb, &mut host);
        host.log.clear();

        // Slot 0 = trailer (must be skipped), slot 1 = neighbor (must be probed), slot 2 = None (stops loop).
        let slots = [Some(trailer), Some(neighbor), None, None, None, None];

        // Phase 1 (`use_skip_in_room = false`): `room_skip` is `None`, portal cross triggers Part2 in room 20.
        let r1 = PlayerViewState::ask_near_scene(
            &tw.core.fleet,
            &slots,
            Some(trailer),
            HostNodeHandle(10),
            Vec3::ZERO,
            Vec3::new(0.0, -5.0, 0.0),
            0.3,
            false,
            &mut host,
        );
        assert_eq!(r1.flags, 3, "portal flag 2 OR'd with follow-up hit flag 1");
        assert_eq!(r1.hit_room, HostNodeHandle(20));
        assert_eq!(r1.hit_point, Vec3::new(3.0, 4.0, 5.0));
        assert_eq!(
            host.log,
            vec![
                (SceneQueryKind::CamAvoidNeighbor, None, HostNodeHandle(502)),
                (SceneQueryKind::CamAvoidPart2, None, HostNodeHandle(10)),
                (SceneQueryKind::CamAvoidPart1, None, HostNodeHandle(10)),
                (SceneQueryKind::CamAvoidRoom, None, HostNodeHandle(10)),
                (SceneQueryKind::CamAvoidPart2, None, HostNodeHandle(20)),
            ]
        );

        // Phase 2 (`use_skip_in_room = true`): `room_skip` passes `Some(trailer)` into room probes.
        host.log.clear();
        host.hit_part2_in_portal = false;
        let r2 = PlayerViewState::ask_near_scene(
            &tw.core.fleet,
            &slots,
            Some(trailer),
            HostNodeHandle(10),
            Vec3::ZERO,
            Vec3::new(0.0, -5.0, 0.0),
            0.3,
            true,
            &mut host,
        );
        assert_eq!(
            r2.flags, 2,
            "portal cross without follow-up hit preserves flag 2"
        );
        assert_eq!(r2.hit_room, HostNodeHandle(20));
        assert!(host.log.iter().all(|&(_, sk, _)| sk == Some(trailer)));
        assert_eq!(
            host.log.last().copied(),
            Some((
                SceneQueryKind::CamAvoidPart1,
                Some(trailer),
                HostNodeHandle(20)
            ))
        );
    }

    #[test]
    fn tractor_with_hitched_semitrailer_enables_trailer_chase_zoom_without_net_flag() {
        let mut host = TestVehicleHost::default();
        let (mut tw, tractor) = seed_world_with_car(&mut host);
        tw.core.vehicles.get_mut(tractor).unwrap().kind = VehicleKind::Tractor;
        let tr_body = tw.core.fleet.spawn_body(
            &SpawnMoverParams {
                kind: MoverKind::VehicleBody,
                room: HostNodeHandle(1),
                host_node: HostNodeHandle(11),
                parent_mat: Mat3x4::translation(Vec3::new(0.0, 10.0, 0.5)),
                ..SpawnMoverParams::default()
            },
            &mut tw.core.id_pool,
            &mut host,
        );
        let tr_car = tw.spawn_vehicle(SpawnVehicleParams {
            kind: VehicleKind::Trailer,
            cab_dispatch: crate::vehicle::CabDispatchKind::PhysicsOnly,
            body: tr_body,
            cab: None,
            car_type: 0,
            resource_id: 101_001,
        });

        let (_, _, _, skip_no_tr, zoom_no_tr, _, _, _) = tw
            .core
            .player_view
            .chase_car_context(
                tractor,
                &tw.core.vehicles,
                &tw.core.fleet,
                &tw.core.catalog,
                &mut host,
            )
            .expect("unhitched tractor context");
        assert!(skip_no_tr.is_none());
        assert!(!zoom_no_tr);

        tw.core.vehicles.get_mut(tractor).unwrap().hitch_partner = Some(tr_car);
        tw.core.vehicles.get_mut(tractor).unwrap().flag_21028 = 0;
        let (_, _, _, skip_hitched, zoom_hitched, _, _, _) = tw
            .core
            .player_view
            .chase_car_context(
                tractor,
                &tw.core.vehicles,
                &tw.core.fleet,
                &tw.core.catalog,
                &mut host,
            )
            .expect("hitched tractor context");
        assert!(skip_hitched.is_some());
        assert!(
            zoom_hitched,
            "DEV-007: hitched player tractor must enable 18..25 m trailer chase zoom even with flag_21028 == 0"
        );
    }
}
