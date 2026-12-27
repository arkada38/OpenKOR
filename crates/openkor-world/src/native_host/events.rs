use crate::host::HostNodeHandle;
use openkor_math::{Mat3x4, Vec3};
use std::collections::VecDeque;

/// Presentation-only per-frame player world trigger kind (`Game_PlayerMessage`, `helicopter.cpp:4790-5255`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiTriggerKind {
    /// Gas station bay (`ev.a == 14 || ev.a == 21`).
    GasStation,
    /// Service station bay (`ev.a == 15`).
    ServiceStation,
    /// Warehouse / cargo base loading or unloading bay (`ev.a == 17`, `sub = town*100 + bay`).
    WarehouseBay,
    /// Town orders board (`ev.a == 19`, `sub = town_sort_key`).
    TownBoard,
    /// Roadside cargo present (`ev.a == 20`, `sub = present_id`).
    CargoPresent,
    /// Roadside trailer present (`ev.a == 25`, `sub = present_id`).
    TrailerPresent,
}

/// Active player trigger zone captured during `step_frame` (cleared every frame, zero sim side effects).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UiActiveTrigger {
    pub kind: UiTriggerKind,
    pub sub: i32,
}

/// Presentation-only retail `CopterNotice` card event (`Notice_Draw` kinds `5` & `10`).
#[derive(Debug, Clone, PartialEq)]
pub enum UiNoticeCardEvent {
    /// Kind `5` — Delivery receipt (`m16\mess4.msk`) or License award (`m16\mess1/2.msk`).
    DeliveryOrLicense {
        /// `0` = cargo delivery (`mess4.msk`), `1` = first license (`mess1.msk`), `>= 2` = license (`mess2.msk`).
        kind_arg: i32,
        /// Delivery integrity `%` (`kind_arg == 0`) or `count + delay_secs * 100` (`kind_arg > 0`).
        arg_b: i32,
        gross_pay: i32,
        penalty: i32,
        has_license_flag: bool,
    },
    /// Kind `10` — Police fine / road event card (`m16\mess%d.msk`).
    EventBanner {
        event_id: i32,
        value: i32,
        message: String,
        fine_limit: i32,
        fine_speed: i32,
    },
    /// Ring-race HUD notices (`Notice_Show` kinds `3` = lap progress, `6` = wrong way, `7` = checkpoint).
    RaceNotice {
        kind: i32,
        lap: i32,
        total_laps: i32,
    },
}

/// Retail `ShellViewerScreen` end-of-game mode (`Shell_SetMode`, `game_shell.cpp:5569-5633`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiEndGameKind {
    /// Mode `0` — Truck wrecked or drowned (`m_16\BackLoose2.txr`).
    Wrecked,
    /// Mode `1` — AI competitor won (`m_16\BackLoose1.txr`).
    AiWin,
    /// Mode `2` — Player won / King of the Road (`m_16\BackWin.txr`).
    PlayerWin,
    /// Mode `5` — Player bankrupted (`m_16\BackLoose5.txr`).
    Bankrupt,
}

/// Presentation-only gunfire event emitted by `handle_bullet_fly` (zero sim/PRNG impact).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BulletVisualEvent {
    pub from: Vec3,
    pub to: Vec3,
    pub hit_point: Option<Vec3>,
    pub hit_car: bool,
    pub scrape_vel: Vec3,
}

/// Presentation-only road mine detonation event (`Mine_ExplodeVisual` -> `mineExplose` + `mineSound`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MineExplosionVisualEvent {
    pub pos: Vec3,
}

/// Presentation-only tire skidmark sample (`Trail_Follow` -> `trace0` / `trace1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrailFollowVisualEvent {
    pub wheel_idx: usize,
    pub width: f32,
    pub trail_kind: i32,
    pub point: Vec3,
    pub normal: Vec3,
    pub game_time: f64,
}

/// Presentation-only scenery/vehicle break debris burst (`Fx_DebrisBurst`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DebrisBurstVisualEvent {
    pub pos: Vec3,
    pub normal: Vec3,
    pub vel: Vec3,
    pub size: f32,
    pub count: i32,
    pub speed: f32,
    pub kind: i32,
}

/// Presentation-only ice/sand/dirt wheel spray fountain (`Gauge_Create`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WheelSprayVisualEvent {
    pub pos: Vec3,
    pub dir: Vec3,
    pub span: f32,
    pub alt: bool,
}

/// Presentation-only wall/body scrape sparks (`Fx_Skid1`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SkidFxVisualEvent {
    pub point: Vec3,
    pub vel: Vec3,
}

/// Presentation-only wet/crash burst vapor puff (`Fx_CrashBurstDirect`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CrashBurstVisualEvent {
    pub point: Vec3,
    pub vel: Vec3,
    pub dir: Vec3,
    pub flags: i32,
    pub size: f32,
}

/// Presentation-only AI traffic bump horn (`play_vehicle_bump_sound`, `ai_driver.rs:1445`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiBumpHornEvent {
    pub horn_kind: i32,
    pub rel_pos: Vec3,
}

/// Presentation-only gas-station fuel pump detonation (`BlowProcessBenzo` -> `mnBlow3` +
/// `blowgazstation2Sound`/`blowgazstation3Sound`, `src/truck/effects.cpp:5080-5751`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GasPumpExplosionVisualEvent {
    pub pos: Vec3,
    pub up: Vec3,
    /// `2` -> `"blowgazstation2Sound"`, `3` -> `"blowgazstation3Sound"`.
    pub sound_variant: u8,
}

/// Presentation-only lingering gas-station flame column (`mnFire` / `Fire_Construct`,
/// `src/truck/effects.cpp:5377-5419`) spawned 2.0 s after each pump detonation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GasPumpFireColumnVisualEvent {
    pub pos: Vec3,
    pub up: Vec3,
    pub duration: f32,
    pub with_sparks: bool,
}

/// Retail `BlowProcessBenzo` (`src/truck/effects.cpp:5080-5751`) + `BenzoNotify`
/// (`effects.cpp:2005-2031`) per-pump chain-reaction state machine for a gas station (`row == 4`).
#[derive(Debug, Clone, Copy)]
pub(super) struct GasStationPumpStage {
    pub(super) pump_id: i32,
    pub(super) detonate_time: f32,
    pub(super) detonated: bool,
    pub(super) mark_burning_ticks: Option<u8>,
    pub(super) fire_spawned: bool,
    pub(super) notify_remaining: Option<f32>,
}

#[derive(Debug, Clone)]
pub(super) struct GasStationExplosionProcess {
    pub(super) res_id: i32,
    pub(super) station_mat: Mat3x4,
    pub(super) elapsed: f32,
    pub(super) pumps: [GasStationPumpStage; 3],
}

/// Deterministic initial seed for presentation-only gas-station FX timing/variant PRNG.
pub(super) const INITIAL_FX_RNG_STATE: u32 = 0x5A17_9311;

/// Presentation-only light-hit impulse on a standing `$$TreeGenerator1` tree (`Sign_Swing`,
/// `|impulse| / radius <= 15_000`) for damped spring crown sway in `LiveWorldRenderer`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeSwingVisualEvent {
    pub tree_node: openkor_scene::NodeId,
    pub impulse_xy: [f32; 2],
    pub radius: f32,
}

/// Presentation-only mid-game retail `.bne` cutscene trigger recorded on [`UiWorldEvents`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiMovieKind {
    /// Police arrest (`trp.bne`).
    Arrest,
    /// Mafia seizes player cargo (`trml.bne`, banner `21`).
    MafiaCargo,
    /// Mafia deducts money tribute (`trmm.bne`, banner `20`).
    MafiaMoney,
    /// Singleplayer race/license win (`trw.bne`).
    RaceWin,
}

/// Presentation-only achievement signal buffered by [`super::NativeHostEnv`] for `openkor-app` (`DEV-054`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WorldAchievementSignal {
    /// Forwarded from `AiWorld` via `AiHost::on_achievement_signal` (with `RaceWon` gated on SP).
    Ai(openkor_ai::AiAchievementSignal),
    /// Initial ignition (`state_10176: 0 -> 1`) of a fuel-tanker vehicle (`fuel_flag == 3`).
    TankerIgnited { car_id: crate::ids::TruckCarId },
}

/// Presentation-only UI world event queues on [`super::NativeHostEnv`] (strictly read-only to simulation).
#[derive(Debug, Clone, Default)]
pub struct UiWorldEvents {
    pub active_triggers: Vec<UiActiveTrigger>,
    pub pending_notices: Vec<UiNoticeCardEvent>,
    pub pending_radio_cmds: Vec<i32>,
    pub pending_movies: VecDeque<UiMovieKind>,
    pub pending_end_game: Option<UiEndGameKind>,
    pub pending_bullets: Vec<BulletVisualEvent>,
    pub pending_mine_explosions: Vec<MineExplosionVisualEvent>,
    pub pending_gas_pump_explosions: VecDeque<GasPumpExplosionVisualEvent>,
    pub pending_gas_pump_fires: VecDeque<GasPumpFireColumnVisualEvent>,
    pub pending_trails: VecDeque<TrailFollowVisualEvent>,
    pub pending_debris: VecDeque<DebrisBurstVisualEvent>,
    pub pending_wheel_sprays: VecDeque<WheelSprayVisualEvent>,
    pub pending_skid_fx: VecDeque<SkidFxVisualEvent>,
    pub pending_crash_bursts: VecDeque<CrashBurstVisualEvent>,
    pub pending_ai_horns: VecDeque<AiBumpHornEvent>,
    pub pending_tree_swings: VecDeque<TreeSwingVisualEvent>,
    pub pending_achievement_signals: VecDeque<WorldAchievementSignal>,
    pub map_reveal: bool,
    pub map_roads_dirty: bool,
}

impl UiWorldEvents {
    /// Bounds `pending_movies` so headless runs (which never drain visual queues) stay O(1) RAM.
    pub fn push_movie(&mut self, kind: UiMovieKind) {
        const MAX_PENDING_MOVIES: usize = 8;
        if self.pending_movies.len() >= MAX_PENDING_MOVIES {
            self.pending_movies.pop_front();
        }
        self.pending_movies.push_back(kind);
    }

    /// Bounds `pending_achievement_signals` so headless runs (which never drain it) stay O(1) RAM.
    pub fn push_achievement_signal(&mut self, signal: WorldAchievementSignal) {
        const MAX_PENDING_ACHIEVEMENT_SIGNALS: usize = 256;
        if self.pending_achievement_signals.len() >= MAX_PENDING_ACHIEVEMENT_SIGNALS {
            self.pending_achievement_signals.pop_front();
        }
        self.pending_achievement_signals.push_back(signal);
    }

    /// Bounds `pending_bullets` so headless runs (which never drain visual queues) stay O(1) RAM.
    pub fn push_bullet(&mut self, ev: BulletVisualEvent) {
        const MAX_PENDING_BULLETS: usize = 128;
        if self.pending_bullets.len() >= MAX_PENDING_BULLETS {
            self.pending_bullets.remove(0);
        }
        self.pending_bullets.push(ev);
    }

    /// Bounds `pending_mine_explosions` so headless runs stay O(1) RAM.
    pub fn push_mine_explosion(&mut self, ev: MineExplosionVisualEvent) {
        const MAX_PENDING_MINE_EXPLOSIONS: usize = 32;
        if self.pending_mine_explosions.len() >= MAX_PENDING_MINE_EXPLOSIONS {
            self.pending_mine_explosions.remove(0);
        }
        self.pending_mine_explosions.push(ev);
    }

    pub fn push_trail(&mut self, ev: TrailFollowVisualEvent) {
        const MAX_PENDING_TRAILS: usize = 256;
        if self.pending_trails.len() >= MAX_PENDING_TRAILS {
            self.pending_trails.pop_front();
        }
        self.pending_trails.push_back(ev);
    }

    pub fn push_debris(&mut self, ev: DebrisBurstVisualEvent) {
        const MAX_PENDING_DEBRIS: usize = 64;
        if self.pending_debris.len() >= MAX_PENDING_DEBRIS {
            self.pending_debris.pop_front();
        }
        self.pending_debris.push_back(ev);
    }

    pub fn push_wheel_spray(&mut self, ev: WheelSprayVisualEvent) {
        const MAX_PENDING_WHEEL_SPRAYS: usize = 128;
        if self.pending_wheel_sprays.len() >= MAX_PENDING_WHEEL_SPRAYS {
            self.pending_wheel_sprays.pop_front();
        }
        self.pending_wheel_sprays.push_back(ev);
    }

    pub fn push_skid_fx(&mut self, ev: SkidFxVisualEvent) {
        const MAX_PENDING_SKID_FX: usize = 64;
        if self.pending_skid_fx.len() >= MAX_PENDING_SKID_FX {
            self.pending_skid_fx.pop_front();
        }
        self.pending_skid_fx.push_back(ev);
    }

    pub fn push_crash_burst(&mut self, ev: CrashBurstVisualEvent) {
        const MAX_PENDING_CRASH_BURSTS: usize = 64;
        if self.pending_crash_bursts.len() >= MAX_PENDING_CRASH_BURSTS {
            self.pending_crash_bursts.pop_front();
        }
        self.pending_crash_bursts.push_back(ev);
    }

    pub fn push_ai_horn(&mut self, ev: AiBumpHornEvent) {
        const MAX_PENDING_AI_HORNS: usize = 32;
        if self.pending_ai_horns.len() >= MAX_PENDING_AI_HORNS {
            self.pending_ai_horns.pop_front();
        }
        self.pending_ai_horns.push_back(ev);
    }

    pub fn push_tree_swing(&mut self, ev: TreeSwingVisualEvent) {
        const MAX_PENDING_TREE_SWINGS: usize = 64;
        if self.pending_tree_swings.len() >= MAX_PENDING_TREE_SWINGS {
            self.pending_tree_swings.pop_front();
        }
        self.pending_tree_swings.push_back(ev);
    }

    pub fn push_gas_pump_explosion(&mut self, ev: GasPumpExplosionVisualEvent) {
        const MAX_PENDING_GAS_EXPLOSIONS: usize = 32;
        if self.pending_gas_pump_explosions.len() >= MAX_PENDING_GAS_EXPLOSIONS {
            self.pending_gas_pump_explosions.pop_front();
        }
        self.pending_gas_pump_explosions.push_back(ev);
    }

    pub fn push_gas_pump_fire(&mut self, ev: GasPumpFireColumnVisualEvent) {
        const MAX_PENDING_GAS_FIRES: usize = 64;
        if self.pending_gas_pump_fires.len() >= MAX_PENDING_GAS_FIRES {
            self.pending_gas_pump_fires.pop_front();
        }
        self.pending_gas_pump_fires.push_back(ev);
    }

    pub fn push_notice(&mut self, ev: UiNoticeCardEvent) {
        const MAX_PENDING_NOTICES: usize = 64;
        if self.pending_notices.len() >= MAX_PENDING_NOTICES {
            self.pending_notices.drain(..MAX_PENDING_NOTICES / 2);
        }
        self.pending_notices.push(ev);
    }

    pub fn push_radio_cmd(&mut self, cmd: i32) {
        const MAX_PENDING_RADIO_CMDS: usize = 64;
        if self.pending_radio_cmds.len() >= MAX_PENDING_RADIO_CMDS {
            self.pending_radio_cmds.drain(..MAX_PENDING_RADIO_CMDS / 2);
        }
        self.pending_radio_cmds.push(cmd);
    }

    /// Clears all transient presentation FX queues (called on world unload/restart).
    pub fn clear_transient_fx(&mut self) {
        self.pending_bullets.clear();
        self.pending_mine_explosions.clear();
        self.pending_gas_pump_explosions.clear();
        self.pending_gas_pump_fires.clear();
        self.pending_trails.clear();
        self.pending_debris.clear();
        self.pending_wheel_sprays.clear();
        self.pending_skid_fx.clear();
        self.pending_crash_bursts.clear();
        self.pending_ai_horns.clear();
        self.pending_tree_swings.clear();
    }
}

/// Visual metadata for a knocked-down `$$TreeGenerator1` tree owned by a simulated
/// `MoverKind::FallingTree` (`Object_HandToHook` -> `TreeBox_CreateHost`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FallingTreeVisual {
    pub cluster: openkor_scene::ClusterId,
    pub tree_node: openkor_scene::NodeId,
    pub flags: u32,
    pub height: f32,
}

#[derive(Debug, Clone, Copy)]
pub(super) struct PendingTreeKnock {
    pub(super) tree_node: openkor_scene::NodeId,
    pub(super) line_node: openkor_scene::NodeId,
    pub(super) cluster: openkor_scene::ClusterId,
    pub(super) room: HostNodeHandle,
    pub(super) base: Vec3,
    pub(super) radius: f32,
    pub(super) flags: u32,
    pub(super) impulse: Vec3,
}
