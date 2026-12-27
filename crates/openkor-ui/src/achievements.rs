//! Pure-Rust local achievements engine, `achievements.ini` VFS persistence, and animated
//! HUD toast renderer (`DEV-054`).
//!
//! Tracks all 31 achievements and 4 cumulative statistics matching Steamworks App ID `4487840`
//! (`king_enhanced/src/game/achievements/Achievements.cpp`), strictly presentation-only with
//! zero impact on simulation RNG, `.pl1` saves, `.tr` replays, or `TRUCK.INI`.

use std::collections::{BTreeSet, VecDeque};

use openkor_formats::ini::IniDocument;
use openkor_vfs::Vfs;

use crate::draw_list::{TextAlign, TextBaseline, UiColor, UiDrawCmd, UiDrawList, UiFontId, UiRect};

/// VFS path for persisted local achievement progress (never touches `TRUCK.INI` or `.pl1`).
pub const ACHIEVEMENTS_INI_PATH: &str = "achievements.ini";

/// Cumulative stat threshold constants matching Steamworks App ID `4487840`.
const PICKUP_THRESHOLDS: &[(i32, AchievementId)] = &[
    (1, AchievementId::PickupFirst),
    (10, AchievementId::Pickup10),
    (50, AchievementId::Pickup50),
    (100, AchievementId::Pickup100),
];
const DELIVERY_THRESHOLDS: &[(i32, AchievementId)] = &[
    (1, AchievementId::DeliverFirst),
    (10, AchievementId::Deliver10),
    (50, AchievementId::Deliver50),
    (100, AchievementId::Deliver100),
];
const EARNED_THRESHOLDS: &[(i32, AchievementId)] = &[
    (50_000, AchievementId::Cash50k),
    (250_000, AchievementId::Cash250k),
    (500_000, AchievementId::Cash500k),
    (1_000_000, AchievementId::Cash1m),
];

/// Exact single-delivery profit thresholds (matching `Achievements.cpp:49-50`).
const BIG_PROFIT_5K_THRESHOLD: i32 = 10_000;
const BIG_PROFIT_10K_THRESHOLD: i32 = 25_000;
const MAX_CASH_THRESHOLD: i32 = 100_000;
const PERFECT_INTEGRITY_PCT: i32 = 100;
const SPEED_BAR_KMH: f64 = 142.0;
const MS_TO_KMH: f64 = 3.6;
const MAX_PLAUSIBLE_SPEED_MPS: f64 = 100.0;

/// Retail road network node IDs for the empty mountain highway run to Almazny.
const HIGHWAY_NODES: &[i32] = &[1141, 1144, 1168, 1169, 1170, 1171, 696];
const ALMAZNY_NODES: &[i32] = &[0, 1, 2, 3, 4];
const MIN_APPROACH_DIST_M: f64 = 100.0;

/// Traffic-violation event banner IDs matching `TaskMess.h:52-58`.
const VIOLATION_BANNERS: &[i32] = &[10, 11, 12, 14, 15, 16];

/// Toast animation phase durations in real wall-clock seconds.
pub const TOAST_SLIDE_IN_SECS: f32 = 0.35;
pub const TOAST_HOLD_SECS: f32 = 4.00;
pub const TOAST_FADE_OUT_SECS: f32 = 0.45;
pub const TOAST_TOTAL_SECS: f32 = TOAST_SLIDE_IN_SECS + TOAST_HOLD_SECS + TOAST_FADE_OUT_SECS;

/// All 4 cumulative statistics tracked across playthroughs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AchievementStatId {
    Pickups,
    Deliveries,
    TotalEarned,
    PeakCash,
}

impl AchievementStatId {
    pub const ALL: [Self; 4] = [
        Self::Pickups,
        Self::Deliveries,
        Self::TotalEarned,
        Self::PeakCash,
    ];

    /// Canonical Steamworks / `achievements.ini` key name.
    #[must_use]
    pub const fn key(self) -> &'static str {
        match self {
            Self::Pickups => "stat_pickups",
            Self::Deliveries => "stat_deliveries",
            Self::TotalEarned => "stat_total_earned",
            Self::PeakCash => "stat_peak_cash",
        }
    }

    /// Parses a statistic from its canonical `stat_*` key (case-insensitive).
    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        let trimmed = key.trim();
        Self::ALL
            .into_iter()
            .find(|stat| stat.key().eq_ignore_ascii_case(trimmed))
    }
}

/// Outbound synchronization delta emitted when unsuppressed gameplay unlocks an achievement
/// or mutates a cumulative statistic (`DEV-056`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AchievementSyncEvent {
    Unlock(AchievementId),
    AddStat { stat: AchievementStatId, delta: i32 },
    RaiseStat { stat: AchievementStatId, value: i32 },
}

/// Maximum number of buffered outbound synchronization events before saturation.
const MAX_SYNC_QUEUE: usize = 256;

/// All 31 achievements matching Steamworks App ID `4487840`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum AchievementId {
    PickupFirst,
    Pickup10,
    Pickup50,
    Pickup100,
    DeliverFirst,
    Deliver10,
    Deliver50,
    Deliver100,
    Cash50k,
    Cash250k,
    Cash500k,
    Cash1m,
    NewGame,
    TwoOrders,
    ThreeOrders,
    PentiumDestroyed,
    DeliverAsLeader,
    PerfectTrip,
    LawAbiding,
    BigProfit5k,
    BigProfit10k,
    MaxCash,
    DiamondRun,
    Speed88Mph,
    TankerBoom,
    UsedCarServiced,
    BuyPeterbilt,
    BuyGazelle1c,
    RaceWon,
    MonopolyOnZil,
    MafiaPaidOff,
}

impl AchievementId {
    /// Deterministic ordered list of all 31 achievements.
    pub const ALL: [Self; 31] = [
        Self::PickupFirst,
        Self::Pickup10,
        Self::Pickup50,
        Self::Pickup100,
        Self::DeliverFirst,
        Self::Deliver10,
        Self::Deliver50,
        Self::Deliver100,
        Self::Cash50k,
        Self::Cash250k,
        Self::Cash500k,
        Self::Cash1m,
        Self::NewGame,
        Self::TwoOrders,
        Self::ThreeOrders,
        Self::PentiumDestroyed,
        Self::DeliverAsLeader,
        Self::PerfectTrip,
        Self::LawAbiding,
        Self::BigProfit5k,
        Self::BigProfit10k,
        Self::MaxCash,
        Self::DiamondRun,
        Self::Speed88Mph,
        Self::TankerBoom,
        Self::UsedCarServiced,
        Self::BuyPeterbilt,
        Self::BuyGazelle1c,
        Self::RaceWon,
        Self::MonopolyOnZil,
        Self::MafiaPaidOff,
    ];

    /// Canonical Steamworks API identifier (`ACH_*`).
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::PickupFirst => "ACH_PICKUP_FIRST",
            Self::Pickup10 => "ACH_PICKUP_10",
            Self::Pickup50 => "ACH_PICKUP_50",
            Self::Pickup100 => "ACH_PICKUP_100",
            Self::DeliverFirst => "ACH_DELIVER_FIRST",
            Self::Deliver10 => "ACH_DELIVER_10",
            Self::Deliver50 => "ACH_DELIVER_50",
            Self::Deliver100 => "ACH_DELIVER_100",
            Self::Cash50k => "ACH_CASH_50K",
            Self::Cash250k => "ACH_CASH_250K",
            Self::Cash500k => "ACH_CASH_500K",
            Self::Cash1m => "ACH_CASH_1M",
            Self::NewGame => "ACH_NEW_GAME",
            Self::TwoOrders => "ACH_TWO_ORDERS",
            Self::ThreeOrders => "ACH_THREE_ORDERS",
            Self::PentiumDestroyed => "ACH_PENTIUM_DESTROYED",
            Self::DeliverAsLeader => "ACH_DELIVER_AS_LEADER",
            Self::PerfectTrip => "ACH_PERFECT_TRIP",
            Self::LawAbiding => "ACH_LAW_ABIDING",
            Self::BigProfit5k => "ACH_BIG_PROFIT_5K",
            Self::BigProfit10k => "ACH_BIG_PROFIT_10K",
            Self::MaxCash => "ACH_MAX_CASH",
            Self::DiamondRun => "ACH_DIAMOND_RUN",
            Self::Speed88Mph => "ACH_SPEED_88MPH",
            Self::TankerBoom => "ACH_TANKER_BOOM",
            Self::UsedCarServiced => "ACH_USED_CAR_SERVICED",
            Self::BuyPeterbilt => "ACH_BUY_PETERBILT",
            Self::BuyGazelle1c => "ACH_BUY_GAZELLE_1C",
            Self::RaceWon => "ACH_RACE_WON",
            Self::MonopolyOnZil => "ACH_MONOPOLY_ON_ZIL",
            Self::MafiaPaidOff => "ACH_MAFIA_PAID_OFF",
        }
    }

    /// Parses an achievement from its canonical `ACH_*` code (case-insensitive).
    #[must_use]
    pub fn from_code(code: &str) -> Option<Self> {
        let trimmed = code.trim();
        Self::ALL
            .into_iter()
            .find(|id| id.code().eq_ignore_ascii_case(trimmed))
    }

    /// Localized title (Russian when `is_russian`, English otherwise).
    #[must_use]
    pub const fn title(self, is_russian: bool) -> &'static str {
        if is_russian {
            match self {
                Self::PickupFirst => "Первый груз",
                Self::Pickup10 => "Надёжный перевозчик",
                Self::Pickup50 => "Бывалый дальнобойщик",
                Self::Pickup100 => "Мастер погрузки",
                Self::DeliverFirst => "Первая доставка",
                Self::Deliver10 => "Десять рейсов",
                Self::Deliver50 => "Пятьдесят рейсов",
                Self::Deliver100 => "Сто рейсов",
                Self::Cash50k => "Полсотни тысяч",
                Self::Cash250k => "Четверть миллиона",
                Self::Cash500k => "Полмиллиона",
                Self::Cash1m => "Миллионер",
                Self::NewGame => "В добрый путь",
                Self::TwoOrders => "Двойной заказ",
                Self::ThreeOrders => "Полный кузов",
                Self::PentiumDestroyed => "Прощай, Pentium III",
                Self::DeliverAsLeader => "Первым к финишу",
                Self::PerfectTrip => "Без единой царапины",
                Self::LawAbiding => "Законопослушный",
                Self::BigProfit5k => "Крупный куш",
                Self::BigProfit10k => "Золотой рейс",
                Self::MaxCash => "Солидный капитал",
                Self::DiamondRun => "Дорога на Алмазный",
                Self::Speed88Mph => "88 миль в час",
                Self::TankerBoom => "Огненный рейс",
                Self::UsedCarServiced => "Вторая жизнь",
                Self::BuyPeterbilt => "Американская мечта",
                Self::BuyGazelle1c => "Фирменная Газель",
                Self::RaceWon => "Победитель заезда",
                Self::MonopolyOnZil => "Король дорог на ЗИЛе",
                Self::MafiaPaidOff => "Под крышей",
            }
        } else {
            match self {
                Self::PickupFirst => "First Load",
                Self::Pickup10 => "Steady Hauler",
                Self::Pickup50 => "Seasoned Trucker",
                Self::Pickup100 => "Loading Master",
                Self::DeliverFirst => "First Delivery",
                Self::Deliver10 => "Ten Deliveries",
                Self::Deliver50 => "Fifty Deliveries",
                Self::Deliver100 => "Hundred Deliveries",
                Self::Cash50k => "Fifty Grand",
                Self::Cash250k => "Quarter Million",
                Self::Cash500k => "Half a Million",
                Self::Cash1m => "Millionaire",
                Self::NewGame => "Hit the Road",
                Self::TwoOrders => "Double Order",
                Self::ThreeOrders => "Full Load",
                Self::PentiumDestroyed => "Goodbye, Pentium III",
                Self::DeliverAsLeader => "First to Arrive",
                Self::PerfectTrip => "Not a Scratch",
                Self::LawAbiding => "Law-Abiding Driver",
                Self::BigProfit5k => "Big Payday",
                Self::BigProfit10k => "Golden Haul",
                Self::MaxCash => "Deep Pockets",
                Self::DiamondRun => "Diamond Run",
                Self::Speed88Mph => "88 Miles Per Hour",
                Self::TankerBoom => "Explosive Cargo",
                Self::UsedCarServiced => "Second Life",
                Self::BuyPeterbilt => "American Dream",
                Self::BuyGazelle1c => "1C Gazelle",
                Self::RaceWon => "Race Winner",
                Self::MonopolyOnZil => "King of the Road on ZIL",
                Self::MafiaPaidOff => "Mafia Protection",
            }
        }
    }

    /// Short localized description (Russian when `is_russian`, English otherwise).
    #[must_use]
    pub const fn description(self, is_russian: bool) -> &'static str {
        if is_russian {
            match self {
                Self::PickupFirst => "Загрузите свой первый груз",
                Self::Pickup10 => "Загрузите 10 грузов",
                Self::Pickup50 => "Загрузите 50 грузов",
                Self::Pickup100 => "Загрузите 100 грузов",
                Self::DeliverFirst => "Доставьте свой первый груз",
                Self::Deliver10 => "Выполните 10 доставок",
                Self::Deliver50 => "Выполните 50 доставок",
                Self::Deliver100 => "Выполните 100 доставок",
                Self::Cash50k => "Заработайте $50 000 на доставках",
                Self::Cash250k => "Заработайте $250 000 на доставках",
                Self::Cash500k => "Заработайте $500 000 на доставках",
                Self::Cash1m => "Заработайте $1 000 000 на доставках",
                Self::NewGame => "Возьмите первый заказ со стартовым капиталом",
                Self::TwoOrders => "Везите одновременно 2 заказа",
                Self::ThreeOrders => "Везите одновременно 3 заказа",
                Self::PentiumDestroyed => "Разбейте единственный груз Pentium III",
                Self::DeliverAsLeader => "Доставьте груз раньше всех конкурентов",
                Self::PerfectTrip => "Доставьте груз со 100% сохранностью",
                Self::LawAbiding => "Доставьте груз без единого штрафа",
                Self::BigProfit5k => "Получите $10 000+ за одну доставку",
                Self::BigProfit10k => "Получите $25 000+ за одну доставку",
                Self::MaxCash => "Накопите $100 000 на счёте",
                Self::DiamondRun => "Доедьте пустым по горной трассе в Алмазный",
                Self::Speed88Mph => "Разгонитесь до 142 км/ч",
                Self::TankerBoom => "Подорвите свою цистерну",
                Self::UsedCarServiced => "Обслужите купленную б/у машину на СТО",
                Self::BuyPeterbilt => "Купите тягач Peterbilt",
                Self::BuyGazelle1c => "Купите фирменную Газель 1С",
                Self::RaceWon => "Выиграйте кольцевой заезд в карьере",
                Self::MonopolyOnZil => "Победите в карьере за рулём ЗИЛа",
                Self::MafiaPaidOff => "Оплатите защиту у мафии",
            }
        } else {
            match self {
                Self::PickupFirst => "Load your first cargo",
                Self::Pickup10 => "Load 10 cargoes",
                Self::Pickup50 => "Load 50 cargoes",
                Self::Pickup100 => "Load 100 cargoes",
                Self::DeliverFirst => "Complete your first delivery",
                Self::Deliver10 => "Complete 10 deliveries",
                Self::Deliver50 => "Complete 50 deliveries",
                Self::Deliver100 => "Complete 100 deliveries",
                Self::Cash50k => "Earn $50,000 total from deliveries",
                Self::Cash250k => "Earn $250,000 total from deliveries",
                Self::Cash500k => "Earn $500,000 total from deliveries",
                Self::Cash1m => "Earn $1,000,000 total from deliveries",
                Self::NewGame => "Load your first order with starting cash",
                Self::TwoOrders => "Carry 2 orders at once",
                Self::ThreeOrders => "Carry 3 orders at once",
                Self::PentiumDestroyed => "Destroy a sole Pentium III shipment",
                Self::DeliverAsLeader => "Deliver ahead of all competitors",
                Self::PerfectTrip => "Deliver cargo with 100% integrity",
                Self::LawAbiding => "Deliver cargo with zero traffic fines",
                Self::BigProfit5k => "Earn $10,000+ on a single delivery",
                Self::BigProfit10k => "Earn $25,000+ on a single delivery",
                Self::MaxCash => "Hold $100,000 cash on hand",
                Self::DiamondRun => "Drive empty via the mountain pass to Almazny",
                Self::Speed88Mph => "Reach 142 km/h (88 mph)",
                Self::TankerBoom => "Detonate your own fuel tanker",
                Self::UsedCarServiced => "Service a discounted used truck at STO",
                Self::BuyPeterbilt => "Purchase a Peterbilt tractor",
                Self::BuyGazelle1c => "Purchase a 1C Gazelle",
                Self::RaceWon => "Win a career ring race",
                Self::MonopolyOnZil => "Win the career driving a ZIL",
                Self::MafiaPaidOff => "Pay off the Mafia for protection",
            }
        }
    }
}

/// Persisted achievement statistics and unlock set backed by `achievements.ini`.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AchievementStore {
    pub pickups: i32,
    pub deliveries: i32,
    pub total_earned: i32,
    pub peak_cash: i32,
    pub unlocked: BTreeSet<AchievementId>,
}

impl AchievementStore {
    /// Parses `achievements.ini` bytes gracefully (unknown/invalid values ignored).
    #[must_use]
    pub fn parse_ini(bytes: &[u8]) -> Self {
        let doc = IniDocument::parse(bytes);
        let mut store = Self::default();
        if let Some(v) = parse_nonneg_i32(&doc, "STATS", AchievementStatId::Pickups.key()) {
            store.pickups = v;
        }
        if let Some(v) = parse_nonneg_i32(&doc, "STATS", AchievementStatId::Deliveries.key()) {
            store.deliveries = v;
        }
        if let Some(v) = parse_nonneg_i32(&doc, "STATS", AchievementStatId::TotalEarned.key()) {
            store.total_earned = v;
        }
        if let Some(v) = parse_nonneg_i32(&doc, "STATS", AchievementStatId::PeakCash.key()) {
            store.peak_cash = v;
        }
        for id in AchievementId::ALL {
            if parse_ini_bool(&doc, "UNLOCKED", id.code()) == Some(true) {
                store.unlocked.insert(id);
            }
        }
        store
    }

    /// Encodes deterministic CRLF `achievements.ini` text (`[STATS]` + `[UNLOCKED]`).
    #[must_use]
    pub fn encode_ini(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push_str("[STATS]\r\n");
        out.push_str(&format!(
            "{}={}\r\n",
            AchievementStatId::Pickups.key(),
            self.pickups.max(0)
        ));
        out.push_str(&format!(
            "{}={}\r\n",
            AchievementStatId::Deliveries.key(),
            self.deliveries.max(0)
        ));
        out.push_str(&format!(
            "{}={}\r\n",
            AchievementStatId::TotalEarned.key(),
            self.total_earned.max(0)
        ));
        out.push_str(&format!(
            "{}={}\r\n",
            AchievementStatId::PeakCash.key(),
            self.peak_cash.max(0)
        ));
        out.push_str("\r\n[UNLOCKED]\r\n");
        for id in AchievementId::ALL {
            if self.unlocked.contains(&id) {
                out.push_str(&format!("{}=1\r\n", id.code()));
            }
        }
        out
    }

    /// Loads `achievements.ini` from `vfs`, distinguishing `NotFound` (`Ok(default)`) from real
    /// I/O/permission errors (`Err(err)`) so callers avoid overwriting an unreadable file.
    pub fn load_from_vfs_checked(vfs: &dyn Vfs) -> Result<Self, openkor_vfs::VfsError> {
        match vfs.read(ACHIEVEMENTS_INI_PATH) {
            Ok(bytes) => Ok(Self::parse_ini(&bytes)),
            Err(openkor_vfs::VfsError::NotFound(_)) => Ok(Self::default()),
            Err(err) => Err(err),
        }
    }

    /// Loads `achievements.ini` from `vfs`, returning empty defaults when missing or unreadable.
    #[must_use]
    pub fn load_from_vfs(vfs: &dyn Vfs) -> Self {
        Self::load_from_vfs_checked(vfs).unwrap_or_default()
    }

    /// Atomically writes `achievements.ini` via `vfs`.
    pub fn save_to_vfs(&self, vfs: &dyn Vfs) -> Result<(), openkor_vfs::VfsError> {
        let text = self.encode_ini();
        vfs.write_atomic(ACHIEVEMENTS_INI_PATH, text.as_bytes())
    }

    /// Returns the stored value for `stat`.
    #[must_use]
    pub const fn stat(&self, stat: AchievementStatId) -> i32 {
        match stat {
            AchievementStatId::Pickups => self.pickups,
            AchievementStatId::Deliveries => self.deliveries,
            AchievementStatId::TotalEarned => self.total_earned,
            AchievementStatId::PeakCash => self.peak_cash,
        }
    }
}

fn parse_nonneg_i32(doc: &IniDocument, section: &str, key: &str) -> Option<i32> {
    let raw = doc.get_utf8(section, key)?;
    let parsed = raw.trim().parse::<i32>().ok()?;
    (parsed >= 0).then_some(parsed)
}

fn parse_ini_bool(doc: &IniDocument, section: &str, key: &str) -> Option<bool> {
    let raw = doc.get_utf8(section, key)?;
    let t = raw.trim();
    if t == "1" || t.eq_ignore_ascii_case("true") || t.eq_ignore_ascii_case("on") {
        Some(true)
    } else if t == "0" || t.eq_ignore_ascii_case("false") || t.eq_ignore_ascii_case("off") {
        Some(false)
    } else {
        None
    }
}

/// Active queued toast entry stepped by wall-clock frame delta.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AchievementToast {
    pub id: AchievementId,
    pub elapsed_secs: f32,
}

/// Read-only snapshot passed through [`crate::hud::HudSnapshot`] to [`crate::UiController::build_draw_list`].
#[derive(Debug, Clone, PartialEq)]
pub struct AchievementToastView {
    pub id: AchievementId,
    pub header: &'static str,
    pub title: &'static str,
    pub description: &'static str,
    /// Horizontal slide progress `0.0` (off-screen right) -> `1.0` (resting).
    pub slide_t: f32,
    /// Opacity multiplier `0.0..=1.0`.
    pub alpha: f32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct TripState {
    tracked: bool,
    damage_events: i32,
    violations: i32,
    competitor_arrivals: i32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct DiamondRunState {
    active: bool,
    awarded: bool,
    start_distance: f64,
    last_distance: f64,
    last_order_count: usize,
}

/// Stateful pure-Rust achievement tracker and FIFO HUD toast queue (`DEV-054`).
#[derive(Debug, Clone, Default)]
pub struct AchievementTracker {
    store: AchievementStore,
    trip: TripState,
    diamond_run: DiamondRunState,
    speed_awarded: bool,
    replay_suppressed: bool,
    cutscene_suppressed: bool,
    cheat_tainted: bool,
    read_only_persistence: bool,
    dirty: bool,
    toast_queue: VecDeque<AchievementToast>,
    sync_queue: VecDeque<AchievementSyncEvent>,
}

impl AchievementTracker {
    /// Creates a tracker pre-loaded from `achievements.ini` via `vfs`.
    ///
    /// On a non-`NotFound` read error (e.g. file lock or permission denied), falls back to an empty
    /// in-memory store with persistence locked read-only so `flush_if_dirty` never clobbers the
    /// existing file on disk, returning the load error for the caller to log.
    #[must_use]
    pub fn load_from_vfs_checked(vfs: &dyn Vfs) -> (Self, Option<openkor_vfs::VfsError>) {
        match AchievementStore::load_from_vfs_checked(vfs) {
            Ok(store) => (Self::from_store(store), None),
            Err(err) => {
                let mut tracker = Self::from_store(AchievementStore::default());
                tracker.read_only_persistence = true;
                (tracker, Some(err))
            }
        }
    }

    /// Creates a tracker pre-loaded from `achievements.ini` via `vfs` (locking persistence
    /// read-only if an existing file could not be read).
    #[must_use]
    pub fn load_from_vfs(vfs: &dyn Vfs) -> Self {
        Self::load_from_vfs_checked(vfs).0
    }

    /// Creates a tracker initialized with an explicit [`AchievementStore`].
    #[must_use]
    pub fn from_store(store: AchievementStore) -> Self {
        let speed_awarded = store.unlocked.contains(&AchievementId::Speed88Mph);
        let diamond_awarded = store.unlocked.contains(&AchievementId::DiamondRun);
        Self {
            store,
            trip: TripState::default(),
            diamond_run: DiamondRunState {
                awarded: diamond_awarded,
                ..DiamondRunState::default()
            },
            speed_awarded,
            replay_suppressed: false,
            cutscene_suppressed: false,
            cheat_tainted: false,
            read_only_persistence: false,
            dirty: false,
            toast_queue: VecDeque::new(),
            sync_queue: VecDeque::new(),
        }
    }

    #[inline]
    #[must_use]
    pub fn store(&self) -> &AchievementStore {
        &self.store
    }

    #[inline]
    #[must_use]
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Returns `true` when persistence was disabled to avoid clobbering an unreadable `achievements.ini`.
    #[inline]
    #[must_use]
    pub fn is_read_only_persistence(&self) -> bool {
        self.read_only_persistence
    }

    /// Flushes `achievements.ini` via `vfs` only when state changed since the last flush.
    /// Returns `Ok(true)` if written, `Ok(false)` if already clean or read-only.
    pub fn flush_if_dirty(&mut self, vfs: &dyn Vfs) -> Result<bool, openkor_vfs::VfsError> {
        if !self.dirty || self.read_only_persistence {
            return Ok(false);
        }
        self.store.save_to_vfs(vfs)?;
        self.dirty = false;
        Ok(true)
    }

    /// Updates dynamic suppression flags (replay playback and showcase cutscenes).
    #[inline]
    pub fn set_suppression(&mut self, replay_active: bool, cutscene_active: bool) {
        self.replay_suppressed = replay_active;
        self.cutscene_suppressed = cutscene_active;
    }

    /// Permanently marks the current playthrough as cheated until `reset_run_state()`.
    #[inline]
    pub fn mark_cheat_tainted(&mut self) {
        self.cheat_tainted = true;
    }

    /// Drains all outbound synchronization deltas accumulated since the last drain (`DEV-056`).
    pub fn drain_sync_events(&mut self) -> Vec<AchievementSyncEvent> {
        self.sync_queue.drain(..).collect()
    }

    /// Silently merges externally unlocked achievements and non-negative statistic floors (e.g.
    /// from Steamworks on startup) into the local store without pushing HUD toasts or emitting
    /// outbound `AchievementSyncEvent`s (`DEV-056`).
    ///
    /// Returns `true` if any local unlock or stat value changed.
    pub fn merge_external_snapshot(
        &mut self,
        unlocked: &[AchievementId],
        stats: &[(AchievementStatId, i32)],
    ) -> bool {
        let mut changed = false;
        for &id in unlocked {
            if self.store.unlocked.insert(id) {
                changed = true;
            }
        }
        if self.store.unlocked.contains(&AchievementId::Speed88Mph) {
            self.speed_awarded = true;
        }
        if self.store.unlocked.contains(&AchievementId::DiamondRun) {
            self.diamond_run.awarded = true;
        }
        for &(stat, ext_val) in stats {
            if ext_val <= 0 {
                continue;
            }
            let (slot, thresholds) = match stat {
                AchievementStatId::Pickups => (&mut self.store.pickups, PICKUP_THRESHOLDS),
                AchievementStatId::Deliveries => (&mut self.store.deliveries, DELIVERY_THRESHOLDS),
                AchievementStatId::TotalEarned => (&mut self.store.total_earned, EARNED_THRESHOLDS),
                AchievementStatId::PeakCash => (&mut self.store.peak_cash, &[][..]),
            };
            if ext_val > *slot {
                *slot = ext_val;
                changed = true;
                for &(threshold, ach) in thresholds {
                    if *slot >= threshold && self.store.unlocked.insert(ach) {
                        changed = true;
                    }
                }
            }
        }
        if changed {
            self.dirty = true;
        }
        changed
    }

    fn push_sync_event(&mut self, event: AchievementSyncEvent) {
        if self.sync_queue.len() < MAX_SYNC_QUEUE {
            self.sync_queue.push_back(event);
        }
    }

    /// Returns `true` when unlocks and stat increments are currently suppressed.
    #[inline]
    #[must_use]
    pub fn is_suppressed(&self) -> bool {
        self.replay_suppressed || self.cutscene_suppressed || self.cheat_tainted
    }

    /// Resets per-run transient state on New Game, Load Save, or Restart.
    ///
    /// Pass `continuous_cheats_active = true` if any persistent `dev_menu` gameplay cheat toggle
    /// (god mode, infinite fuel, ignore police, etc.) is still armed so taint carries over cleanly.
    pub fn reset_run_state(&mut self, continuous_cheats_active: bool) {
        self.trip = TripState::default();
        self.diamond_run = DiamondRunState {
            awarded: self.store.unlocked.contains(&AchievementId::DiamondRun),
            ..DiamondRunState::default()
        };
        self.speed_awarded = self.store.unlocked.contains(&AchievementId::Speed88Mph);
        self.cheat_tainted = continuous_cheats_active;
    }

    fn unlock(&mut self, id: AchievementId, out: &mut Vec<AchievementId>) {
        if self.is_suppressed() {
            return;
        }
        if self.store.unlocked.insert(id) {
            self.dirty = true;
            self.toast_queue.push_back(AchievementToast {
                id,
                elapsed_secs: 0.0,
            });
            self.push_sync_event(AchievementSyncEvent::Unlock(id));
            out.push(id);
        }
    }

    fn add_stat(
        &mut self,
        stat: AchievementStatId,
        delta: i32,
        thresholds: &[(i32, AchievementId)],
        out: &mut Vec<AchievementId>,
    ) {
        if self.is_suppressed() || delta <= 0 {
            return;
        }
        let val = match stat {
            AchievementStatId::Pickups => {
                self.store.pickups = self.store.pickups.saturating_add(delta);
                self.store.pickups
            }
            AchievementStatId::Deliveries => {
                self.store.deliveries = self.store.deliveries.saturating_add(delta);
                self.store.deliveries
            }
            AchievementStatId::TotalEarned => {
                self.store.total_earned = self.store.total_earned.saturating_add(delta);
                self.store.total_earned
            }
            AchievementStatId::PeakCash => {
                self.store.peak_cash = self.store.peak_cash.saturating_add(delta);
                self.store.peak_cash
            }
        };
        self.dirty = true;
        self.push_sync_event(AchievementSyncEvent::AddStat { stat, delta });
        for &(threshold, ach) in thresholds {
            if val >= threshold {
                self.unlock(ach, out);
            }
        }
    }

    fn raise_peak_cash(&mut self, value: i32) {
        if self.is_suppressed() || value <= self.store.peak_cash {
            return;
        }
        self.store.peak_cash = value;
        self.dirty = true;
        self.push_sync_event(AchievementSyncEvent::RaiseStat {
            stat: AchievementStatId::PeakCash,
            value,
        });
    }

    /// Hook 1: Cargo loaded at warehouse or from roadside present (`OnCargoLoaded`).
    pub fn record_cargo_loaded(
        &mut self,
        at_start_money: bool,
        active_orders: usize,
    ) -> Vec<AchievementId> {
        let mut unlocked = Vec::new();
        if self.is_suppressed() {
            return unlocked;
        }
        if at_start_money {
            self.unlock(AchievementId::NewGame, &mut unlocked);
        }
        self.trip = TripState {
            tracked: true,
            ..TripState::default()
        };
        self.add_stat(
            AchievementStatId::Pickups,
            1,
            PICKUP_THRESHOLDS,
            &mut unlocked,
        );
        if active_orders >= 2 {
            self.unlock(AchievementId::TwoOrders, &mut unlocked);
        }
        if active_orders >= 3 {
            self.unlock(AchievementId::ThreeOrders, &mut unlocked);
        }
        unlocked
    }

    /// Hook 2: Carried cargo took collision damage (`OnCargoDamaged`).
    pub fn record_cargo_damaged(&mut self) {
        self.trip.damage_events = self.trip.damage_events.saturating_add(1);
    }

    /// Hook 3: Carried order(s) lost (`OnOrderLost`).
    pub fn record_order_lost(&mut self, is_pentium_iii: bool) -> Vec<AchievementId> {
        self.trip.tracked = false;
        let mut unlocked = Vec::new();
        if is_pentium_iii {
            self.unlock(AchievementId::PentiumDestroyed, &mut unlocked);
        }
        unlocked
    }

    /// Hook 4: Competitor arrived ahead of the player (`OnCompetitorArrived`).
    pub fn record_competitor_arrived(&mut self) {
        self.trip.competitor_arrivals = self.trip.competitor_arrivals.saturating_add(1);
    }

    /// Hook 5: Cargo delivered at town (`OnDelivery`).
    pub fn record_delivery(&mut self, earnings: f64, integrity_percent: i32) -> Vec<AchievementId> {
        let mut unlocked = Vec::new();
        if self.is_suppressed() {
            self.trip.tracked = false;
            return unlocked;
        }
        self.add_stat(
            AchievementStatId::Deliveries,
            1,
            DELIVERY_THRESHOLDS,
            &mut unlocked,
        );
        if self.trip.tracked {
            if self.trip.competitor_arrivals == 0 {
                self.unlock(AchievementId::DeliverAsLeader, &mut unlocked);
            }
            if integrity_percent >= PERFECT_INTEGRITY_PCT {
                self.unlock(AchievementId::PerfectTrip, &mut unlocked);
            }
            if self.trip.violations == 0 {
                self.unlock(AchievementId::LawAbiding, &mut unlocked);
            }
        }
        self.trip.tracked = false;

        if !earnings.is_finite() || earnings < 1.0 {
            return unlocked;
        }
        let profit = if earnings >= f64::from(i32::MAX) {
            i32::MAX
        } else {
            earnings as i32
        };
        self.add_stat(
            AchievementStatId::TotalEarned,
            profit,
            EARNED_THRESHOLDS,
            &mut unlocked,
        );
        if profit >= BIG_PROFIT_5K_THRESHOLD {
            self.unlock(AchievementId::BigProfit5k, &mut unlocked);
        }
        if profit >= BIG_PROFIT_10K_THRESHOLD {
            self.unlock(AchievementId::BigProfit10k, &mut unlocked);
        }
        unlocked
    }

    /// Hook 6: Event banner flushed (`OnEventBanner`).
    pub fn record_event_banner(&mut self, banner_id: i32) {
        if VIOLATION_BANNERS.contains(&banner_id) {
            self.trip.violations = self.trip.violations.saturating_add(1);
        }
    }

    /// Hook 7: Active trip aborted (expired, forfeited, or illegal cargo seized) (`OnTripAborted`).
    pub fn record_trip_aborted(&mut self) {
        self.trip.tracked = false;
    }

    /// Hook 8: Player load state / cash changed (`OnLoadStateChanged`).
    pub fn record_load_state_changed(&mut self, money: f64) -> Vec<AchievementId> {
        let mut unlocked = Vec::new();
        if self.is_suppressed() || !money.is_finite() || money < 1.0 {
            return unlocked;
        }
        let cash = if money >= f64::from(i32::MAX) {
            i32::MAX
        } else {
            money as i32
        };
        self.raise_peak_cash(cash);
        if cash >= MAX_CASH_THRESHOLD {
            self.unlock(AchievementId::MaxCash, &mut unlocked);
        }
        unlocked
    }

    /// Hook 9: Player passed a road network node (`OnNodePass`).
    pub fn record_node_passed(
        &mut self,
        node: i32,
        dist_to_almazny: f64,
        active_orders: usize,
    ) -> Vec<AchievementId> {
        let mut unlocked = Vec::new();
        if self.is_suppressed() || self.diamond_run.awarded || !dist_to_almazny.is_finite() {
            return unlocked;
        }
        if HIGHWAY_NODES.contains(&node) {
            if !self.diamond_run.active || dist_to_almazny > self.diamond_run.start_distance {
                self.diamond_run.start_distance = dist_to_almazny;
            }
            self.diamond_run.active = true;
            self.diamond_run.last_distance = dist_to_almazny;
            self.diamond_run.last_order_count = active_orders;
            return unlocked;
        }
        if !ALMAZNY_NODES.contains(&node) || !self.diamond_run.active {
            return unlocked;
        }
        self.diamond_run.active = false;
        if self.diamond_run.last_distance + MIN_APPROACH_DIST_M > self.diamond_run.start_distance {
            return unlocked;
        }
        if self.diamond_run.last_order_count > 0 || active_orders > 0 {
            return unlocked;
        }
        self.diamond_run.awarded = true;
        self.unlock(AchievementId::DiamondRun, &mut unlocked);
        unlocked
    }

    /// Hook 10: Player speedometer velocity magnitude in `m/s` (`OnSpeedometer`).
    pub fn record_speed_mps(&mut self, speed_mps: f64) -> Vec<AchievementId> {
        let mut unlocked = Vec::new();
        if self.is_suppressed()
            || self.speed_awarded
            || !speed_mps.is_finite()
            || speed_mps * MS_TO_KMH < SPEED_BAR_KMH
            || speed_mps > MAX_PLAUSIBLE_SPEED_MPS
        {
            return unlocked;
        }
        self.speed_awarded = true;
        self.unlock(AchievementId::Speed88Mph, &mut unlocked);
        unlocked
    }

    /// Hook 11: Player's own truck or hitched fuel-tanker ignited (`OnTankExplosion`).
    pub fn record_tanker_explosion(&mut self) -> Vec<AchievementId> {
        let mut unlocked = Vec::new();
        self.unlock(AchievementId::TankerBoom, &mut unlocked);
        unlocked
    }

    /// Hook 12: Discounted used vehicle serviced at STO (`OnUsedCarServiced`).
    pub fn record_used_car_serviced(&mut self) -> Vec<AchievementId> {
        let mut unlocked = Vec::new();
        self.unlock(AchievementId::UsedCarServiced, &mut unlocked);
        unlocked
    }

    /// Hook 13: Parked vehicle purchased (`OnVehiclePurchased`, NOT hired-driver swap).
    pub fn record_vehicle_purchased(&mut self, car_node: &str) -> Vec<AchievementId> {
        let mut unlocked = Vec::new();
        if starts_with_ignore_ascii_case(car_node, "Peterbilt") {
            self.unlock(AchievementId::BuyPeterbilt, &mut unlocked);
        }
        if starts_with_ignore_ascii_case(car_node, "Gazelle1C") {
            self.unlock(AchievementId::BuyGazelle1c, &mut unlocked);
        }
        unlocked
    }

    /// Hook 14: Singleplayer career ring-race won (`OnRaceWon`).
    pub fn record_race_won(&mut self) -> Vec<AchievementId> {
        let mut unlocked = Vec::new();
        self.unlock(AchievementId::RaceWon, &mut unlocked);
        unlocked
    }

    /// Hook 15: Career monopoly won (`OnCareerWon`).
    pub fn record_career_won(&mut self, car_node: Option<&str>) -> Vec<AchievementId> {
        let mut unlocked = Vec::new();
        if car_node.is_some_and(|n| starts_with_ignore_ascii_case(n, "Zil")) {
            self.unlock(AchievementId::MonopolyOnZil, &mut unlocked);
        }
        unlocked
    }

    /// Hook 16: Mafia protection bribe paid (`OnBribePaid`).
    pub fn record_mafia_bribe(&mut self) -> Vec<AchievementId> {
        let mut unlocked = Vec::new();
        self.unlock(AchievementId::MafiaPaidOff, &mut unlocked);
        unlocked
    }

    /// Advances the active toast animation timer by real wall-clock `dt_secs` (clamped `<= 0.1 s`).
    pub fn tick_toasts(&mut self, dt_secs: f32) {
        if !dt_secs.is_finite() || dt_secs <= 0.0 {
            return;
        }
        let dt = dt_secs.min(0.1);
        if let Some(front) = self.toast_queue.front_mut() {
            front.elapsed_secs += dt;
            if front.elapsed_secs >= TOAST_TOTAL_SECS {
                self.toast_queue.pop_front();
            }
        }
    }

    /// Number of pending + active toasts in the FIFO queue.
    #[inline]
    #[must_use]
    pub fn queued_toast_count(&self) -> usize {
        self.toast_queue.len()
    }

    /// Builds a read-only [`AchievementToastView`] for the currently displayed toast, if any.
    #[must_use]
    pub fn active_toast_view(&self, is_russian: bool) -> Option<AchievementToastView> {
        let front = self.toast_queue.front()?;
        let t = front.elapsed_secs.clamp(0.0, TOAST_TOTAL_SECS);
        let (slide_t, alpha) = if t < TOAST_SLIDE_IN_SECS {
            let p = (t / TOAST_SLIDE_IN_SECS).clamp(0.0, 1.0);
            // Smooth cubic ease-out slide + fade-in.
            let inv = 1.0 - p;
            (1.0 - inv * inv * inv, p)
        } else if t < TOAST_SLIDE_IN_SECS + TOAST_HOLD_SECS {
            (1.0, 1.0)
        } else {
            let p =
                ((t - TOAST_SLIDE_IN_SECS - TOAST_HOLD_SECS) / TOAST_FADE_OUT_SECS).clamp(0.0, 1.0);
            (1.0, 1.0 - p)
        };
        let header = if is_russian {
            "ДОСТИЖЕНИЕ ОТКРЫТО"
        } else {
            "ACHIEVEMENT UNLOCKED"
        };
        Some(AchievementToastView {
            id: front.id,
            header,
            title: front.id.title(is_russian),
            description: front.id.description(is_russian),
            slide_t,
            alpha,
        })
    }
}

#[inline]
fn starts_with_ignore_ascii_case(text: &str, prefix: &str) -> bool {
    text.len() >= prefix.len()
        && text
            .as_bytes()
            .get(..prefix.len())
            .is_some_and(|head| head.eq_ignore_ascii_case(prefix.as_bytes()))
}

#[inline]
fn scale_alpha(color: UiColor, alpha: f32) -> UiColor {
    let a = ((f32::from(color.a) * alpha.clamp(0.0, 1.0)).round() as i32).clamp(0, 255) as u8;
    UiColor::rgba(color.r, color.g, color.b, a)
}

/// Renders an animated bottom-right achievement toast card on `LogicalCanvas::FullViewport`.
pub fn draw_achievement_toast(dl: &mut UiDrawList, vw: f32, vh: f32, toast: &AchievementToastView) {
    if toast.alpha <= 0.005 || vw < 120.0 || vh < 90.0 {
        return;
    }
    let scale = (vh / 720.0).clamp(1.0, 2.0);
    let margin_x = 16.0 * scale;
    let margin_bottom = 44.0 * scale;
    let card_w = (368.0 * scale).min((vw - 2.0 * margin_x).max(160.0));
    let card_h = 74.0 * scale;
    let slide_offset = (1.0 - toast.slide_t.clamp(0.0, 1.0)) * (card_w + margin_x);
    let x = vw - margin_x - card_w + slide_offset;
    let y = (vh - margin_bottom - card_h).max(8.0 * scale);
    let card = UiRect::new(x, y, card_w, card_h);

    let bg = scale_alpha(UiColor::PANEL_BG, toast.alpha);
    let border = scale_alpha(UiColor::PANEL_BORDER, toast.alpha);
    let accent = scale_alpha(UiColor::ACCENT, toast.alpha);
    let accent_dim = scale_alpha(UiColor::ACCENT_DIM, toast.alpha);
    let white = scale_alpha(UiColor::WHITE, toast.alpha);
    let muted = scale_alpha(UiColor::TEXT_MUTED, toast.alpha);

    // Card backdrop, crisp border, and left gold accent stripe.
    dl.rect(card, bg);
    dl.rect_outline(card, (1.5 * scale).max(1.0), border);
    dl.rect(UiRect::new(x, y, 4.0 * scale, card_h), accent);

    // Minimal geometric trophy emblem inside a framed badge box.
    let badge_size = 44.0 * scale;
    let badge_x = x + 14.0 * scale;
    let badge_y = y + (card_h - badge_size) * 0.5;
    let badge_bg = scale_alpha(UiColor::rgba(30, 38, 52, 230), toast.alpha);
    dl.rect(
        UiRect::new(badge_x, badge_y, badge_size, badge_size),
        badge_bg,
    );
    dl.rect_outline(
        UiRect::new(badge_x, badge_y, badge_size, badge_size),
        scale.max(1.0),
        accent_dim,
    );
    // Trophy cup, stem, and base.
    let cx = badge_x + badge_size * 0.5;
    let cup_w = 18.0 * scale;
    let cup_h = 14.0 * scale;
    dl.rect(
        UiRect::new(cx - cup_w * 0.5, badge_y + 9.0 * scale, cup_w, cup_h),
        accent,
    );
    dl.rect(
        UiRect::new(
            cx - cup_w * 0.5 - 4.0 * scale,
            badge_y + 11.0 * scale,
            3.0 * scale,
            7.0 * scale,
        ),
        accent_dim,
    );
    dl.rect(
        UiRect::new(
            cx + cup_w * 0.5 + 1.0 * scale,
            badge_y + 11.0 * scale,
            3.0 * scale,
            7.0 * scale,
        ),
        accent_dim,
    );
    dl.rect(
        UiRect::new(
            cx - 2.5 * scale,
            badge_y + 23.0 * scale,
            5.0 * scale,
            7.0 * scale,
        ),
        accent,
    );
    dl.rect(
        UiRect::new(
            cx - 8.0 * scale,
            badge_y + 30.0 * scale,
            16.0 * scale,
            4.0 * scale,
        ),
        accent,
    );

    // Three lines of crisp Mono8x16 UTF-8 text (full Cyrillic + Latin support).
    let text_x = badge_x + badge_size + 12.0 * scale;
    let text_max_w = (x + card_w - text_x - 10.0 * scale).max(40.0);
    let header_scale = 0.72 * scale;
    let title_scale = 1.00 * scale;
    let desc_scale = 0.72 * scale;

    dl.commands.push(UiDrawCmd::Text {
        font: UiFontId::Mono8x16,
        x: text_x,
        y: y + 9.0 * scale,
        scale: header_scale,
        color: accent,
        align: TextAlign::Left,
        baseline: TextBaseline::Top,
        max_width: Some(text_max_w),
        text: toast.header.to_owned(),
    });
    dl.commands.push(UiDrawCmd::Text {
        font: UiFontId::Mono8x16,
        x: text_x,
        y: y + 25.0 * scale,
        scale: title_scale,
        color: white,
        align: TextAlign::Left,
        baseline: TextBaseline::Top,
        max_width: Some(text_max_w),
        text: toast.title.to_owned(),
    });
    dl.commands.push(UiDrawCmd::Text {
        font: UiFontId::Mono8x16,
        x: text_x,
        y: y + 48.0 * scale,
        scale: desc_scale,
        color: muted,
        align: TextAlign::Left,
        baseline: TextBaseline::Top,
        max_width: Some(text_max_w),
        text: toast.description.to_owned(),
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::draw_list::LogicalCanvas;
    use openkor_vfs::MemoryVfs;

    #[test]
    fn all_31_achievements_codes_titles_and_roundtrip() {
        assert_eq!(AchievementId::ALL.len(), 31);
        let mut codes = BTreeSet::new();
        for id in AchievementId::ALL {
            assert!(codes.insert(id.code()), "duplicate code {}", id.code());
            assert_eq!(AchievementId::from_code(id.code()), Some(id));
            assert!(!id.title(true).is_empty());
            assert!(!id.title(false).is_empty());
            assert!(!id.description(true).is_empty());
            assert!(!id.description(false).is_empty());
        }
    }

    #[test]
    fn achievements_ini_roundtrips_and_recovers_from_corrupt_or_missing() {
        let vfs = MemoryVfs::new();
        // Missing file -> empty default without panic.
        let empty = AchievementStore::load_from_vfs(&vfs);
        assert_eq!(empty, AchievementStore::default());

        // Save and reload via VFS.
        let mut store = AchievementStore {
            pickups: 12,
            deliveries: 7,
            total_earned: 85_000,
            peak_cash: 120_000,
            unlocked: BTreeSet::from([
                AchievementId::NewGame,
                AchievementId::DeliverFirst,
                AchievementId::Speed88Mph,
            ]),
        };
        store.save_to_vfs(&vfs).expect("save achievements.ini");
        let reloaded = AchievementStore::load_from_vfs(&vfs);
        assert_eq!(reloaded, store);

        // Corrupt/negative values ignored safely.
        vfs.write_atomic(
            ACHIEVEMENTS_INI_PATH,
            b"[STATS]\nstat_pickups=-5\nstat_deliveries=abc\n[UNLOCKED]\nACH_RACE_WON=1\nBAD_KEY=1\n",
        )
        .expect("write corrupt");
        let recovered = AchievementStore::load_from_vfs(&vfs);
        assert_eq!(recovered.pickups, 0);
        assert_eq!(recovered.deliveries, 0);
        assert!(recovered.unlocked.contains(&AchievementId::RaceWon));
        assert_eq!(recovered.unlocked.len(), 1);
        store.unlocked.clear();
    }

    #[test]
    fn all_31_achievements_unlock_with_exact_parity_rules() {
        let mut t = AchievementTracker::default();

        // 1. Cargo loads: NewGame, TwoOrders, ThreeOrders, PickupFirst..100.
        let u = t.record_cargo_loaded(true, 1);
        assert!(u.contains(&AchievementId::NewGame));
        assert!(u.contains(&AchievementId::PickupFirst));
        let u2 = t.record_cargo_loaded(false, 2);
        assert!(u2.contains(&AchievementId::TwoOrders));
        let u3 = t.record_cargo_loaded(false, 3);
        assert!(u3.contains(&AchievementId::ThreeOrders));
        for _ in 0..97 {
            t.record_cargo_loaded(false, 1);
        }
        assert!(t.store().unlocked.contains(&AchievementId::Pickup10));
        assert!(t.store().unlocked.contains(&AchievementId::Pickup50));
        assert!(t.store().unlocked.contains(&AchievementId::Pickup100));

        // 2. Clean delivery: DeliverFirst, DeliverAsLeader, PerfectTrip, LawAbiding, BigProfit5k (10_000+), Cash50k..1m.
        // Profit < 10_000 must NOT unlock BigProfit5k; earnings < 1.0 ignored.
        t.record_cargo_loaded(false, 1);
        let u_small = t.record_delivery(9_999.9, 100);
        assert!(u_small.contains(&AchievementId::DeliverFirst));
        assert!(u_small.contains(&AchievementId::DeliverAsLeader));
        assert!(u_small.contains(&AchievementId::PerfectTrip));
        assert!(u_small.contains(&AchievementId::LawAbiding));
        assert!(!t.store().unlocked.contains(&AchievementId::BigProfit5k));

        // Profit 10_000 unlocks BigProfit5k but not BigProfit10k.
        t.record_cargo_loaded(false, 1);
        let u_10k = t.record_delivery(10_000.0, 99);
        assert!(u_10k.contains(&AchievementId::BigProfit5k));
        assert!(!t.store().unlocked.contains(&AchievementId::BigProfit10k));

        // Profit 24_999 does NOT unlock BigProfit10k; 25_000 DOES.
        t.record_delivery(24_999.9, 100);
        assert!(!t.store().unlocked.contains(&AchievementId::BigProfit10k));
        let u_25k = t.record_delivery(25_000.0, 100);
        assert!(u_25k.contains(&AchievementId::BigProfit10k));
        assert!(t.store().unlocked.contains(&AchievementId::Cash50k));

        // Negative / sub-dollar earnings do not add to total_earned.
        let before = t.store().total_earned;
        t.record_delivery(0.5, 100);
        t.record_delivery(-500.0, 100);
        assert_eq!(t.store().total_earned, before);

        // Push deliveries to 100 and earned to 1_000_000.
        for _ in 0..95 {
            t.record_delivery(10_500.0, 100);
        }
        assert!(t.store().unlocked.contains(&AchievementId::Deliver10));
        assert!(t.store().unlocked.contains(&AchievementId::Deliver50));
        assert!(t.store().unlocked.contains(&AchievementId::Deliver100));
        assert!(t.store().unlocked.contains(&AchievementId::Cash250k));
        assert!(t.store().unlocked.contains(&AchievementId::Cash500k));
        assert!(t.store().unlocked.contains(&AchievementId::Cash1m));

        // 3. Pentium destroyed.
        assert!(
            t.record_order_lost(true)
                .contains(&AchievementId::PentiumDestroyed)
        );

        // 4. Max cash & peak cash stat.
        assert!(t.record_load_state_changed(99_999.9).is_empty());
        assert!(
            t.record_load_state_changed(100_000.0)
                .contains(&AchievementId::MaxCash)
        );
        assert_eq!(t.store().peak_cash, 100_000);

        // 5. Diamond run: carrying orders blocks unlock; empty approach >= 100 m unlocks.
        assert!(t.record_node_passed(1141, 1500.0, 1).is_empty());
        assert!(t.record_node_passed(0, 0.0, 1).is_empty());
        assert!(!t.store().unlocked.contains(&AchievementId::DiamondRun));
        assert!(t.record_node_passed(1141, 1500.0, 0).is_empty());
        assert!(t.record_node_passed(696, 1300.0, 0).is_empty());
        assert!(
            t.record_node_passed(2, 50.0, 0)
                .contains(&AchievementId::DiamondRun)
        );

        // 6. Speed 88 mph (>= 142 km/h, <= 100 m/s).
        assert!(t.record_speed_mps(105.0).is_empty()); // implausible spike rejected
        assert!(t.record_speed_mps(39.0).is_empty()); // 140.4 km/h
        assert!(
            t.record_speed_mps(40.0)
                .contains(&AchievementId::Speed88Mph)
        );

        // 7. Remaining single events.
        assert!(
            t.record_tanker_explosion()
                .contains(&AchievementId::TankerBoom)
        );
        assert!(
            t.record_used_car_serviced()
                .contains(&AchievementId::UsedCarServiced)
        );
        assert!(
            t.record_vehicle_purchased("peterbilt379")
                .contains(&AchievementId::BuyPeterbilt)
        );
        assert!(
            t.record_vehicle_purchased("gazelle1c_van")
                .contains(&AchievementId::BuyGazelle1c)
        );
        assert!(t.record_race_won().contains(&AchievementId::RaceWon));
        assert!(t.record_career_won(Some("Kamaz")).is_empty());
        assert!(
            t.record_career_won(Some("zil133"))
                .contains(&AchievementId::MonopolyOnZil)
        );
        assert!(
            t.record_mafia_bribe()
                .contains(&AchievementId::MafiaPaidOff)
        );

        assert_eq!(
            t.store().unlocked.len(),
            31,
            "all 31 achievements must be unlocked"
        );
    }

    #[test]
    fn trip_faults_and_suppression_prevent_unearned_unlocks() {
        let mut t = AchievementTracker::default();

        // Fine, competitor arrival, and damage prevent LawAbiding / DeliverAsLeader / PerfectTrip.
        t.record_cargo_loaded(false, 1);
        t.record_competitor_arrived();
        t.record_event_banner(10); // speeding fine
        t.record_cargo_damaged();
        let u = t.record_delivery(500.0, 85);
        assert!(!u.contains(&AchievementId::DeliverAsLeader));
        assert!(!u.contains(&AchievementId::PerfectTrip));
        assert!(!u.contains(&AchievementId::LawAbiding));

        // Aborted trip clears tracked flag so a subsequent delivery cannot award clean-trip achievements.
        t.record_cargo_loaded(false, 1);
        t.record_trip_aborted();
        let u2 = t.record_delivery(500.0, 100);
        assert!(!u2.contains(&AchievementId::DeliverAsLeader));
        assert!(!u2.contains(&AchievementId::PerfectTrip));
        assert!(!u2.contains(&AchievementId::LawAbiding));

        // Replay and cheat suppression block unlocks and stat mutations.
        let before = t.store().clone();
        t.set_suppression(true, false);
        assert!(t.record_race_won().is_empty());
        assert!(t.record_cargo_loaded(true, 3).is_empty());
        assert_eq!(t.store(), &before);

        t.set_suppression(false, false);
        t.mark_cheat_tainted();
        assert!(t.record_mafia_bribe().is_empty());
        assert_eq!(t.store(), &before);

        // Clean run reset lifts cheat taint when continuous cheats are off.
        t.reset_run_state(false);
        assert!(!t.is_suppressed());
        assert!(
            t.record_mafia_bribe()
                .contains(&AchievementId::MafiaPaidOff)
        );
    }

    #[test]
    fn toast_queue_animates_sequentially_and_draws_localized_commands() {
        let mut t = AchievementTracker::default();
        t.record_cargo_loaded(true, 2); // unlocks NewGame, PickupFirst, TwoOrders
        assert_eq!(t.queued_toast_count(), 3);

        // Slide-in phase
        t.tick_toasts(0.10);
        let ru = t.active_toast_view(true).expect("active toast");
        assert_eq!(ru.header, "ДОСТИЖЕНИЕ ОТКРЫТО");
        assert!(ru.slide_t > 0.0 && ru.slide_t < 1.0);
        assert!(ru.alpha > 0.0 && ru.alpha < 1.0);

        let en = t.active_toast_view(false).expect("active toast");
        assert_eq!(en.header, "ACHIEVEMENT UNLOCKED");

        // Render onto FullViewport draw list
        let mut dl = UiDrawList::new(LogicalCanvas::full_viewport(1920, 1080), false);
        draw_achievement_toast(&mut dl, 1920.0, 1080.0, &ru);
        assert!(
            dl.commands
                .iter()
                .any(|c| matches!(c, UiDrawCmd::Text { font: UiFontId::Mono8x16, text, .. } if text == "ДОСТИЖЕНИЕ ОТКРЫТО"))
        );

        // Advance past total duration to move to second toast.
        let first_id = ru.id;
        for _ in 0..55 {
            t.tick_toasts(0.1);
        }
        assert_eq!(t.queued_toast_count(), 2);
        assert_ne!(
            t.active_toast_view(false).expect("second toast").id,
            first_id
        );
    }

    #[test]
    fn locale_detection_settings_roundtrip_and_controller_screen_gating() {
        use crate::controller::UiController;
        use crate::economy::{EconomyDialog, EndGameMode};
        use crate::hud::HudSnapshot;
        use crate::menus::UiScreen;
        use crate::mess::MessTable;
        use crate::openkor_settings::OpenKorSettings;
        use openkor_formats::cp1251::encode_cp1251;

        // 1. MessTable::is_russian distinguishes Cyrillic vs ASCII English tables.
        let ru_mess = MessTable::parse_bytes(&encode_cp1251("\"Тест\"\n\"ПОЗИЦИЯ\"\n"));
        let en_mess = MessTable::parse_bytes(b"\"Test\"\n\"POSITION\"\n");
        assert!(ru_mess.is_russian());
        assert!(!en_mess.is_russian());

        // 2. OpenKorSettings `[HUD] achievement_toasts` defaults true and round-trips false.
        let mut settings = OpenKorSettings::default();
        assert!(settings.achievement_toasts);
        settings.achievement_toasts = false;
        let encoded = settings.encode_ini();
        assert!(encoded.contains("achievement_toasts=0"));
        let reparsed = OpenKorSettings::parse_openkor_ini(encoded.as_bytes());
        assert!(!reparsed.achievement_toasts);

        // 3. UiController::build_draw_list renders toast on InGame & EndGame, skips MainMenu & Photo Mode & disabled toggle.
        let mut tracker = AchievementTracker::default();
        tracker.record_career_won(Some("Zil133"));
        tracker.tick_toasts(0.5);
        let toast_view = tracker.active_toast_view(true).expect("toast view");

        let mut snap = HudSnapshot {
            active_achievement_toast: Some(toast_view),
            ..HudSnapshot::default()
        };

        let mut ui = UiController::default();
        let has_toast = |dl: &UiDrawList| {
            dl.commands.iter().any(|c| {
                matches!(c, UiDrawCmd::Text { font: UiFontId::Mono8x16, text, .. } if text == "ДОСТИЖЕНИЕ ОТКРЫТО")
            })
        };

        // Front-end 800x600 MainMenu must NOT emit FullViewport toast.
        ui.screen = UiScreen::MainMenu {
            selected_ring: 0,
            notice: None,
        };
        assert!(!has_toast(&ui.build_draw_list(1920, 1080, &snap)));

        // InGame renders toast.
        ui.screen = UiScreen::InGame;
        assert!(has_toast(&ui.build_draw_list(1920, 1080, &snap)));

        // EndGame (BackWin) renders toast.
        ui.economy = Some(EconomyDialog::EndGame {
            mode: EndGameMode::PlayerWin,
            selected: 0,
        });
        assert!(has_toast(&ui.build_draw_list(1920, 1080, &snap)));

        // Photo Mode suppresses toast cleanly.
        ui.economy = None;
        snap.photo_mode_active = true;
        assert!(!has_toast(&ui.build_draw_list(1920, 1080, &snap)));

        // Disabled `[HUD] achievement_toasts = false` suppresses toast cleanly.
        snap.photo_mode_active = false;
        ui.options.openkor.achievement_toasts = false;
        assert!(!has_toast(&ui.build_draw_list(1920, 1080, &snap)));
    }

    #[test]
    fn unreadable_achievements_ini_locks_persistence_read_only_and_never_clobbers() {
        use openkor_vfs::{VfsDirEntry, VfsError, VfsMetadata};
        use std::sync::atomic::{AtomicBool, Ordering};

        struct LockedReadVfs {
            wrote: AtomicBool,
        }
        impl Vfs for LockedReadVfs {
            fn read(&self, path: &str) -> Result<Vec<u8>, VfsError> {
                Err(VfsError::Io(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    path,
                )))
            }
            fn write(&self, _path: &str, _data: &[u8]) -> Result<(), VfsError> {
                self.wrote.store(true, Ordering::SeqCst);
                Ok(())
            }
            fn write_atomic(&self, _path: &str, _data: &[u8]) -> Result<(), VfsError> {
                self.wrote.store(true, Ordering::SeqCst);
                Ok(())
            }
            fn stat(&self, path: &str) -> Result<VfsMetadata, VfsError> {
                Err(VfsError::NotFound(path.to_owned()))
            }
            fn list_dir(&self, _path: &str) -> Result<Vec<VfsDirEntry>, VfsError> {
                Ok(Vec::new())
            }
            fn create_dir_all(&self, _path: &str) -> Result<(), VfsError> {
                Ok(())
            }
            fn remove_file(&self, _path: &str) -> Result<(), VfsError> {
                Ok(())
            }
        }

        let vfs = LockedReadVfs {
            wrote: AtomicBool::new(false),
        };
        let (mut tracker, err) = AchievementTracker::load_from_vfs_checked(&vfs);
        assert!(err.is_some());
        assert!(tracker.is_read_only_persistence());
        assert!(tracker.record_race_won().contains(&AchievementId::RaceWon));
        assert!(!tracker.flush_if_dirty(&vfs).expect("skip write"));
        assert!(
            !vfs.wrote.load(Ordering::SeqCst),
            "read-only tracker must never overwrite an unreadable achievements.ini"
        );
    }

    #[test]
    fn sync_events_emit_gameplay_deltas_while_external_snapshot_merges_silently() {
        let mut tracker = AchievementTracker::default();

        // Gameplay delivery emits exact AddStat + Unlock deltas.
        let unlocked = tracker.record_delivery(12_000.0, 100);
        assert!(unlocked.contains(&AchievementId::DeliverFirst));
        assert!(unlocked.contains(&AchievementId::BigProfit5k));
        let events = tracker.drain_sync_events();
        assert_eq!(
            events,
            vec![
                AchievementSyncEvent::AddStat {
                    stat: AchievementStatId::Deliveries,
                    delta: 1,
                },
                AchievementSyncEvent::Unlock(AchievementId::DeliverFirst),
                AchievementSyncEvent::AddStat {
                    stat: AchievementStatId::TotalEarned,
                    delta: 12_000,
                },
                AchievementSyncEvent::Unlock(AchievementId::BigProfit5k),
            ]
        );
        assert!(tracker.drain_sync_events().is_empty());

        // Raise peak cash emits RaiseStat + Unlock(MaxCash).
        let _ = tracker.record_load_state_changed(125_000.0);
        assert_eq!(
            tracker.drain_sync_events(),
            vec![
                AchievementSyncEvent::RaiseStat {
                    stat: AchievementStatId::PeakCash,
                    value: 125_000,
                },
                AchievementSyncEvent::Unlock(AchievementId::MaxCash),
            ]
        );

        // Drain existing HUD toasts before merging an external snapshot.
        while tracker.active_toast_view(true).is_some() {
            tracker.tick_toasts(TOAST_TOTAL_SECS);
        }
        let mut fresh = AchievementTracker::default();
        assert!(fresh.merge_external_snapshot(
            &[AchievementId::Speed88Mph, AchievementId::DiamondRun],
            &[
                (AchievementStatId::Deliveries, 47),
                (AchievementStatId::Pickups, -5),
            ],
        ));
        assert!(fresh.is_dirty());
        assert_eq!(fresh.store().stat(AchievementStatId::Deliveries), 47);
        assert_eq!(fresh.store().stat(AchievementStatId::Pickups), 0);
        assert!(fresh.store().unlocked.contains(&AchievementId::Speed88Mph));
        assert!(fresh.store().unlocked.contains(&AchievementId::DiamondRun));
        assert!(
            fresh.store().unlocked.contains(&AchievementId::Deliver10),
            "raising stat_deliveries to 47 must also mark DeliverFirst/Deliver10 unlocked locally"
        );
        assert!(
            fresh.active_toast_view(true).is_none(),
            "external merge must never enqueue HUD toasts"
        );
        assert!(
            fresh.drain_sync_events().is_empty(),
            "external merge must never echo outbound sync events"
        );
        // speed_awarded and diamond_run.awarded stay latched so repeat triggers stay silent.
        assert!(fresh.record_speed_mps(50.0).is_empty());
        assert!(fresh.record_node_passed(1141, 500.0, 0).is_empty());
        assert!(fresh.record_node_passed(0, 0.0, 0).is_empty());

        // Merging identical or lower values reports unchanged.
        assert!(!fresh.merge_external_snapshot(
            &[AchievementId::Speed88Mph],
            &[(AchievementStatId::Deliveries, 40)],
        ));
        assert_eq!(
            AchievementStatId::from_key("STAT_DELIVERIES"),
            Some(AchievementStatId::Deliveries)
        );
        assert_eq!(AchievementStatId::from_key("unknown"), None);
    }
}
