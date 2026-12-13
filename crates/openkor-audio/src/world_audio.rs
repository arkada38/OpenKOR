//! Pure-Rust live world audio presenter (`WorldAudioPresenter`) driving [`AudioEngine`]
//! and [`SoundBank`] for player engine loops, weather ambience, bounded one-shot SFX,
//! and retail `MUSIC/track*.mp3` playback (`#![forbid(unsafe_code)]`, Stage `4d-2a`).

use std::collections::VecDeque;

use openkor_vfs::Vfs;

use crate::mixer::{DEFAULT_SAMPLE_RATE, MusicState};
use crate::sound_bank::{PcmSample, SoundBank};
use crate::{AudioConfig, AudioEngine, AudioError};

/// Maximum concurrent general one-shot voices allocated by [`WorldAudioPresenter`], leaving
/// headroom inside `MixerCore`'s 64-voice pool (20 loops + 11 hit slots + 3 AI horns + 1 police radio + 24 one-shots = 59 <= 64).
const MAX_ONESHOT_VOICES: usize = 24;
/// Retail 11 dedicated reusable vehicle collision slots (`g_vn6d1d54[0..11]`, `vehicle.cpp:3711-3724`).
const HIT_SLOT_COUNT: usize = 11;
const _: () = assert!(20 + HIT_SLOT_COUNT + 3 + 1 + MAX_ONESHOT_VOICES <= crate::MAX_VOICES);

/// Spatialized parameters for one nearby AI traffic engine voice (`extcarSound`, `DEV-009`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrafficEngineVoiceInput {
    pub gain: f32,
    pub pan_mb: i32,
    pub freq: i32,
}

impl Default for TrafficEngineVoiceInput {
    fn default() -> Self {
        Self {
            gain: 0.0,
            pan_mb: 0,
            freq: 1000,
        }
    }
}

/// Continuous per-frame simulation audio state fed into [`WorldAudioPresenter::update`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WorldAudioFrameInput {
    pub has_player_vehicle: bool,
    pub is_light_car: bool,
    pub engine_running: bool,
    /// Engine shutoff fade multiplier in `[0.0, 1.0]` (`1.0` normal running, ramps to `0.0` in state 3).
    pub engine_fade_scale: f32,
    /// Engine shutoff spool-down loop gain (`stop_engSound`, `engine_state == 3`).
    pub engine_shutoff_gain: f32,
    /// DirectSound stereo pan (`-10_000..=10_000` mB) for player engine and mechanical sounds
    /// (`0` in cab view; spatialized from camera to player engine/cab in external views).
    pub player_engine_pan_mb: i32,
    /// Distance attenuation multiplier in `[0.0, 1.0]` for player engine and mechanical sounds
    /// (`1.0` in cab view; 3D range-attenuated in external / Free Cam views, `vehicle.cpp:3204-3424`).
    pub player_engine_atten: f32,
    /// Normalized engine RPM (`0.0` idle .. `1.0` redline, may slightly exceed `1.0`).
    pub rpm_norm: f32,
    /// Throttle demand in `[0.0, 1.0]`.
    pub throttle: f32,
    /// Forward speed magnitude in m/s (`>= 0.0`).
    pub speed_mps: f32,
    pub braking: bool,
    /// Lateral/longitudinal tire skid intensity in `[0.0, 1.0]`.
    pub skid: f32,
    pub rain_intensity: f32,
    pub wind_level: f32,
    pub police_siren_near: f32,
    /// DirectSound stereo pan (`[-10000, 10000]`) for the nearest pursuing police siren.
    pub siren_pan_mb: i32,
    /// Two independent nearby AI traffic engine voices (`extcarSound`, `DEV-009`).
    pub traffic_engines: [TrafficEngineVoiceInput; 2],
    /// Nearby police helicopter rotor spatialized gain/pan/Doppler (`helicopterSound`).
    pub copter_rotor_gain: f32,
    pub copter_rotor_pan_mb: i32,
    pub copter_rotor_freq: i32,
    /// Continuous coastal sea surf ambient intensity in `[0.0, 1.0]` (`seaSound`).
    pub sea_ambient_level: f32,
    /// Continuous water/puddle drive-through splash intensity in `[0.0, 1.0]` (`splashSound`).
    pub water_splash_level: f32,
    /// Continuous worn-steering / wheel-wobble squeal (`squeakSound`, `cab_steer_wear_15512`).
    pub steer_squeal_gain: f32,
    pub steer_squeal_freq: i32,
    /// Continuous off-road gravel / loose-surface tire roll intensity in `[0.0, 1.0]`.
    pub gravel_level: f32,
    /// DirectSound stereo pan (`-10_000..=10_000` mB) for gravel tire contact.
    pub gravel_pan_mb: i32,
    /// Continuous player horn key held (`Controls_ActionState(21) && !cab_tipped`).
    pub horn_active: bool,
    /// Retail horn variant (`0 = carhornSound`, `1 = hornSound`, `2 = hornupgrSound`).
    pub horn_kind: u8,
    /// Linear gain in `[0.0, 1.0]` for player horn (`1.0` in cab, 3D `15 m` spatialized outside).
    pub horn_gain: f32,
    /// DirectSound stereo pan (`[-10000, 10000]`) for player horn (`-602` left-biased in cab,
    /// matching retail `Sound_Play(snd, 1.0, 0.5, 0)`, or 3D spatialized outside).
    pub horn_pan_mb: i32,
    /// Retail gated antiradar tone (`Vehicle_Sounds`, `vehicle.cpp:3285-3309`): active on the ON
    /// half-cycle and stopped immediately on the OFF half-cycle (`antiradarSound`).
    pub radar_beep_active: bool,
    /// Linear gain in `[0.0, 1.0]` for `antiradarSound` (`1.0` in cab, `0.5` outside; SFX bus volume scales the mixer).
    pub radar_beep_gain: f32,
    /// Retail frame-gated `RadioPanel::pb1284` (`emptytankSound`) continuous loop gain:
    /// `0.6` for HUD warnings (detached trailer 10 s timer, `fuel < 0.02`, off-road `80..100 m`),
    /// `1.0` for F3 illegal cargo alarm, `0.0` when inactive (`helicopter.cpp:2080, 5542-5626`).
    pub empty_tank_warn_gain: f32,
    /// Retail frame-gated start-lights countdown tone (`alarmSound`):
    /// loops while yellow/countdown light `selected_36 == 2` and stops immediately on OFF ticks.
    pub start_light_beep_active: bool,
    /// B3D Kind 25 ambient waterfall emitter (`wa_fallSound`, `ENV/ch.b3d`).
    pub waterfall_gain: f32,
    pub waterfall_pan_mb: i32,
    /// B3D Kind 25 ring-race crowd applause emitter (`applauseSound`, `ENV/dr.b3d`).
    pub applause_gain: f32,
    pub applause_pan_mb: i32,
}

impl Default for WorldAudioFrameInput {
    fn default() -> Self {
        Self {
            has_player_vehicle: false,
            is_light_car: false,
            engine_running: false,
            engine_fade_scale: 1.0,
            engine_shutoff_gain: 0.0,
            player_engine_pan_mb: 0,
            player_engine_atten: 1.0,
            rpm_norm: 0.0,
            throttle: 0.0,
            speed_mps: 0.0,
            braking: false,
            skid: 0.0,
            rain_intensity: 0.0,
            wind_level: 0.0,
            police_siren_near: 0.0,
            siren_pan_mb: 0,
            traffic_engines: [TrafficEngineVoiceInput::default(); 2],
            copter_rotor_gain: 0.0,
            copter_rotor_pan_mb: 0,
            copter_rotor_freq: 1000,
            sea_ambient_level: 0.0,
            water_splash_level: 0.0,
            steer_squeal_gain: 0.0,
            steer_squeal_freq: 1000,
            gravel_level: 0.0,
            gravel_pan_mb: 0,
            horn_active: false,
            horn_kind: 0,
            horn_gain: 1.0,
            horn_pan_mb: 0,
            radar_beep_active: false,
            radar_beep_gain: 0.0,
            empty_tank_warn_gain: 0.0,
            start_light_beep_active: false,
            waterfall_gain: 0.0,
            waterfall_pan_mb: 0,
            applause_gain: 0.0,
            applause_pan_mb: 0,
        }
    }
}

/// Discrete vehicle or world one-shot sound event triggered via [`WorldAudioPresenter::trigger_event`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WorldAudioEvent {
    Repair {
        volume: f32,
    },
    StartLightBeep,
    StartLightGo,
    FlipWarning,
    WheelScrape {
        speed: f32,
    },
    GearShift {
        auto_gearbox: bool,
    },
    Crash {
        intensity: f32,
    },
    /// Retail 11-slot vehicle collision sound (`g_vn6d1d54[0..11]`, `src/truck/vehicle.cpp:3711-3724`).
    VehicleHitSlot {
        slot: usize,
        strength: f32,
        pan_mb: i32,
    },
    /// Roadside tree/wood impact or snap (`breakSound` / `hit_signSound`).
    TreeCrash {
        strength: f32,
    },
    /// Retail `Radio_Update` pager message notification (`pagerSound`, `helicopter.cpp:4140-4150`).
    PagerMessage,
    /// Retail heavy-truck pneumatic brake apply / idle hiss (`pss2Sound`, `vehicle.cpp:3726-3740`).
    AirBrakeApply,
    /// Retail heavy-truck pneumatic brake release hiss (`pssSound`, `vehicle.cpp:3726-3740`).
    AirBrakeRelease,
    /// Retail windshield wiper stroke (`wipersSound`, gain `0.6f`, `helicopter.cpp:3982`).
    Wipers,
    /// Retail cargo order loaded (`orderSound`).
    OrderLoaded,
    /// Retail cargo order forfeited/dropped (`order1Sound`, `world_objects.cpp:4222`).
    OrderDropped,
    /// Retail gas station refuel pump (`refuelSound`).
    Refuel,
    /// Retail delivery/license ovation (`ovationSound`).
    Ovation,
    /// Retail victory fanfare (`youwinSound`).
    YouWin,
    /// Retail defeat/wrecked/bankrupt stinger (`youlostSound`).
    YouLost,
    /// Retail police radio warning 1 (`police_01Sound`).
    PoliceRadio1,
    /// Retail police radio warning 2 (`police_02Sound`).
    PoliceRadio2,
    Thunder,
    /// Engine starter crank (`start0Sound`, `engine_state == 1` with fuel > 0).
    StarterCrank,
    /// Empty-fuel dry starter crank (`startglochSound`, `engine_state == 1` with fuel == 0).
    StarterDryCrank,
    /// Tire puncture blowout (`pss2Sound` / `pssSound`, `puncture_21008`).
    TirePuncture,
    /// Engine breakdown cough (`kriakSound`, `random_step_21004`).
    BreakdownCough,
    /// `F6` camera screenshot shutter (`photoSound`).
    CameraShutter,
    /// Retail `RadioPanel::pb1284` warning beep (`emptytankSound`: fuel < 0.02, trailer lost, turn/contraband).
    EmptyTankWarn,
    /// Retail order deadline timeout stinger (`timeoutSound` `kind == 13`).
    OrderTimeout,
    /// Retail fire extinguisher activation (`shieldSound`, `CarEffect_End`).
    FireExtinguisher,
    /// Retail burning wreck/tanker secondary pop (`blowgazstation0Sound` / `blowgazstation1Sound`)
    /// attenuated by distance-based `volume` in `(0.0, 1.0]`.
    WreckPop {
        variant: u8,
        volume: f32,
    },
}

/// Converts a linear gain in `[0.0, 1.0]` to DirectSound millibels (`[-10000, 0]`).
#[inline]
#[must_use]
pub fn linear_to_millibels(gain: f32) -> i32 {
    if !gain.is_finite() || gain <= 0.0001 {
        return -10_000;
    }
    if gain >= 1.0 {
        return 0;
    }
    ((2000.0 * f64::from(gain).log10()).round() as i32).clamp(-10_000, 0)
}

/// Retail `MusicRecord` `Filter1` (length `4`) + anti-repeat weights (`Music_PickNext`,
/// `src/engine/scene_audio.cpp:135-138, 728-763`).
#[derive(Debug, Clone, Copy)]
struct MusicTrackWeight {
    /// Exponential/windowed moving average mirroring `Filter1` (`len = 4`).
    filter_val: f64,
    /// Selection weight `d40` in `[0.0, 1.0]` (initialized to `1.0`).
    weight: f64,
    /// Squared filter output `d48` updated after each track pick.
    score_sq: f64,
}

impl Default for MusicTrackWeight {
    fn default() -> Self {
        Self {
            filter_val: 0.0,
            weight: 1.0,
            score_sq: 0.0,
        }
    }
}

impl MusicTrackWeight {
    fn update_filter(&mut self, sample: f64) -> f64 {
        // Retail `Filter1::update` with `len = 4`: `y = (3 * y + x) / 4`.
        self.filter_val = (3.0 * self.filter_val + sample) * 0.25;
        self.filter_val
    }
}

/// Live pure-Rust world audio presenter bridging `NativeWorldHost` simulation snapshots
/// to [`AudioEngine`] (`cpal` + `symphonia` or deterministic `silent` mode).
pub struct WorldAudioPresenter {
    engine: AudioEngine,
    bank: SoundBank,
    silent: bool,
    muted: bool,
    music_enabled: bool,
    music_started: bool,
    music_volume: f64,
    sfx_gain: f32,
    engine_gain: f32,
    skid_gain: f32,
    music_tracks: Vec<String>,
    music_weights: Vec<MusicTrackWeight>,
    current_track_idx: usize,
    music_shuffle: bool,
    music_shuffle_rng: u32,
    last_player_engine_pan_mb: i32,
    last_player_engine_atten: f32,
    engine_idle_voice: Option<u32>,
    engine_full_voice: Option<u32>,
    engine_is_light: bool,
    wind_voice: Option<u32>,
    rain_voice: Option<u32>,
    brake_voice: Option<u32>,
    siren_voice: Option<u32>,
    gravel_voice: Option<u32>,
    radar_voice: Option<u32>,
    empty_tank_voice: Option<u32>,
    start_light_voice: Option<u32>,
    traffic_voices: [Option<u32>; 2],
    copter_voice: Option<u32>,
    sea_voice: Option<u32>,
    splash_voice: Option<u32>,
    steer_squeal_voice: Option<u32>,
    shutoff_voice: Option<u32>,
    waterfall_voice: Option<u32>,
    applause_voice: Option<u32>,
    horn_voice: Option<(u8, u32)>,
    /// Dedicated reusable voices for AI traffic horns (`0` = `carhornSound`, `1` = `hornSound`,
    /// `2` = `hornupgrSound`), mirroring retail's 3 `VehicleGlobals` horn `Sound` objects so
    /// 60 Hz AI honking never floods `oneshot_voices` or evicts long speech clips.
    ai_horn_voices: [Option<u32>; 3],
    /// Dedicated voice for police radio speech (`police_01Sound` / `police_02Sound`) so ambient
    /// one-shots never cut off the announcement mid-sentence.
    police_radio_voice: Option<u32>,
    /// Dedicated reusable voices for retail collision slots `0..11` so crash/scrape spam never
    /// evicts gas-station explosions or mission/event one-shots from `oneshot_voices`.
    hit_slot_voices: [Option<u32>; HIT_SLOT_COUNT],
    oneshot_voices: VecDeque<u32>,
    hit_slot0_cycle: usize,
}

impl WorldAudioPresenter {
    /// Initializes a [`WorldAudioPresenter`] with explicit [`AudioConfig`].
    pub fn init(config: AudioConfig) -> Result<Self, AudioError> {
        let engine = AudioEngine::new();
        engine.init(config)?;
        Ok(Self {
            engine,
            bank: SoundBank::new(),
            silent: config.silent,
            muted: false,
            music_enabled: true,
            music_started: false,
            music_volume: 0.45,
            sfx_gain: 1.0,
            engine_gain: 1.0,
            skid_gain: 1.0,
            music_tracks: Vec::new(),
            music_weights: Vec::new(),
            current_track_idx: 0,
            music_shuffle: false,
            music_shuffle_rng: 0x5EED_1234,
            last_player_engine_pan_mb: 0,
            last_player_engine_atten: 1.0,
            engine_idle_voice: None,
            engine_full_voice: None,
            engine_is_light: false,
            wind_voice: None,
            rain_voice: None,
            brake_voice: None,
            siren_voice: None,
            gravel_voice: None,
            radar_voice: None,
            empty_tank_voice: None,
            start_light_voice: None,
            traffic_voices: [None; 2],
            copter_voice: None,
            sea_voice: None,
            splash_voice: None,
            steer_squeal_voice: None,
            shutoff_voice: None,
            waterfall_voice: None,
            applause_voice: None,
            horn_voice: None,
            ai_horn_voices: [None; 3],
            police_radio_voice: None,
            hit_slot_voices: [None; HIT_SLOT_COUNT],
            oneshot_voices: VecDeque::with_capacity(MAX_ONESHOT_VOICES),
            hit_slot0_cycle: 0,
        })
    }

    /// Initializes interactive OS audio when `!force_silent`, automatically falling back to
    /// deterministic `silent` mode if no OS audio device can be opened.
    #[must_use]
    pub fn init_with_silent_fallback(sample_rate: u32, force_silent: bool) -> Self {
        let rate = if sample_rate > 0 {
            sample_rate
        } else {
            DEFAULT_SAMPLE_RATE
        };
        if !force_silent {
            match Self::init(AudioConfig {
                sample_rate: rate,
                silent: false,
            }) {
                Ok(p) => return p,
                Err(err) => {
                    log::warn!(
                        "openkor-audio: interactive audio unavailable ({err}); falling back to silent mode"
                    );
                }
            }
        }
        Self::init(AudioConfig {
            sample_rate: rate,
            silent: true,
        })
        .unwrap_or_else(|_| unreachable!("silent AudioEngine::init is infallible"))
    }

    #[must_use]
    pub fn is_silent(&self) -> bool {
        self.silent
    }

    #[must_use]
    pub fn is_muted(&self) -> bool {
        self.muted
    }

    #[must_use]
    pub fn is_music_enabled(&self) -> bool {
        self.music_enabled
    }

    #[must_use]
    pub fn bank(&self) -> &SoundBank {
        &self.bank
    }

    #[must_use]
    pub fn engine(&self) -> &AudioEngine {
        &self.engine
    }

    #[must_use]
    pub fn active_oneshot_slots(&self) -> usize {
        self.oneshot_voices.len()
    }

    #[must_use]
    pub fn active_hit_slot_voices(&self) -> usize {
        self.hit_slot_voices.iter().filter(|v| v.is_some()).count()
    }

    #[inline]
    fn effective_music_volume(&self) -> f64 {
        if self.muted || !self.music_enabled {
            0.0
        } else {
            // Retail `Music_SetVolume` : `sfxvol * midivol * 0.0001`.
            (f64::from(self.sfx_gain) * self.music_volume).clamp(0.0, 1.0)
        }
    }

    /// Sets the 4 retail ESC Sound slider gains (`BackEscSnd.txr`: `sfx`, `music`, `engine`, `skid`,
    /// each clamped to `0.0..=1.0`).
    pub fn set_channel_volumes(&mut self, sfx: f32, music: f32, engine: f32, skid: f32) {
        self.sfx_gain = sfx.clamp(0.0, 1.0);
        self.music_volume = f64::from(music.clamp(0.0, 1.0));
        self.engine_gain = engine.clamp(0.0, 1.0);
        self.skid_gain = skid.clamp(0.0, 1.0);
        if !self.muted {
            self.engine.set_master_volume(self.sfx_gain);
            self.engine.music_set_volume(self.effective_music_volume());
        }
    }

    /// Returns `(sfx_gain, music_volume as f32, engine_gain, skid_gain)`.
    #[must_use]
    pub fn channel_volumes(&self) -> (f32, f32, f32, f32) {
        (
            self.sfx_gain,
            self.music_volume as f32,
            self.engine_gain,
            self.skid_gain,
        )
    }

    /// Replaces the loaded [`SoundBank`] (useful in unit tests or custom packs) and resets loop voices.
    pub fn set_sound_bank(&mut self, bank: SoundBank) {
        self.free_loop_voices();
        self.bank = bank;
    }

    /// Loads `SOUNDFILES`/`SOUNDS` from a retail `.res` pack (typically `"COMMON/COMMON.RES"`).
    pub fn load_common_sounds(
        &mut self,
        vfs: &dyn Vfs,
        res_path: &str,
    ) -> Result<usize, AudioError> {
        let bank = SoundBank::load_from_res_vfs(vfs, res_path)?;
        let count = bank.sample_count();
        self.set_sound_bank(bank);
        Ok(count)
    }

    /// Discovers retail `MUSIC/track01l.mp3..track12l.mp3` AND any custom user `.mp3` files under
    /// `MUSIC/` through [`Vfs`] in deterministic sorted order.
    pub fn discover_music_tracks(&mut self, vfs: &dyn Vfs) -> usize {
        self.discover_music_tracks_with_dir(vfs, None)
    }

    /// Discovers soundtrack audio files (`.mp3`, `.wav` — matching compiled `symphonia` codecs)
    /// honoring an optional `TRUCK.INI [INSTALL] music` directory first before falling back to `"MUSIC"`.
    pub fn discover_music_tracks_with_dir(
        &mut self,
        vfs: &dyn Vfs,
        custom_dir: Option<&str>,
    ) -> usize {
        self.music_tracks.clear();
        self.music_weights.clear();
        let mut seen_lower: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        let is_supported_audio = |name: &str| {
            let lower = name.to_ascii_lowercase();
            lower.ends_with(".mp3") || lower.ends_with(".wav")
        };
        let scan_dir =
            |dir: &str, tracks: &mut Vec<String>, seen: &mut std::collections::BTreeSet<String>| {
                let clean = dir.trim().trim_matches(['/', '\\']);
                if clean.is_empty() {
                    return;
                }
                for idx in 1..=12u32 {
                    let path = format!("{clean}/track{idx:02}l.mp3");
                    if vfs.stat(&path).is_ok() && seen.insert(path.to_ascii_lowercase()) {
                        tracks.push(path);
                    }
                }
                if let Ok(entries) = vfs.list_dir(clean) {
                    let mut custom: Vec<String> = entries
                        .into_iter()
                        .filter(|e| !e.is_dir && is_supported_audio(&e.name))
                        .map(|e| format!("{clean}/{}", e.name))
                        .filter(|p| seen.insert(p.to_ascii_lowercase()))
                        .collect();
                    custom.sort_by_key(|a| a.to_ascii_lowercase());
                    tracks.extend(custom);
                }
            };
        if let Some(dir) = custom_dir {
            scan_dir(dir, &mut self.music_tracks, &mut seen_lower);
        }
        if self.music_tracks.is_empty() {
            scan_dir("MUSIC", &mut self.music_tracks, &mut seen_lower);
        }
        self.music_weights
            .resize(self.music_tracks.len(), MusicTrackWeight::default());
        self.current_track_idx = 0;
        self.music_tracks.len()
    }

    /// Returns the discovered soundtrack paths (retail + custom user MP3s).
    #[must_use]
    pub fn music_tracks(&self) -> &[String] {
        &self.music_tracks
    }

    #[must_use]
    pub fn is_music_shuffle(&self) -> bool {
        self.music_shuffle
    }

    pub fn set_music_shuffle(&mut self, shuffle: bool) {
        self.music_shuffle = shuffle;
    }

    pub fn toggle_music_shuffle(&mut self) -> bool {
        self.music_shuffle = !self.music_shuffle;
        self.music_shuffle
    }

    /// Starts streaming the current soundtrack entry if tracks were discovered and music is enabled,
    /// skipping corrupt or unreadable entries until a valid track opens.
    pub fn start_music(&mut self, vfs: &dyn Vfs) -> bool {
        if !self.music_enabled || self.music_tracks.is_empty() {
            return false;
        }
        let n = self.music_tracks.len();
        let start = self.current_track_idx % n;
        for offset in 0..n {
            let idx = (start + offset) % n;
            let path = self.music_tracks[idx].clone();
            match self.engine.open_music_vfs(vfs, &path) {
                Ok(()) => {
                    self.current_track_idx = idx;
                    self.engine.music_set_volume(self.effective_music_volume());
                    let ok = self.engine.music_play();
                    self.music_started = ok;
                    return ok;
                }
                Err(err) => {
                    log::warn!("openkor-audio: skipping unreadable music track {path}: {err}");
                }
            }
        }
        self.music_started = false;
        false
    }

    /// Retail `Music_PickNext` (`scene_audio.cpp:728-763`) `Filter1`-weighted anti-repeat selection.
    fn pick_next_shuffle_index(&mut self) -> usize {
        let n = self.music_tracks.len();
        if n <= 1 {
            return 0;
        }
        if self.music_weights.len() != n {
            self.music_weights.resize(n, MusicTrackWeight::default());
        }
        // Exclude the currently playing track from immediate re-selection (even on the very first
        // skip before its Filter1 weight has been updated) while keeping retail Filter1 weighting
        // across all other tracks (`Music_PickNext`, `scene_audio.cpp:728-763`).
        let total: f64 = self
            .music_weights
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != self.current_track_idx)
            .map(|(_, w)| w.weight)
            .sum();
        self.music_shuffle_rng = self
            .music_shuffle_rng
            .wrapping_mul(214_013)
            .wrapping_add(2_531_011);
        let u = f64::from((self.music_shuffle_rng >> 16) & 0x7FFF) / 32_768.0;
        let pick = if total > 1e-9 {
            let target = u * total;
            let mut acc = 0.0;
            let mut chosen = (self.current_track_idx + 1) % n;
            for (i, w) in self.music_weights.iter().enumerate() {
                if i == self.current_track_idx || w.weight <= 0.0 {
                    continue;
                }
                if target >= acc && target <= acc + w.weight {
                    chosen = i;
                    break;
                }
                acc += w.weight;
            }
            chosen
        } else {
            (self.current_track_idx + 1) % n
        };
        for (i, w) in self.music_weights.iter_mut().enumerate() {
            let f = w.update_filter(if i == pick { 1.0 } else { 0.0 });
            w.score_sq = f * f;
        }
        let mx = self
            .music_weights
            .iter()
            .map(|w| w.score_sq)
            .fold(0.0_f64, f64::max);
        if mx > 1e-9 {
            for w in &mut self.music_weights {
                w.weight = ((mx - w.score_sq) / mx).max(0.0);
            }
        } else {
            for w in &mut self.music_weights {
                w.weight = 1.0;
            }
        }
        pick
    }

    /// Advances to the next soundtrack track (sequential or retail `Filter1`-weighted anti-repeat
    /// shuffle) and starts playback.
    pub fn next_music_track(&mut self, vfs: &dyn Vfs) -> bool {
        if self.music_tracks.is_empty() {
            return false;
        }
        let n = self.music_tracks.len();
        if self.music_shuffle && n > 1 {
            self.current_track_idx = self.pick_next_shuffle_index();
        } else {
            self.current_track_idx = (self.current_track_idx + 1) % n;
        }
        self.music_enabled = true;
        self.start_music(vfs)
    }

    /// Returns whether a music track is currently actively playing.
    #[must_use]
    pub fn is_music_started(&self) -> bool {
        self.music_started
    }

    /// Stops soundtrack playback without disabling the user's music preference
    /// (used when returning to the front-end menu, matching retail).
    pub fn stop_music(&mut self) {
        self.music_started = false;
        self.engine.music_stop();
    }

    /// Sets the user's music-enabled preference without starting playback (used on front-end
    /// menus so soundtrack playback only starts once world simulation begins, matching retail).
    pub fn set_music_enabled(&mut self, enabled: bool) {
        self.music_enabled = enabled;
        if !enabled {
            self.music_started = false;
            self.engine.music_stop();
        }
    }

    /// Toggles soundtrack playback on/off.
    pub fn toggle_music(&mut self, vfs: &dyn Vfs) -> bool {
        self.music_enabled = !self.music_enabled;
        if self.music_enabled {
            self.start_music(vfs);
        } else {
            self.music_started = false;
            self.engine.music_stop();
        }
        self.music_enabled
    }

    /// Toggles master audio mute on/off (returns new `muted` state).
    pub fn toggle_mute(&mut self) -> bool {
        self.muted = !self.muted;
        self.engine
            .set_master_volume(if self.muted { 0.0 } else { self.sfx_gain });
        self.engine.music_set_volume(self.effective_music_volume());
        self.muted
    }

    /// Pauses audio playback (Android `Suspended` lifecycle hook).
    pub fn pause(&self) -> Result<(), AudioError> {
        self.engine.pause()
    }

    /// Resumes audio playback (Android `Resumed` lifecycle hook).
    pub fn resume(&self) -> Result<(), AudioError> {
        self.engine.resume()
    }

    /// Updates the current frame's external-camera player mechanical stereo pan (`0` in cab view)
    /// ahead of [`Self::trigger_event`] calls so same-frame gear/brake/starter cues use fresh pan.
    pub fn set_player_engine_pan_mb(&mut self, pan_mb: i32) {
        self.last_player_engine_pan_mb = pan_mb.clamp(-10_000, 10_000);
    }

    /// Updates both stereo pan (`-10_000..=10_000` mB) and 3D distance attenuation (`0.0..=1.0`)
    /// for same-frame player mechanical one-shots (`GearShift`, `AirBrake*`, `Starter*`, etc.).
    pub fn set_player_engine_spatial(&mut self, pan_mb: i32, atten: f32) {
        self.last_player_engine_pan_mb = pan_mb.clamp(-10_000, 10_000);
        self.last_player_engine_atten = if atten.is_finite() {
            atten.clamp(0.0, 1.0)
        } else {
            1.0
        };
    }

    /// Triggers a discrete one-shot sound event using the bounded `MAX_ONESHOT_VOICES` ring.
    pub fn trigger_event(&mut self, event: WorldAudioEvent) {
        let (aliases, gain, freq_ratio): (&[&str], f32, i32) = match event {
            WorldAudioEvent::Repair { volume } => (&["repairSound"], volume.clamp(0.1, 1.0), 1000),
            WorldAudioEvent::StartLightBeep => (&["alarmSound"], 1.0, 1000),
            WorldAudioEvent::StartLightGo => (&["alarmSound"], 1.0, 1000),
            // Retail `PlayerView_Frame` : `Sound_PlayVolume(0.3f)`
            // where slot 11 is `explosSound` and `s386 = 0.5` -> `0.3 * 0.5 = 0.15`.
            WorldAudioEvent::FlipWarning => (&["explosSound"], 0.15, 1000),
            WorldAudioEvent::WheelScrape { speed } => {
                if !speed.is_finite() || speed.abs() < 2.0 {
                    return;
                }
                let g = ((speed.abs() - 2.0) / 25.0).clamp(0.05, 0.55);
                (&["stonesSound", "squeakSound"], g, 1000)
            }
            WorldAudioEvent::GearShift { auto_gearbox } => {
                // Retail `Vehicle_Sounds` (`vehicle.cpp:3338`): `0.3` auto / `0.5` manual * `engvol`.
                let base = if auto_gearbox { 0.3 } else { 0.5 };
                (&["gearSound"], base * self.engine_gain, 1000)
            }
            WorldAudioEvent::Crash { intensity } => {
                let g = intensity.clamp(0.2, 1.0);
                if g > 0.75 {
                    (&["crash9Sound", "crash4aSound", "crash2Sound"], g, 1000)
                } else {
                    (&["crash2Sound", "crash4aSound"], g, 1000)
                }
            }
            WorldAudioEvent::VehicleHitSlot {
                slot,
                strength,
                pan_mb,
            } => {
                if !strength.is_finite() || strength <= 0.01 {
                    return;
                }
                let g = strength.clamp(0.01, 1.0);
                let aliases: &[&str] = match slot {
                    0 => {
                        let pick = self.hit_slot0_cycle % 3;
                        self.hit_slot0_cycle = self.hit_slot0_cycle.wrapping_add(1);
                        match pick {
                            0 => &["hit_gluh_fSound", "crash2Sound", "hitSound"],
                            1 => &["hit_gluh_mSound", "crash2Sound", "hitSound"],
                            _ => &["hit_gluh_rSound", "crash2Sound", "hitSound"],
                        }
                    }
                    1 => &["hit_gluh_mSound", "crash2Sound", "hitSound"],
                    2 => &["hit_gluh_rSound", "crash2Sound", "hitSound"],
                    3 => &["hit_gluh_squeakSound", "squeakSound", "hitSound"],
                    4 => &["hit_def1Sound", "crash4aSound", "hitSound"],
                    5 => &["hit_def2Sound", "crash9Sound", "crash4aSound"],
                    6 => &["hit_def_faraSound", "breakSound", "crash2Sound"],
                    7 => &["hit_suspensionSound", "shakeSound", "hitSound"],
                    8 => &["hit_signSound", "hitSound", "crash2Sound"],
                    9 => &["hit_ironpillarSound", "hitmeSound", "crash4aSound"],
                    10 => &["hit_bulletSound", "hitmeSound", "hitSound"],
                    _ => &["crash2Sound", "hitSound"],
                };
                if let Some(sample) = aliases.iter().find_map(|a| self.bank.get(a)).cloned() {
                    if slot < HIT_SLOT_COUNT {
                        self.play_hit_slot_voice(slot, &sample, g, pan_mb, 1000);
                    } else {
                        self.play_oneshot_spatial(&sample, g, pan_mb, 1000);
                    }
                }
                return;
            }
            WorldAudioEvent::TreeCrash { strength } => {
                if !strength.is_finite() || strength <= 0.01 {
                    return;
                }
                let g = strength.clamp(0.25, 1.0);
                // Never use `breakSound` here — retail `snd\break.wav` is the 3.5 s tire brake screech.
                (&["hit_signSound", "hit_gluh_fSound"], g, 1000)
            }
            WorldAudioEvent::PagerMessage => (&["pagerSound"], 0.20, 1000),
            WorldAudioEvent::AirBrakeApply => (&["pss2Sound"], 1.0 * self.engine_gain, 1000),
            WorldAudioEvent::AirBrakeRelease => (&["pssSound"], 1.0 * self.engine_gain, 1000),
            WorldAudioEvent::Wipers => (&["wipersSound", "wipers"], 0.60, 1000),
            WorldAudioEvent::OrderLoaded => (&["orderSound"], 0.50, 1000),
            WorldAudioEvent::OrderDropped => (&["order1Sound"], 0.50, 1000),
            WorldAudioEvent::Refuel => (&["refuelSound"], 0.70, 1000),
            WorldAudioEvent::Ovation => (&["ovationSound"], 1.0, 1000),
            WorldAudioEvent::YouWin => (&["youwinSound"], 1.0, 1000),
            WorldAudioEvent::YouLost => (&["youlostSound"], 1.0, 1000),
            WorldAudioEvent::PoliceRadio1 => (&["police_01Sound"], 1.0, 1000),
            WorldAudioEvent::PoliceRadio2 => (&["police_02Sound"], 1.0, 1000),
            WorldAudioEvent::Thunder => (&["thunderSound"], 0.80, 1000),
            WorldAudioEvent::StarterCrank => {
                (&["start0Sound", "startSound"], 1.0 * self.engine_gain, 1000)
            }
            WorldAudioEvent::StarterDryCrank => (
                &["startglochSound", "start0Sound"],
                1.0 * self.engine_gain,
                1000,
            ),
            WorldAudioEvent::TirePuncture => {
                (&["pss2Sound", "pssSound"], 1.0 * self.engine_gain, 1000)
            }
            WorldAudioEvent::BreakdownCough => (
                &["kriakSound"],
                (2.0 * self.engine_gain).clamp(0.0, 1.0),
                1000,
            ),
            WorldAudioEvent::CameraShutter => (&["photoSound"], 0.95, 1000),
            WorldAudioEvent::EmptyTankWarn => (&["emptytankSound", "pagerSound"], 0.60, 1000),
            WorldAudioEvent::OrderTimeout => (&["timeoutSound", "order1Sound"], 1.0, 1000),
            WorldAudioEvent::FireExtinguisher => (&["shieldSound", "pssSound"], 0.50, 1000),
            WorldAudioEvent::WreckPop { variant, volume } => {
                if !volume.is_finite() || volume <= 0.01 {
                    return;
                }
                let aliases: &[&str] = if variant % 2 == 0 {
                    &[
                        "blowgazstation0Sound",
                        "blowgazstation1Sound",
                        "blowkapot3Sound",
                    ]
                } else {
                    &[
                        "blowgazstation1Sound",
                        "blowgazstation0Sound",
                        "blowkapot3Sound",
                    ]
                };
                (
                    aliases,
                    (volume.clamp(0.0, 1.0) * 0.80).clamp(0.05, 0.80),
                    1000,
                )
            }
        };
        let Some(sample) = aliases.iter().find_map(|a| self.bank.get(a)).cloned() else {
            return;
        };
        let (pan_mb, eff_gain) = match event {
            WorldAudioEvent::GearShift { .. }
            | WorldAudioEvent::AirBrakeApply
            | WorldAudioEvent::AirBrakeRelease
            | WorldAudioEvent::StarterCrank
            | WorldAudioEvent::StarterDryCrank
            | WorldAudioEvent::TirePuncture
            | WorldAudioEvent::BreakdownCough => (
                self.last_player_engine_pan_mb,
                gain * self.last_player_engine_atten,
            ),
            _ => (0, gain),
        };
        if !eff_gain.is_finite() || eff_gain <= 0.01 {
            return;
        }
        if matches!(
            event,
            WorldAudioEvent::PoliceRadio1 | WorldAudioEvent::PoliceRadio2
        ) {
            self.play_police_radio(&sample, eff_gain.clamp(0.0, 1.0), freq_ratio);
            return;
        }
        self.play_oneshot_spatial(&sample, eff_gain.clamp(0.0, 1.0), pan_mb, freq_ratio);
    }

    /// Plays or updates one of the 3 dedicated retail AI traffic horn voices (`0` = `carhornSound`,
    /// `1` = `hornSound`, `2` = `hornupgrSound`) without consuming the shared one-shot ring.
    pub fn trigger_ai_horn(&mut self, horn_kind: u8, gain: f32, pan_mb: i32) {
        if !gain.is_finite() || gain <= 0.01 {
            return;
        }
        let slot = usize::from(horn_kind.min(2));
        let eff_gain = gain.clamp(0.0, 1.0);
        let pan = pan_mb.clamp(-10_000, 10_000);
        if let Some(id) = self.ai_horn_voices[slot] {
            if self.engine.voice_is_playing(id) {
                self.engine.voice_set_pan(id, pan);
                self.engine
                    .voice_set_volume(id, linear_to_millibels(eff_gain));
                return;
            }
            self.engine.voice_free(id);
            self.ai_horn_voices[slot] = None;
        }
        let alias = match slot {
            2 => "hornupgrSound",
            1 => "hornSound",
            _ => "carhornSound",
        };
        let Some(sample) = self.bank.get(alias).cloned() else {
            return;
        };
        if let Ok(id) = self
            .engine
            .voice_alloc(sample.format, &sample.pcm_data, false)
        {
            self.engine.voice_set_frequency(id, 1000);
            self.engine.voice_set_pan(id, pan);
            self.engine
                .voice_set_volume(id, linear_to_millibels(eff_gain));
            self.engine.voice_play(id, false);
            self.ai_horn_voices[slot] = Some(id);
        }
    }

    fn play_police_radio(&mut self, sample: &PcmSample, gain: f32, freq_ratio: i32) {
        if let Some(prev) = self.police_radio_voice.take() {
            self.engine.voice_free(prev);
        }
        if let Ok(id) = self
            .engine
            .voice_alloc(sample.format, &sample.pcm_data, false)
        {
            self.engine.voice_set_frequency(id, freq_ratio);
            self.engine.voice_set_pan(id, 0);
            self.engine.voice_set_volume(id, linear_to_millibels(gain));
            self.engine.voice_play(id, false);
            self.police_radio_voice = Some(id);
        }
    }

    /// Plays an arbitrary retail `.res` sound alias centered at `gain` in `[0.0, 1.0]`.
    pub fn trigger_named_sfx(&mut self, alias: &str, gain: f32) -> bool {
        self.trigger_named_sfx_spatial(alias, gain, 0, 1000)
    }

    /// Plays an arbitrary retail `.res` sound alias with 3D stereo pan (`pan_mb` in `[-10000, 10000]`)
    /// and Doppler/pitch ratio (`freq_ratio`, `1000 = 1.0x`). Returns `true` when found and started.
    pub fn trigger_named_sfx_spatial(
        &mut self,
        alias: &str,
        gain: f32,
        pan_mb: i32,
        freq_ratio: i32,
    ) -> bool {
        let Some(sample) = self.bank.get(alias).cloned() else {
            return false;
        };
        self.play_oneshot_spatial(
            &sample,
            gain.clamp(0.02, 1.0),
            pan_mb.clamp(-10_000, 10_000),
            freq_ratio.clamp(400, 2200),
        );
        true
    }

    /// Updates continuous engine, weather ambience, brake, siren, and music state for the current frame.
    pub fn update(&mut self, vfs: Option<&dyn Vfs>, input: &WorldAudioFrameInput) {
        self.engine.try_recover_stream();
        let player_pan_mb = input.player_engine_pan_mb.clamp(-10_000, 10_000);
        let player_atten = if input.player_engine_atten.is_finite() {
            input.player_engine_atten.clamp(0.0, 1.0)
        } else {
            1.0
        };
        self.last_player_engine_pan_mb = player_pan_mb;
        self.last_player_engine_atten = player_atten;
        if input.has_player_vehicle && input.engine_running {
            self.ensure_engine_voices(input.is_light_car);
            // Retail `Vehicle_SoundUpdate` (`src/truck/vehicle.cpp:3403-3424`):
            // `k804 = rpm_20968 / torque_rpm_20976`, crossfading `idle` + `full` loops.
            let k804 = if input.rpm_norm.is_finite() {
                input.rpm_norm.clamp(0.0, 2.0)
            } else {
                0.0
            };
            let throttle = if input.throttle.is_finite() {
                input.throttle.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let fade_scale = if input.engine_fade_scale.is_finite() {
                input.engine_fade_scale.clamp(0.0, 1.0)
            } else {
                1.0
            };
            let rpm = (throttle + k804).clamp(0.0, 1.0);
            let rest = 1.0 - rpm;
            let idle_gain = (((k804.sqrt() * 0.1).min(1.0) * rpm + rest * (throttle * 0.4 + 0.2))
                * self.engine_gain
                * fade_scale
                * player_atten)
                .clamp(0.0, 1.0);
            let idle_pitch =
                ((k804 * 0.8 + 0.2) * rpm + rest * (k804 * 0.2 + 0.8)).clamp(0.45, 2.2);
            let r = rpm.sqrt();
            let full_gain =
                ((throttle * 0.3 + 0.7) * r * 0.5 * self.engine_gain * fade_scale * player_atten)
                    .clamp(0.0, 1.0);
            let full_pitch = (r * k804 * 0.8 + 0.2).clamp(0.45, 2.2);

            let idle_freq = (idle_pitch * 1000.0).round() as i32;
            let full_freq = (full_pitch * 1000.0).round() as i32;

            if let Some(id) = self.engine_idle_voice {
                if idle_gain > 0.005 {
                    self.engine.voice_set_frequency(id, idle_freq);
                    self.engine
                        .voice_set_volume(id, linear_to_millibels(idle_gain));
                    self.engine.voice_set_pan(id, player_pan_mb);
                    if !self.engine.voice_is_playing(id) {
                        self.engine.voice_play(id, true);
                    }
                } else {
                    self.engine.voice_stop(id);
                }
            }
            if let Some(id) = self.engine_full_voice {
                if full_gain > 0.005 {
                    self.engine.voice_set_frequency(id, full_freq);
                    self.engine
                        .voice_set_volume(id, linear_to_millibels(full_gain));
                    self.engine.voice_set_pan(id, player_pan_mb);
                    if !self.engine.voice_is_playing(id) {
                        self.engine.voice_play(id, true);
                    }
                } else {
                    self.engine.voice_stop(id);
                }
            }
        } else {
            if let Some(id) = self.engine_idle_voice {
                self.engine.voice_stop(id);
            }
            if let Some(id) = self.engine_full_voice {
                self.engine.voice_stop(id);
            }
        }

        // Retail tire skid loop (`Vehicle_Sounds`, `vehicle.cpp:3426-3427`): `breakSound` plays
        // strictly from `skid_21036 * skivol` (no synthetic brake-without-skid screech).
        let skid_gain = if input.has_player_vehicle && input.skid.is_finite() && input.skid > 0.0 {
            (input.skid.clamp(0.0, 1.0) * self.skid_gain).clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.update_loop_voice("brake", &["breakSound", "squeakSound"], skid_gain, 1000);

        // Retail weather wind & rain loops (`Weather_Frame`, `weather.cpp:1621-1626`): direct
        // `wind_sound_vol` and `cricket_sound_vol` (no artificial speed rush or extra 0.45 cut).
        let wind_gain = if input.wind_level.is_finite() {
            input.wind_level.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.update_loop_voice("wind", &["windSound"], wind_gain, 1000);

        let rain_gain = if input.rain_intensity.is_finite() {
            input.rain_intensity.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.update_loop_voice("rain", &["rainSound"], rain_gain, 1000);

        // Engine shutoff spool-down (`stop_engSound`, `engine_state == 3`).
        let shutoff_gain = if input.has_player_vehicle {
            (input.engine_shutoff_gain.clamp(0.0, 1.0) * self.engine_gain * player_atten)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.update_loop_voice_spatial(
            "shutoff",
            &["stop_engSound"],
            shutoff_gain,
            player_pan_mb,
            1000,
        );

        // Nearby police siren loop (`policeSound`) with 3D stereo pan.
        let siren_gain = (input.police_siren_near.clamp(0.0, 1.0) * 0.65).clamp(0.0, 0.65);
        self.update_loop_voice_spatial(
            "siren",
            &["policeSound"],
            siren_gain,
            input.siren_pan_mb,
            1000,
        );

        // Nearby AI traffic engine loops (`extcarSound`, `DEV-009`: 2 independent voices).
        for (idx, slot_name) in [(0, "traffic_0"), (1, "traffic_1")] {
            let te = input.traffic_engines[idx];
            let traffic_gain = (te.gain.clamp(0.0, 1.0) * 0.65).clamp(0.0, 0.65);
            self.update_loop_voice_spatial(
                slot_name,
                &["extcarSound"],
                traffic_gain,
                te.pan_mb,
                te.freq,
            );
        }

        // Nearby police helicopter rotor loop (`helicopterSound`) with 3D pan & Doppler.
        let copter_gain = (input.copter_rotor_gain.clamp(0.0, 1.0) * 0.85).clamp(0.0, 0.85);
        self.update_loop_voice_spatial(
            "copter",
            &["helicopterSound"],
            copter_gain,
            input.copter_rotor_pan_mb,
            input.copter_rotor_freq,
        );

        // Coastal sea surf ambience (`seaSound`) & water/puddle splash (`splashSound`).
        let sea_gain = (input.sea_ambient_level.clamp(0.0, 1.0) * 0.55).clamp(0.0, 0.55);
        self.update_loop_voice_spatial("sea", &["seaSound"], sea_gain, 0, 1000);

        let splash_gain = (input.water_splash_level.clamp(0.0, 1.0) * 0.65).clamp(0.0, 0.65);
        self.update_loop_voice_spatial(
            "splash",
            &["splashSound", "wa_fallSound"],
            splash_gain,
            0,
            1000,
        );

        // Worn steering / wheel wobble squeal (`squeakSound`, `cab_steer_wear_15512`, scaled by `engvol`).
        let squeal_gain = if input.has_player_vehicle {
            (input.steer_squeal_gain.clamp(0.0, 1.0) * 0.55 * self.engine_gain).clamp(0.0, 0.55)
        } else {
            0.0
        };
        self.update_loop_voice_spatial(
            "steer_squeal",
            &["squeakSound"],
            squeal_gain,
            player_pan_mb,
            input.steer_squeal_freq,
        );

        // B3D Kind 25 ambient world emitters (`wa_fallSound` in `ch`, `applauseSound` in `dr`).
        let wf_gain = (input.waterfall_gain.clamp(0.0, 1.0) * 0.70).clamp(0.0, 0.70);
        self.update_loop_voice_spatial(
            "waterfall",
            &["wa_fallSound"],
            wf_gain,
            input.waterfall_pan_mb,
            1000,
        );
        let ap_gain = (input.applause_gain.clamp(0.0, 1.0) * 0.70).clamp(0.0, 0.70);
        self.update_loop_voice_spatial(
            "applause",
            &["applauseSound"],
            ap_gain,
            input.applause_pan_mb,
            1000,
        );

        // Off-road gravel/sand/dirt tire loop (`stonesSound`, `vehicle.cpp:3601-3615`, `s386 = 0.5`).
        let gravel_gain = (input.gravel_level.clamp(0.0, 1.0) * 0.50).clamp(0.0, 0.50);
        self.update_loop_voice_spatial(
            "gravel",
            &["stonesSound"],
            gravel_gain,
            input.gravel_pan_mb,
            1000,
        );

        // Continuous looping horn while action 21 is held (`Vehicle_Sounds`, `vehicle.cpp:3651-3657`).
        self.update_horn_loop(
            input.has_player_vehicle && input.horn_active,
            input.horn_kind,
            input.horn_gain,
            input.horn_pan_mb,
        );

        // Retail frame-gated antiradar beep (`Vehicle_Sounds`, `vehicle.cpp:3305-3309` +
        // `Sound_Frame` `scene_audio.cpp:252-257`): stops immediately on the first OFF frame.
        let radar_gain = if input.has_player_vehicle && input.radar_beep_active {
            input.radar_beep_gain.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.update_loop_voice("radar", &["antiradarSound", "hornSound"], radar_gain, 1000);

        // Retail frame-gated HUD warning loop (`RadioPanel::pb1284` -> `emptytankSound`):
        // trailer detached (10 s), low fuel (< 0.02), off-road (80..100 m), or F3 illegal cargo.
        let empty_tank_gain = if input.empty_tank_warn_gain.is_finite() {
            input.empty_tank_warn_gain.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.update_loop_voice("empty_tank", &["emptytankSound"], empty_tank_gain, 1000);

        // Retail frame-gated start-lights countdown beep (`alarmSound`).
        let start_light_gain = if input.start_light_beep_active {
            1.0
        } else {
            0.0
        };
        self.update_loop_voice("start_light", &["alarmSound"], start_light_gain, 1000);

        // Auto-advance playlist when current track transitions Playing -> Stopped.
        if self.music_enabled
            && self.music_started
            && !self.music_tracks.is_empty()
            && self.engine.music_get_state() == MusicState::Stopped
            && let Some(fs) = vfs
        {
            self.next_music_track(fs);
        }
    }

    /// Stops and frees all allocated voices and shuts down [`AudioEngine`].
    pub fn shutdown(&mut self) {
        self.music_started = false;
        self.free_loop_voices();
        while let Some(id) = self.oneshot_voices.pop_front() {
            self.engine.voice_free(id);
        }
        self.engine.shutdown();
    }

    fn ensure_engine_voices(&mut self, is_light_car: bool) {
        if self.engine_idle_voice.is_some() && self.engine_is_light == is_light_car {
            return;
        }
        if let Some(id) = self.engine_idle_voice.take() {
            self.engine.voice_free(id);
        }
        if let Some(id) = self.engine_full_voice.take() {
            self.engine.voice_free(id);
        }
        self.engine_is_light = is_light_car;

        let (idle_aliases, full_aliases): (&[&str], &[&str]) = if is_light_car {
            (
                &["jidleSound", "idlesSound", "jidle", "idleSound", "idle"],
                &["jfullSound", "fullsSound", "jfull", "fullSound", "full"],
            )
        } else {
            (
                &["idleSound", "idle", "jidleSound", "jidle"],
                &["fullSound", "full", "jfullSound", "jfull"],
            )
        };
        if let Some(sample) = idle_aliases.iter().find_map(|a| self.bank.get(a)).cloned() {
            self.engine_idle_voice = self
                .engine
                .voice_alloc(sample.format, &sample.pcm_data, true)
                .ok();
        }
        if let Some(sample) = full_aliases.iter().find_map(|a| self.bank.get(a)).cloned() {
            self.engine_full_voice = self
                .engine
                .voice_alloc(sample.format, &sample.pcm_data, true)
                .ok();
        }
    }

    fn update_loop_voice(&mut self, slot_name: &str, aliases: &[&str], gain: f32, freq: i32) {
        self.update_loop_voice_spatial(slot_name, aliases, gain, 0, freq);
    }

    fn update_loop_voice_spatial(
        &mut self,
        slot_name: &str,
        aliases: &[&str],
        gain: f32,
        pan_mb: i32,
        freq: i32,
    ) {
        let slot = match slot_name {
            "wind" => &mut self.wind_voice,
            "rain" => &mut self.rain_voice,
            "brake" => &mut self.brake_voice,
            "siren" => &mut self.siren_voice,
            "gravel" => &mut self.gravel_voice,
            "radar" => &mut self.radar_voice,
            "empty_tank" => &mut self.empty_tank_voice,
            "start_light" => &mut self.start_light_voice,
            "traffic_0" => &mut self.traffic_voices[0],
            "traffic_1" => &mut self.traffic_voices[1],
            "copter" => &mut self.copter_voice,
            "sea" => &mut self.sea_voice,
            "splash" => &mut self.splash_voice,
            "steer_squeal" => &mut self.steer_squeal_voice,
            "shutoff" => &mut self.shutoff_voice,
            "waterfall" => &mut self.waterfall_voice,
            "applause" => &mut self.applause_voice,
            _ => return,
        };
        if gain <= 0.01 {
            if let Some(id) = *slot {
                self.engine.voice_stop(id);
            }
            return;
        }
        if slot.is_none()
            && let Some(sample) = aliases.iter().find_map(|a| self.bank.get(a))
            && let Ok(id) = self
                .engine
                .voice_alloc(sample.format, &sample.pcm_data, true)
        {
            *slot = Some(id);
        }
        if let Some(id) = *slot {
            self.engine.voice_set_frequency(id, freq.clamp(400, 2200));
            self.engine.voice_set_pan(id, pan_mb.clamp(-10_000, 10_000));
            self.engine.voice_set_volume(id, linear_to_millibels(gain));
            if !self.engine.voice_is_playing(id) {
                self.engine.voice_play(id, true);
            }
        }
    }

    /// Reuses the dedicated slot voice for `VehicleHitSlot` (`g_vn6d1d54[0..11]`), preventing
    /// rapid collision spam from evicting explosion/mission voices in `oneshot_voices`.
    fn play_hit_slot_voice(
        &mut self,
        slot: usize,
        sample: &PcmSample,
        gain: f32,
        pan_mb: i32,
        freq_ratio: i32,
    ) {
        if let Some(prev) = self.hit_slot_voices[slot].take() {
            self.engine.voice_free(prev);
        }
        if let Ok(id) = self
            .engine
            .voice_alloc(sample.format, &sample.pcm_data, false)
        {
            self.engine.voice_set_frequency(id, freq_ratio);
            self.engine.voice_set_pan(id, pan_mb.clamp(-10_000, 10_000));
            self.engine.voice_set_volume(id, linear_to_millibels(gain));
            self.engine.voice_play(id, false);
            self.hit_slot_voices[slot] = Some(id);
        }
    }

    fn play_oneshot_spatial(
        &mut self,
        sample: &PcmSample,
        gain: f32,
        pan_mb: i32,
        freq_ratio: i32,
    ) {
        // Reclaim finished one-shot slots first so stopped sounds never accumulate.
        let mut i = 0;
        while i < self.oneshot_voices.len() {
            let id = self.oneshot_voices[i];
            if !self.engine.voice_is_playing(id) {
                self.oneshot_voices.remove(i);
                self.engine.voice_free(id);
            } else {
                i += 1;
            }
        }
        // Enforce bounded ring capacity (critical in `silent` mode where mixer never ticks).
        while self.oneshot_voices.len() >= MAX_ONESHOT_VOICES {
            if let Some(oldest) = self.oneshot_voices.pop_front() {
                self.engine.voice_free(oldest);
            }
        }
        if let Ok(id) = self
            .engine
            .voice_alloc(sample.format, &sample.pcm_data, false)
        {
            self.engine.voice_set_frequency(id, freq_ratio);
            self.engine.voice_set_pan(id, pan_mb.clamp(-10_000, 10_000));
            self.engine.voice_set_volume(id, linear_to_millibels(gain));
            self.engine.voice_play(id, false);
            self.oneshot_voices.push_back(id);
        }
    }

    fn update_horn_loop(&mut self, active: bool, kind: u8, gain: f32, pan_mb: i32) {
        let eff_gain = if gain.is_finite() {
            gain.clamp(0.0, 1.0)
        } else {
            0.0
        };
        if !active || eff_gain <= 0.01 {
            if let Some((_, id)) = self.horn_voice {
                self.engine.voice_stop(id);
            }
            return;
        }
        if let Some((cur_kind, id)) = self.horn_voice
            && cur_kind != kind
        {
            self.engine.voice_free(id);
            self.horn_voice = None;
        }
        if self.horn_voice.is_none() {
            let aliases: &[&str] = match kind {
                2 => &["hornupgrSound", "hornSound", "carhornSound"],
                1 => &["hornSound", "carhornSound", "hornupgrSound"],
                _ => &["carhornSound", "hornSound", "hornupgrSound"],
            };
            if let Some(sample) = aliases.iter().find_map(|a| self.bank.get(a))
                && let Ok(id) = self
                    .engine
                    .voice_alloc(sample.format, &sample.pcm_data, true)
            {
                self.horn_voice = Some((kind, id));
            }
        }
        if let Some((_, id)) = self.horn_voice {
            self.engine.voice_set_frequency(id, 1000);
            self.engine.voice_set_pan(id, pan_mb.clamp(-10_000, 10_000));
            self.engine
                .voice_set_volume(id, linear_to_millibels(eff_gain));
            if !self.engine.voice_is_playing(id) {
                self.engine.voice_play(id, true);
            }
        }
    }

    fn free_loop_voices(&mut self) {
        if let Some((_, id)) = self.horn_voice.take() {
            self.engine.voice_free(id);
        }
        for horn_slot in &mut self.ai_horn_voices {
            if let Some(id) = horn_slot.take() {
                self.engine.voice_free(id);
            }
        }
        if let Some(id) = self.police_radio_voice.take() {
            self.engine.voice_free(id);
        }
        for hit_slot in &mut self.hit_slot_voices {
            if let Some(id) = hit_slot.take() {
                self.engine.voice_free(id);
            }
        }
        let [t0, t1] = &mut self.traffic_voices;
        for slot in [
            &mut self.engine_idle_voice,
            &mut self.engine_full_voice,
            &mut self.wind_voice,
            &mut self.rain_voice,
            &mut self.brake_voice,
            &mut self.siren_voice,
            &mut self.gravel_voice,
            &mut self.radar_voice,
            &mut self.empty_tank_voice,
            &mut self.start_light_voice,
            t0,
            t1,
            &mut self.copter_voice,
            &mut self.sea_voice,
            &mut self.splash_voice,
            &mut self.steer_squeal_voice,
            &mut self.shutoff_voice,
            &mut self.waterfall_voice,
            &mut self.applause_voice,
        ] {
            if let Some(id) = slot.take() {
                self.engine.voice_free(id);
            }
        }
    }
}

/// Spatializes a retail B3D Kind 25 sound source (`wa_fallSound`, `applauseSound`,
/// `CopSiren` `policeSound` `40..400 m`) with exact linear `[dist_lo, dist_hi]` attenuation and
/// DirectSound stereo pan relative to `listener`.
#[must_use]
pub fn spatialize_kind25_sound(
    listener: &crate::scene_audio::AudioListener,
    world_pos: [f32; 3],
    dist_lo: f32,
    dist_hi: f32,
    volume: f32,
) -> crate::scene_audio::SpatialMix {
    let dx = world_pos[0] - listener.pos[0];
    let dy = world_pos[1] - listener.pos[1];
    let dz = world_pos[2] - listener.pos[2];
    let d = (dx * dx + dy * dy + dz * dz).sqrt();
    let lo = dist_lo.max(1.0);
    let hi = dist_hi.max(lo + 1.0);
    if !d.is_finite() || d >= hi || volume <= 0.0 {
        return crate::scene_audio::SpatialMix::SILENT;
    }
    let atten = if d <= lo {
        1.0
    } else {
        ((hi - d) / (hi - lo)).clamp(0.0, 1.0)
    };
    let gain = (atten * volume.clamp(0.0, 1.0)).clamp(0.0, 1.0);
    // Pass `d.max(1.0)` as `range` so `spatialize_point` never short-circuits pan to center
    // when `d >= 100 * dist_lo` while linear Kind 25 attenuation is still audible.
    let sm = crate::scene_audio::spatialize_point(listener, world_pos, [0.0; 3], d.max(1.0), 1.0);
    crate::scene_audio::SpatialMix {
        gain,
        volume_mb: linear_to_millibels(gain),
        pan_mb: sm.pan_mb,
        freq_ratio: 1000,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sound_bank::tests::build_test_wav;

    fn sample_bank() -> SoundBank {
        let mut bank = SoundBank::new();
        let wav = build_test_wav(1, 22_050, 8, &[128; 256]);
        let pcm = crate::sound_bank::parse_wav_pcm(&wav).unwrap();
        for name in [
            "idleSound",
            "fullSound",
            "jidleSound",
            "jfullSound",
            "hornSound",
            "gearSound",
            "repairSound",
            "alarmSound",
            "breakSound",
            "crash2Sound",
            "stonesSound",
            "windSound",
            "rainSound",
            "thunderSound",
            "policeSound",
            "emptytankSound",
            "explosSound",
        ] {
            bank.insert_alias(name, pcm.clone());
        }
        bank
    }

    #[test]
    fn world_audio_presenter_survives_120_silent_frames_and_bounded_oneshots() {
        let mut presenter = WorldAudioPresenter::init_with_silent_fallback(44_100, true);
        assert!(presenter.is_silent());
        presenter.set_sound_bank(sample_bank());

        for frame in 0..120u32 {
            let t = (frame as f32) / 120.0;
            presenter.update(
                None,
                &WorldAudioFrameInput {
                    has_player_vehicle: true,
                    is_light_car: frame >= 60,
                    engine_running: true,
                    rpm_norm: 0.2 + t * 0.9,
                    throttle: t,
                    speed_mps: t * 30.0,
                    braking: frame % 20 == 0,
                    skid: if frame % 20 == 0 { 0.5 } else { 0.0 },
                    rain_intensity: 0.4,
                    wind_level: 0.3,
                    police_siren_near: if frame > 80 { 0.5 } else { 0.0 },
                    gravel_level: if frame % 30 == 0 { 0.5 } else { 0.0 },
                    ..WorldAudioFrameInput::default()
                },
            );
            presenter.trigger_event(WorldAudioEvent::GearShift {
                auto_gearbox: false,
            });
            presenter.trigger_event(WorldAudioEvent::Repair { volume: 0.4 });
            presenter.trigger_event(WorldAudioEvent::StartLightBeep);
            presenter.trigger_event(WorldAudioEvent::StartLightGo);
            presenter.trigger_event(WorldAudioEvent::WheelScrape { speed: 15.0 });
            presenter.trigger_event(WorldAudioEvent::Crash { intensity: 0.8 });
            presenter.trigger_event(WorldAudioEvent::Thunder);

            // Ring buffer MUST stay bounded (never hitting MAX_VOICES = 64 in silent mode).
            assert!(presenter.active_oneshot_slots() <= MAX_ONESHOT_VOICES);
        }

        assert!(presenter.toggle_mute());
        assert!(!presenter.toggle_mute());
        presenter.pause().unwrap();
        assert!(presenter.engine().is_paused());
        presenter.resume().unwrap();
        assert!(!presenter.engine().is_paused());
        presenter.shutdown();
        assert_eq!(presenter.active_oneshot_slots(), 0);
    }

    #[test]
    fn engine_audio_stops_when_off_and_scales_cleanly_with_torque_rpm() {
        let mut presenter = WorldAudioPresenter::init_with_silent_fallback(44_100, true);
        presenter.set_sound_bank(sample_bank());

        // Engine OFF (`engine_state == 1` mapped to `engine_running: false`): voices stay stopped.
        presenter.update(
            None,
            &WorldAudioFrameInput {
                has_player_vehicle: true,
                engine_running: false,
                rpm_norm: 0.0,
                throttle: 0.05,
                ..WorldAudioFrameInput::default()
            },
        );
        assert!(presenter.engine_idle_voice.is_none());
        assert!(presenter.engine_full_voice.is_none());

        // Running at idle (`k804 = 0.35`, `throttle = 0.05`): both loops play cleanly.
        presenter.update(
            None,
            &WorldAudioFrameInput {
                has_player_vehicle: true,
                engine_running: true,
                rpm_norm: 0.35,
                throttle: 0.05,
                ..WorldAudioFrameInput::default()
            },
        );
        let idle_id = presenter.engine_idle_voice.expect("idle voice allocated");
        let full_id = presenter.engine_full_voice.expect("full voice allocated");
        assert!(presenter.engine().voice_is_playing(idle_id));
        assert!(presenter.engine().voice_is_playing(full_id));

        // Transitioning back to OFF stops both engine loops immediately.
        presenter.update(
            None,
            &WorldAudioFrameInput {
                has_player_vehicle: true,
                engine_running: false,
                ..WorldAudioFrameInput::default()
            },
        );
        assert!(!presenter.engine().voice_is_playing(idle_id));
        assert!(!presenter.engine().voice_is_playing(full_id));
        presenter.shutdown();
    }

    #[test]
    fn idle_wheel_scrape_spawns_no_rattle_and_gravel_uses_single_loop_voice() {
        let mut presenter = WorldAudioPresenter::init_with_silent_fallback(44_100, true);
        presenter.set_sound_bank(sample_bank());

        // Parked/asphalt sub-threshold wheel scrapes must never spawn one-shot voices.
        for _ in 0..30 {
            presenter.trigger_event(WorldAudioEvent::WheelScrape { speed: 0.0 });
            presenter.trigger_event(WorldAudioEvent::WheelScrape { speed: 1.5 });
        }
        assert_eq!(presenter.active_oneshot_slots(), 0);

        // Continuous gravel drives a single looping voice and stops cleanly at rest.
        presenter.update(
            None,
            &WorldAudioFrameInput {
                has_player_vehicle: true,
                gravel_level: 0.6,
                ..WorldAudioFrameInput::default()
            },
        );
        let gravel_id = presenter.gravel_voice.expect("gravel loop allocated");
        assert!(presenter.engine().voice_is_playing(gravel_id));

        presenter.update(
            None,
            &WorldAudioFrameInput {
                has_player_vehicle: true,
                gravel_level: 0.0,
                gravel_pan_mb: 0,
                ..WorldAudioFrameInput::default()
            },
        );
        assert!(!presenter.engine().voice_is_playing(gravel_id));
        presenter.shutdown();
    }

    #[test]
    fn retail_vehicle_hit_slots_and_tree_crash_spawn_oneshot_voices() {
        let mut presenter = WorldAudioPresenter::init_with_silent_fallback(44_100, true);
        let mut bank = sample_bank();
        let wav = build_test_wav(1, 22_050, 8, &[128; 256]);
        let pcm = crate::sound_bank::parse_wav_pcm(&wav).unwrap();
        for name in [
            "hit_gluh_fSound",
            "hit_gluh_mSound",
            "hit_gluh_rSound",
            "hit_gluh_squeakSound",
            "hit_def1Sound",
            "hit_def2Sound",
            "hit_def_faraSound",
            "hit_suspensionSound",
            "hit_signSound",
            "hit_ironpillarSound",
            "hit_bulletSound",
        ] {
            bank.insert_alias(name, pcm.clone());
        }
        presenter.set_sound_bank(bank);

        // Sub-threshold hit strength is ignored.
        presenter.trigger_event(WorldAudioEvent::VehicleHitSlot {
            slot: 0,
            strength: 0.0,
            pan_mb: 0,
        });
        assert_eq!(presenter.active_oneshot_slots(), 0);

        // Slot 0 cycles cleanly across front/mid/rear thuds on its dedicated reusable channel.
        for expected_cycle in 1..=3 {
            presenter.trigger_event(WorldAudioEvent::VehicleHitSlot {
                slot: 0,
                strength: 0.8,
                pan_mb: 0,
            });
            assert_eq!(presenter.hit_slot0_cycle, expected_cycle);
        }
        assert_eq!(presenter.active_hit_slot_voices(), 1);
        assert_eq!(presenter.active_oneshot_slots(), 0);

        // All 11 retail hit slots plus `TreeCrash` dispatch cleanly within bounded slots.
        for slot in 0..=10 {
            presenter.trigger_event(WorldAudioEvent::VehicleHitSlot {
                slot,
                strength: 0.65,
                pan_mb: -1200,
            });
        }
        assert_eq!(presenter.active_hit_slot_voices(), HIT_SLOT_COUNT);
        presenter.trigger_event(WorldAudioEvent::TreeCrash { strength: 0.9 });
        assert_eq!(presenter.active_oneshot_slots(), 1);
        assert!(presenter.active_oneshot_slots() <= MAX_ONESHOT_VOICES);
        presenter.shutdown();
    }

    #[test]
    fn vehicle_hit_slot_spam_never_evicts_gas_station_explosion_voice() {
        let mut presenter = WorldAudioPresenter::init_with_silent_fallback(44_100, true);
        let mut bank = sample_bank();
        let wav = build_test_wav(1, 22_050, 8, &[200; 512]);
        let pcm = crate::sound_bank::parse_wav_pcm(&wav).unwrap();
        for name in [
            "blowgazstation2Sound",
            "hit_gluh_fSound",
            "hit_gluh_mSound",
            "hit_gluh_rSound",
            "hit_gluh_squeakSound",
            "hit_def1Sound",
            "hit_def2Sound",
            "hit_def_faraSound",
            "hit_suspensionSound",
            "hit_signSound",
            "hit_ironpillarSound",
            "hit_bulletSound",
        ] {
            bank.insert_alias(name, pcm.clone());
        }
        presenter.set_sound_bank(bank);

        assert!(presenter.trigger_named_sfx_spatial("blowgazstation2Sound", 0.95, 0, 1000));
        assert_eq!(presenter.active_oneshot_slots(), 1);
        let explosion_voice = presenter.oneshot_voices[0];
        assert!(presenter.engine().voice_is_playing(explosion_voice));

        // Spam all 11 collision slots repeatedly (33 impacts — would have evicted 16-slot FIFO twice).
        for _ in 0..3 {
            for slot in 0..HIT_SLOT_COUNT {
                presenter.trigger_event(WorldAudioEvent::VehicleHitSlot {
                    slot,
                    strength: 0.9,
                    pan_mb: 500,
                });
            }
        }
        assert_eq!(presenter.active_oneshot_slots(), 1);
        assert_eq!(presenter.oneshot_voices[0], explosion_voice);
        assert!(
            presenter.engine().voice_is_playing(explosion_voice),
            "collision hit-slot spam must never evict active gas-station explosion voice"
        );
        presenter.shutdown();
    }

    #[test]
    fn channel_volumes_clamp_and_apply_to_buses() {
        let mut presenter =
            WorldAudioPresenter::init_with_silent_fallback(DEFAULT_SAMPLE_RATE, true);
        presenter.set_channel_volumes(0.8, 0.4, 0.6, 0.25);
        let (sfx, mus, eng, skid) = presenter.channel_volumes();
        assert!((sfx - 0.8).abs() < 1e-5);
        assert!((mus - 0.4).abs() < 1e-5);
        assert!((eng - 0.6).abs() < 1e-5);
        assert!((skid - 0.25).abs() < 1e-5);
        presenter.set_channel_volumes(1.5, -0.5, 2.0, -1.0);
        assert_eq!(presenter.channel_volumes(), (1.0, 0.0, 1.0, 0.0));

        // Mute/unmute must preserve custom `sfx_gain` rather than resetting to 1.0,
        // and `set_channel_volumes` must keep music muted while `music_enabled == false`.
        presenter.set_channel_volumes(0.35, 0.7, 0.5, 0.25);
        assert!(presenter.toggle_mute());
        assert!(!presenter.toggle_mute());
        assert!((presenter.engine().master_volume() - 0.35).abs() < 1e-5);
        let vfs = openkor_vfs::MemoryVfs::new();
        assert!(!presenter.toggle_music(&vfs));
        presenter.set_channel_volumes(0.35, 0.9, 0.5, 0.25);
        assert!((presenter.channel_volumes().1 - 0.9).abs() < 1e-5);

        // Verify pager + air-brake oneshot events and `stop_music` preserve `music_enabled`.
        let mut bank = SoundBank::new();
        let wav = build_test_wav(1, 22_050, 8, &[128; 256]);
        let pcm = crate::sound_bank::parse_wav_pcm(&wav).unwrap();
        for alias in ["pagerSound", "pssSound", "pss2Sound"] {
            bank.insert_alias(alias, pcm.clone());
        }
        presenter.set_sound_bank(bank);
        presenter.trigger_event(WorldAudioEvent::PagerMessage);
        presenter.trigger_event(WorldAudioEvent::AirBrakeApply);
        presenter.trigger_event(WorldAudioEvent::AirBrakeRelease);
        assert_eq!(presenter.active_oneshot_slots(), 3);
        presenter.stop_music();
        assert!(!presenter.is_music_started());
        presenter.shutdown();
    }

    #[test]
    fn continuous_horn_loops_while_held_and_stops_on_release() {
        let mut presenter =
            WorldAudioPresenter::init_with_silent_fallback(DEFAULT_SAMPLE_RATE, true);
        let mut bank = SoundBank::new();
        let wav = build_test_wav(1, 22_050, 8, &[128; 256]);
        let pcm = crate::sound_bank::parse_wav_pcm(&wav).unwrap();
        for alias in ["hornSound", "carhornSound", "hornupgrSound"] {
            bank.insert_alias(alias, pcm.clone());
        }
        presenter.set_sound_bank(bank);

        let held = WorldAudioFrameInput {
            has_player_vehicle: true,
            horn_active: true,
            horn_kind: 1,
            ..WorldAudioFrameInput::default()
        };
        presenter.update(None, &held);
        let (kind, vid) = presenter.horn_voice.expect("horn voice allocated");
        assert_eq!(kind, 1);
        assert!(presenter.engine().voice_is_playing(vid));

        // Release stops horn immediately.
        let released = WorldAudioFrameInput {
            has_player_vehicle: true,
            horn_active: false,
            horn_kind: 1,
            ..WorldAudioFrameInput::default()
        };
        presenter.update(None, &released);
        assert!(!presenter.engine().voice_is_playing(vid));
        presenter.shutdown();
    }

    #[test]
    fn radar_beep_voice_is_strictly_frame_gated() {
        let mut presenter =
            WorldAudioPresenter::init_with_silent_fallback(DEFAULT_SAMPLE_RATE, true);
        let mut bank = SoundBank::new();
        let wav = build_test_wav(1, 11_025, 8, &[128; 256]);
        let pcm = crate::sound_bank::parse_wav_pcm(&wav).unwrap();
        bank.insert_alias("antiradarSound", pcm);
        presenter.set_sound_bank(bank);

        let on = WorldAudioFrameInput {
            has_player_vehicle: true,
            radar_beep_active: true,
            radar_beep_gain: 0.85,
            ..WorldAudioFrameInput::default()
        };
        presenter.update(None, &on);
        let vid = presenter.radar_voice.expect("radar voice allocated");
        assert!(presenter.engine().voice_is_playing(vid));

        let off = WorldAudioFrameInput {
            has_player_vehicle: true,
            radar_beep_active: false,
            radar_beep_gain: 0.85,
            ..WorldAudioFrameInput::default()
        };
        presenter.update(None, &off);
        assert!(
            !presenter.engine().voice_is_playing(vid),
            "radar beep must stop immediately on OFF half-cycle"
        );
        presenter.shutdown();

        // Retail `ViewerSounds` fallback: uses `hornSound` when `antiradarSound` is absent.
        let mut fallback_presenter =
            WorldAudioPresenter::init_with_silent_fallback(DEFAULT_SAMPLE_RATE, true);
        let mut fallback_bank = SoundBank::new();
        let fallback_pcm = crate::sound_bank::parse_wav_pcm(&wav).unwrap();
        fallback_bank.insert_alias("hornSound", fallback_pcm);
        fallback_presenter.set_sound_bank(fallback_bank);
        fallback_presenter.update(None, &on);
        let fallback_vid = fallback_presenter
            .radar_voice
            .expect("radar voice falls back to hornSound");
        assert!(fallback_presenter.engine().voice_is_playing(fallback_vid));
        fallback_presenter.shutdown();
    }

    #[test]
    fn spatial_world_loops_and_custom_mp3_shuffle_work_via_vfs() {
        let mut presenter =
            WorldAudioPresenter::init_with_silent_fallback(DEFAULT_SAMPLE_RATE, true);
        let mut bank = SoundBank::new();
        let wav = build_test_wav(1, 11_025, 8, &[128; 256]);
        let pcm = crate::sound_bank::parse_wav_pcm(&wav).unwrap();
        for name in [
            "extcarSound",
            "helicopterSound",
            "policeSound",
            "seaSound",
            "splashSound",
            "squeakSound",
            "stop_engSound",
            "start0Sound",
            "startglochSound",
            "kriakSound",
            "thunderSound",
            "photoSound",
        ] {
            bank.insert_alias(name, pcm.clone());
        }
        presenter.set_sound_bank(bank);

        let inp = WorldAudioFrameInput {
            has_player_vehicle: true,
            traffic_engines: [
                TrafficEngineVoiceInput {
                    gain: 0.7,
                    pan_mb: -1500,
                    freq: 1050,
                },
                TrafficEngineVoiceInput {
                    gain: 0.5,
                    pan_mb: 1800,
                    freq: 980,
                },
            ],
            copter_rotor_gain: 0.8,
            copter_rotor_pan_mb: 1200,
            copter_rotor_freq: 980,
            police_siren_near: 0.9,
            siren_pan_mb: 800,
            sea_ambient_level: 0.5,
            water_splash_level: 0.6,
            steer_squeal_gain: 0.4,
            steer_squeal_freq: 1100,
            engine_shutoff_gain: 0.35,
            ..WorldAudioFrameInput::default()
        };
        presenter.update(None, &inp);
        assert!(
            presenter
                .engine()
                .voice_is_playing(presenter.traffic_voices[0].unwrap())
        );
        assert!(
            presenter
                .engine()
                .voice_is_playing(presenter.traffic_voices[1].unwrap())
        );
        assert!(
            presenter
                .engine()
                .voice_is_playing(presenter.copter_voice.unwrap())
        );
        assert!(
            presenter
                .engine()
                .voice_is_playing(presenter.siren_voice.unwrap())
        );
        assert!(
            presenter
                .engine()
                .voice_is_playing(presenter.sea_voice.unwrap())
        );
        assert!(
            presenter
                .engine()
                .voice_is_playing(presenter.splash_voice.unwrap())
        );
        assert!(
            presenter
                .engine()
                .voice_is_playing(presenter.steer_squeal_voice.unwrap())
        );
        assert!(
            presenter
                .engine()
                .voice_is_playing(presenter.shutoff_voice.unwrap())
        );

        // Silence all loops cleanly on default (pause/unload) frame.
        presenter.update(None, &WorldAudioFrameInput::default());
        assert!(
            !presenter
                .engine()
                .voice_is_playing(presenter.traffic_voices[0].unwrap())
        );
        assert!(
            !presenter
                .engine()
                .voice_is_playing(presenter.traffic_voices[1].unwrap())
        );
        assert!(
            !presenter
                .engine()
                .voice_is_playing(presenter.copter_voice.unwrap())
        );
        assert!(
            !presenter
                .engine()
                .voice_is_playing(presenter.sea_voice.unwrap())
        );

        // One-shot retail events trigger cleanly.
        presenter.trigger_event(WorldAudioEvent::StarterCrank);
        presenter.trigger_event(WorldAudioEvent::StarterDryCrank);
        presenter.trigger_event(WorldAudioEvent::BreakdownCough);
        presenter.trigger_event(WorldAudioEvent::Thunder);
        presenter.trigger_event(WorldAudioEvent::CameraShutter);
        assert!(presenter.active_oneshot_slots() >= 5);

        // Custom MP3 discovery + deterministic shuffle via Vfs.
        let vfs = openkor_vfs::MemoryVfs::new();
        vfs.create_dir_all("MUSIC").unwrap();
        vfs.write("MUSIC/track01l.mp3", b"dummy1").unwrap();
        vfs.write("MUSIC/custom_rock.mp3", b"dummy2").unwrap();
        vfs.write("MUSIC/aria_bonus.mp3", b"dummy3").unwrap();
        let n = presenter.discover_music_tracks(&vfs);
        assert_eq!(n, 3);
        assert_eq!(presenter.music_tracks()[0], "MUSIC/track01l.mp3");
        assert_eq!(presenter.music_tracks()[1], "MUSIC/aria_bonus.mp3");
        assert_eq!(presenter.music_tracks()[2], "MUSIC/custom_rock.mp3");

        presenter.set_music_shuffle(true);
        assert!(presenter.is_music_shuffle());
        let before = presenter.current_track_idx;
        let _ = presenter.next_music_track(&vfs);
        assert_ne!(presenter.current_track_idx, before);

        // Packet C: `TRUCK.INI [INSTALL] music` directory, `sfx * music` scaling, B3D Kind 25
        // ambient loops, and new retail SFX events (`EmptyTankWarn`/`OrderTimeout`/`FireExtinguisher`/`WreckPop`).
        let vfs_custom = openkor_vfs::MemoryVfs::new();
        vfs_custom.create_dir_all("CUSTOM_MP3").unwrap();
        vfs_custom
            .write("CUSTOM_MP3/custom01.mp3", b"dummy")
            .unwrap();
        assert_eq!(
            presenter.discover_music_tracks_with_dir(&vfs_custom, Some("CUSTOM_MP3")),
            1
        );
        assert_eq!(presenter.music_tracks()[0], "CUSTOM_MP3/custom01.mp3");

        presenter.set_channel_volumes(0.5, 0.8, 0.6, 1.0);
        assert!((presenter.effective_music_volume() - 0.4).abs() < 1e-6);

        let mut bank2 = sample_bank();
        let wav2 = build_test_wav(1, 22_050, 8, &[128; 256]);
        let pcm2 = crate::sound_bank::parse_wav_pcm(&wav2).unwrap();
        for name in [
            "wa_fallSound",
            "applauseSound",
            "emptytankSound",
            "timeoutSound",
            "shieldSound",
            "blowgazstation0Sound",
            "blowgazstation1Sound",
        ] {
            bank2.insert_alias(name, pcm2.clone());
        }
        presenter.set_sound_bank(bank2);
        presenter.update(
            None,
            &WorldAudioFrameInput {
                waterfall_gain: 0.8,
                waterfall_pan_mb: -2500,
                applause_gain: 0.6,
                applause_pan_mb: 1500,
                ..WorldAudioFrameInput::default()
            },
        );
        assert!(presenter.waterfall_voice.is_some());
        assert!(presenter.applause_voice.is_some());
        presenter.trigger_event(WorldAudioEvent::EmptyTankWarn);
        presenter.trigger_event(WorldAudioEvent::OrderTimeout);
        presenter.trigger_event(WorldAudioEvent::FireExtinguisher);
        presenter.trigger_event(WorldAudioEvent::WreckPop {
            variant: 0,
            volume: 0.75,
        });
        presenter.trigger_event(WorldAudioEvent::WreckPop {
            variant: 1,
            volume: 0.0,
        });
        presenter.shutdown();
    }

    #[test]
    fn stage4d5_packet_c_kind25_cop_siren_rolloff_and_spatial_pan() {
        let listener = crate::scene_audio::AudioListener {
            pos: [0.0, 0.0, 0.0],
            right: [1.0, 0.0, 0.0],
            forward: [0.0, 1.0, 0.0],
            up: [0.0, 0.0, 1.0],
            vel: [0.0; 3],
        };
        // Retail `CopSiren` Kind 25 (`40..400 m`) linear rolloff + right-ear pan.
        let near = spatialize_kind25_sound(&listener, [30.0, 0.0, 0.0], 40.0, 400.0, 1.0);
        let mid = spatialize_kind25_sound(&listener, [220.0, 0.0, 0.0], 40.0, 400.0, 1.0);
        let far = spatialize_kind25_sound(&listener, [405.0, 0.0, 0.0], 40.0, 400.0, 1.0);
        assert!((near.gain - 1.0).abs() < 1e-4 && near.pan_mb > 0);
        assert!((mid.gain - 0.5).abs() < 1e-4 && mid.pan_mb > 0);
        assert_eq!(mid.volume_mb, linear_to_millibels(mid.gain));
        assert_eq!(far.gain, 0.0);
        // Regression (review #6): small `dist_lo` (1 m) at `d = 200 m` (> 100 * lo) must preserve stereo pan.
        let small_lo = spatialize_kind25_sound(&listener, [200.0, 0.0, 0.0], 1.0, 400.0, 1.0);
        assert!(small_lo.gain > 0.45 && small_lo.pan_mb > 0);
        assert_eq!(small_lo.volume_mb, linear_to_millibels(small_lo.gain));

        // `VehicleHitSlot` and `gravel_pan_mb` propagate pan cleanly without panicking.
        let mut presenter = WorldAudioPresenter::init_with_silent_fallback(44_100, true);
        let mut bank = SoundBank::new();
        let wav = build_test_wav(1, 22_050, 8, &[128; 256]);
        let pcm = crate::sound_bank::parse_wav_pcm(&wav).unwrap();
        bank.insert_alias("hit_gluh_fSound", pcm.clone());
        bank.insert_alias("stonesSound", pcm);
        presenter.set_sound_bank(bank);
        presenter.trigger_event(WorldAudioEvent::VehicleHitSlot {
            slot: 0,
            strength: 0.7,
            pan_mb: -3200,
        });
        assert!(presenter.hit_slot_voices[0].is_some());
        presenter.update(
            None,
            &WorldAudioFrameInput {
                has_player_vehicle: true,
                gravel_level: 0.6,
                gravel_pan_mb: 2400,
                ..WorldAudioFrameInput::default()
            },
        );
        assert!(presenter.gravel_voice.is_some());
        presenter.shutdown();
    }

    #[test]
    fn stage4d6_multiformat_filter1_shuffle_and_external_engine_pan() {
        let mut presenter = WorldAudioPresenter::init_with_silent_fallback(44_100, true);
        let vfs = openkor_vfs::MemoryVfs::new();
        vfs.create_dir_all("MUSIC").unwrap();
        let real_wav = build_test_wav(1, 22_050, 8, &[128; 512]);
        vfs.write("MUSIC/track01l.mp3", b"mp3").unwrap();
        vfs.write("MUSIC/custom_a.wav", &real_wav).unwrap();
        // Unsupported codecs (`.ogg`/`.flac` are not compiled into `symphonia`) must be ignored.
        vfs.write("MUSIC/unsupported.ogg", b"ogg").unwrap();
        vfs.write("MUSIC/unsupported.flac", b"flac").unwrap();
        vfs.write("MUSIC/readme.txt", b"ignore").unwrap();
        assert_eq!(presenter.discover_music_tracks(&vfs), 2);
        assert!(presenter.music_tracks().iter().any(|p| p.ends_with(".wav")));
        assert!(!presenter.music_tracks().iter().any(|p| p.ends_with(".ogg")));

        // Verify `start_music` genuinely opens and plays the discovered `.wav` via `symphonia`.
        let wav_idx = presenter
            .music_tracks()
            .iter()
            .position(|p| p.ends_with(".wav"))
            .unwrap();
        presenter.current_track_idx = wav_idx;
        assert!(
            presenter.start_music(&vfs),
            "discovered .wav track must open and play via symphonia"
        );
        presenter.stop_music();

        // Retail `Filter1` anti-repeat shuffle: picking track `k` drives its weight to `0.0`
        // (highest squared filter value), so the immediately following pick never repeats `k`.
        vfs.write("MUSIC/custom_b.wav", &real_wav).unwrap();
        assert_eq!(presenter.discover_music_tracks(&vfs), 3);
        presenter.set_music_shuffle(true);
        let first = presenter.pick_next_shuffle_index();
        assert!(
            presenter.music_weights[first].weight <= 1e-9,
            "just-played track weight must drop to 0"
        );
        presenter.current_track_idx = first;
        let second = presenter.pick_next_shuffle_index();
        assert_ne!(
            first, second,
            "Filter1 shuffle must suppress immediate repeat"
        );

        // External-camera 3D engine pan updates immediately via `set_player_engine_pan_mb`
        // before same-frame mechanical one-shots (`GearShift`) as well as in `update`.
        let mut bank = SoundBank::new();
        let pcm = crate::sound_bank::parse_wav_pcm(&real_wav).unwrap();
        for alias in [
            "truck_idleSound",
            "truck_fullSound",
            "gearSound",
            "stop_engSound",
        ] {
            bank.insert_alias(alias, pcm.clone());
        }
        presenter.set_sound_bank(bank);
        presenter.set_player_engine_pan_mb(-3500);
        assert_eq!(presenter.last_player_engine_pan_mb, -3500);
        presenter.trigger_event(WorldAudioEvent::GearShift {
            auto_gearbox: false,
        });
        presenter.update(
            None,
            &WorldAudioFrameInput {
                has_player_vehicle: true,
                engine_running: true,
                rpm_norm: 0.6,
                throttle: 0.5,
                player_engine_pan_mb: 0,
                ..WorldAudioFrameInput::default()
            },
        );
        assert_eq!(presenter.last_player_engine_pan_mb, 0);
        presenter.shutdown();
    }

    #[test]
    fn retail_audio_parity_loops_flip_skid_wind_and_external_attenuation() {
        let mut presenter = WorldAudioPresenter::init_with_silent_fallback(44_100, true);
        let mut bank = SoundBank::new();
        let wav = build_test_wav(1, 22_050, 8, &[128; 256]);
        let pcm = crate::sound_bank::parse_wav_pcm(&wav).unwrap();
        for alias in [
            "idleSound",
            "fullSound",
            "emptytankSound",
            "alarmSound",
            "explosSound",
            "breakSound",
            "windSound",
            "gearSound",
            "hit_signSound",
        ] {
            bank.insert_alias(alias, pcm.clone());
        }
        presenter.set_sound_bank(bank);

        // 1. `emptytankSound` and `start_light` are frame-gated continuous loops that start cleanly
        //    and stop immediately on the first OFF frame.
        presenter.update(
            None,
            &WorldAudioFrameInput {
                has_player_vehicle: true,
                empty_tank_warn_gain: 0.6,
                start_light_beep_active: true,
                ..WorldAudioFrameInput::default()
            },
        );
        let et_id = presenter.empty_tank_voice.expect("empty_tank loop voice");
        let sl_id = presenter.start_light_voice.expect("start_light loop voice");
        assert!(presenter.engine().voice_is_playing(et_id));
        assert!(presenter.engine().voice_is_playing(sl_id));
        assert_eq!(presenter.active_oneshot_slots(), 0);

        presenter.update(None, &WorldAudioFrameInput::default());
        assert!(!presenter.engine().voice_is_playing(et_id));
        assert!(!presenter.engine().voice_is_playing(sl_id));

        // 2. Braking at speed with `skid == 0.0` must NOT trigger `breakSound` tire screech, and
        //    driving fast with `wind_level == 0.0` must NOT trigger `windSound`.
        presenter.update(
            None,
            &WorldAudioFrameInput {
                has_player_vehicle: true,
                speed_mps: 35.0,
                braking: true,
                skid: 0.0,
                wind_level: 0.0,
                ..WorldAudioFrameInput::default()
            },
        );
        assert!(presenter.brake_voice.is_none());
        assert!(presenter.wind_voice.is_none());

        // Real skid (`skid_21036 > 0.0`) starts `breakSound` immediately.
        presenter.update(
            None,
            &WorldAudioFrameInput {
                has_player_vehicle: true,
                skid: 0.08,
                ..WorldAudioFrameInput::default()
            },
        );
        let brk_id = presenter.brake_voice.expect("skid loop voice");
        assert!(presenter.engine().voice_is_playing(brk_id));

        // 3. `FlipWarning` resolves `explosSound` (NOT `alarmSound`), and `TreeCrash` never uses `breakSound`.
        let mut only_alarm_and_break = SoundBank::new();
        only_alarm_and_break.insert_alias("alarmSound", pcm.clone());
        only_alarm_and_break.insert_alias("breakSound", pcm.clone());
        presenter.set_sound_bank(only_alarm_and_break);
        presenter.trigger_event(WorldAudioEvent::FlipWarning);
        presenter.trigger_event(WorldAudioEvent::TreeCrash { strength: 0.8 });
        assert_eq!(
            presenter.active_oneshot_slots(),
            0,
            "FlipWarning must not fall back to alarmSound and TreeCrash must not use breakSound"
        );

        let mut explos_bank = SoundBank::new();
        explos_bank.insert_alias("explosSound", pcm.clone());
        explos_bank.insert_alias("gearSound", pcm);
        presenter.set_sound_bank(explos_bank);
        presenter.trigger_event(WorldAudioEvent::FlipWarning);
        assert_eq!(presenter.active_oneshot_slots(), 1);

        // 4. Distant external/Free Cam (`player_engine_atten == 0.0`) suppresses mechanical one-shots.
        presenter.set_player_engine_spatial(0, 0.0);
        presenter.trigger_event(WorldAudioEvent::GearShift { auto_gearbox: true });
        assert_eq!(
            presenter.active_oneshot_slots(),
            1,
            "zero external attenuation must drop inaudible mechanical one-shot"
        );
        presenter.set_player_engine_spatial(0, 1.0);
        presenter.trigger_event(WorldAudioEvent::GearShift {
            auto_gearbox: false,
        });
        assert_eq!(presenter.active_oneshot_slots(), 2);

        presenter.shutdown();
    }

    #[test]
    fn ai_horn_spam_does_not_evict_police_radio_or_flood_oneshots() {
        let mut presenter = WorldAudioPresenter::init_with_silent_fallback(44_100, true);
        let wav = build_test_wav(1, 22_050, 8, &[128; 256]);
        let pcm = crate::sound_bank::parse_wav_pcm(&wav).unwrap();
        let mut bank = SoundBank::new();
        bank.insert_alias("police_01Sound", pcm.clone());
        bank.insert_alias("carhornSound", pcm.clone());
        bank.insert_alias("hornSound", pcm.clone());
        bank.insert_alias("hornupgrSound", pcm.clone());
        bank.insert_alias("pagerSound", pcm);
        presenter.set_sound_bank(bank);

        // Start police radio speech ("Немедленно остановите машину").
        presenter.trigger_event(WorldAudioEvent::PoliceRadio1);
        let radio_id = presenter
            .police_radio_voice
            .expect("police radio must allocate dedicated voice");
        assert!(presenter.engine().voice_is_playing(radio_id));
        assert_eq!(
            presenter.active_oneshot_slots(),
            0,
            "police radio must not share the evictable oneshot ring"
        );

        // Spam 100 rapid AI traffic horns across all 3 kinds + 40 unrelated one-shots.
        for i in 0..100u8 {
            presenter.trigger_ai_horn(i % 3, 0.8, -1000);
        }
        for _ in 0..40 {
            presenter.trigger_event(WorldAudioEvent::PagerMessage);
        }

        // Police radio voice must remain alive and playing; AI horns reuse 3 fixed slots.
        assert_eq!(presenter.police_radio_voice, Some(radio_id));
        assert!(presenter.engine().voice_is_playing(radio_id));
        assert_eq!(
            presenter
                .ai_horn_voices
                .iter()
                .filter(|v| v.is_some())
                .count(),
            3
        );
        // Repeated trigger on the same horn kind reuses the existing playing voice id.
        let car_horn_id = presenter.ai_horn_voices[0].expect("carhorn slot");
        presenter.trigger_ai_horn(0, 0.5, 500);
        assert_eq!(presenter.ai_horn_voices[0], Some(car_horn_id));
        assert_eq!(presenter.active_oneshot_slots(), MAX_ONESHOT_VOICES);

        presenter.shutdown();
    }

    #[test]
    fn corrupt_music_track_is_skipped_without_halting_playlist() {
        let vfs = openkor_vfs::MemoryVfs::new();
        vfs.create_dir_all("MUSIC").unwrap();
        vfs.write("MUSIC/01_corrupt.wav", b"not-a-valid-wav")
            .unwrap();
        let good_wav = build_test_wav(1, 22_050, 8, &[128; 256]);
        vfs.write("MUSIC/02_good.wav", &good_wav).unwrap();

        let mut presenter = WorldAudioPresenter::init_with_silent_fallback(44_100, true);
        presenter.discover_music_tracks(&vfs);
        assert_eq!(presenter.music_tracks().len(), 2);
        presenter.set_music_shuffle(false);
        presenter.set_music_enabled(true);

        assert!(
            presenter.start_music(&vfs),
            "start_music must skip corrupt track and start 02_good.wav"
        );
        assert!(presenter.is_music_started());
        assert_eq!(presenter.current_track_idx, 1);

        // Advancing wraps to 01_corrupt.wav, skips it, and resumes 02_good.wav.
        assert!(presenter.next_music_track(&vfs));
        assert!(presenter.is_music_started());
        assert_eq!(presenter.current_track_idx, 1);
        presenter.shutdown();
    }
}
