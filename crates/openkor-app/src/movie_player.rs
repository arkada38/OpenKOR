//! Step-driven pure-Rust retail movie player (`RIFF AVI 1.0`, Cinepak `cvid`, Indeo 5 `IV50`).
//!
//! Feeds uncompressed PCM audio into `openkor-audio` (`AudioEngine::avi_*`) from the main tick
//! without background threads, synchronizes video frames to `avi_played_bytes()` with seamless
//! monotonic-clock fallback (for silent audio, missing audio streams, or audio-shorter-than-video
//! tail frames), and presents centered aspect-preserving letterboxed frames via `openkor-render`.

use std::collections::BTreeSet;

use openkor_audio::{AudioEngine, AviAudioFormat, WorldAudioPresenter};
use openkor_formats::video::avi::AviDemuxer;
use openkor_formats::video::{VideoDecoder, VideoError, create_decoder};
use openkor_render::{
    Draw2DBatchDesc, FilterMode, Quad2DSource, RenderEngine, RenderError, Rgba8MipLevel,
    ScissorRect, TextureId, Vertex2D,
};
use openkor_vfs::{Vfs, VfsReadSeek};

use crate::event::{AppTouchPhase, KeyCode, MouseButton, TouchEvent};
use crate::viewport::letterbox_rect;

const AUDIO_LEAD_SECS: f64 = 1.5;
const AUDIO_WRITE_MAX_BYTES: usize = 65_536;
const MAX_DECODE_CATCHUP_FRAMES: usize = 4;

/// Grace period (seconds) before in-game movies (`MovieMode::is_over_game`) accept skip input,
/// preventing accidental dismissal while the player is pressing driving controls or touch pedals.
pub const IN_GAME_SKIP_GRACE_SECS: f64 = 0.75;

/// Maximum interval (seconds) between two touch taps to skip an in-game movie.
pub const TOUCH_DOUBLE_TAP_WINDOW_SECS: f64 = 0.45;

/// Maximum `720p`-normalized distance (pixels) between two taps to qualify as an in-game double tap
/// (matches `TouchCameraState::on_touch`).
pub const TOUCH_DOUBLE_TAP_MAX_DIST_PX: f32 = 48.0;

/// Gamepad button bitmask permitted to skip movies (`Select` = bit 6, `Start` = bit 7).
pub const GAMEPAD_SKIP_BUTTON_MASK: u32 = (1 << 6) | (1 << 7);

/// Retail movie playback context determining post-playback transition and skip rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MovieMode {
    /// Startup intro (`Kotr.avi`) -> `MainMenu`.
    Intro,
    /// Main Menu Demo (`KotrDemo.avi`) -> `MainMenu` (`Enter` does not skip per retail).
    Demo,
    /// Optional New Game intro (`KotrNewgame.avi`) -> proceed to queued world load.
    NewGame,
    /// Mid-game clip (`\trp.bne`, `\trml.bne`, `\trmm.bne`, `\trw.bne`) -> resume gameplay & music.
    InGameClip,
    /// Fatal wreck / drown (`\trirr.bne`) -> open `EndGameMode::Wrecked`.
    Wrecked,
    /// Bankruptcy (`\trbn.bne`) -> open `EndGameMode::Bankrupt`.
    Bankrupt,
    /// Career victory 51% (`\trw1.bne`) -> open `EndGameMode::PlayerWin`.
    CareerWon,
}

impl MovieMode {
    /// Retail: modes `0` (`Intro`), `1` (`Demo`), and `6` (`NewGame`) resolve relative
    /// to `[INSTALL] movie`, whereas in-game/end-game `.bne` modes always resolve from game root `.`.
    #[must_use]
    pub const fn uses_install_movie_dir(self) -> bool {
        matches!(self, Self::Intro | Self::Demo | Self::NewGame)
    }

    /// Returns `true` when this movie plays over an active driving world.
    #[must_use]
    pub const fn is_over_game(self) -> bool {
        !self.uses_install_movie_dir()
    }
}

/// Step result returned by [`MoviePlayer::step`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MovieStepOutcome {
    Playing,
    Finished,
}

/// Normalizes a retail movie path (`[INSTALL] movie` + `\filename`) into a safe `Vfs`-relative path
/// (never emitting a leading `/` that would escape to the POSIX root on Linux/macOS).
#[must_use]
pub fn resolve_movie_vfs_path(
    install_movie_dir: Option<&str>,
    filename: &str,
    mode: MovieMode,
) -> String {
    let clean_name = filename.trim().trim_start_matches(['/', '\\']);
    if !mode.uses_install_movie_dir() {
        return clean_name.to_owned();
    }
    let dir = install_movie_dir
        .map(str::trim)
        .map(|d| d.trim_end_matches(['/', '\\']))
        .unwrap_or(".");
    if dir.is_empty() || dir == "." {
        clean_name.to_owned()
    } else {
        let normalized_dir = dir.replace('\\', "/");
        format!("{normalized_dir}/{clean_name}")
    }
}

/// Step-driven pure-Rust retail movie playback session.
pub struct MoviePlayer {
    demuxer: AviDemuxer<Box<dyn VfsReadSeek>>,
    decoder: Box<dyn VideoDecoder>,
    mode: MovieMode,
    width: u32,
    height: u32,
    fps: f64,
    frame_count: usize,
    current_frame: usize,
    packet_scratch: Vec<u8>,
    audio_active: bool,
    audio_started: bool,
    audio_bytes_per_sec: u32,
    audio_block_align: u16,
    audio_write_max_bytes: usize,
    audio_lead_bytes: u64,
    next_audio_chunk: usize,
    audio_chunk_scratch: Vec<u8>,
    pending_audio_slice_offset: usize,
    submitted_audio_bytes: u64,
    last_played_bytes: u64,
    audio_stall_secs: f64,
    audio_eof: bool,
    elapsed_secs: f64,
    playback_wall_secs: f64,
    active_touches: BTreeSet<u64>,
    last_touch_tap: Option<(f64, f32, f32)>,
    suspended: bool,
    was_music_playing: bool,
    texture_id: TextureId,
    texture_dirty: bool,
}

impl MoviePlayer {
    /// Opens a retail `.avi` or `.bne` clip via `vfs`, decodes frame 0, and starts streaming PCM audio
    /// when `!audio.is_silent()` and a valid uncompressed PCM stream is present.
    pub fn open(
        vfs: &dyn Vfs,
        path: &str,
        mode: MovieMode,
        audio: &WorldAudioPresenter,
        was_music_playing: bool,
    ) -> Result<Self, VideoError> {
        let mut demuxer = AviDemuxer::open_vfs(vfs, path)?;
        let vinfo = demuxer.video_info();
        if vinfo.frame_count == 0 {
            return Err(VideoError::InvalidFormat(
                "AVI contains zero video frames".to_owned(),
            ));
        }
        let codec = vinfo
            .codec
            .ok_or(VideoError::UnsupportedCodec(vinfo.fourcc))?;
        let mut decoder = create_decoder(codec, vinfo.width, vinfo.height)?;

        let mut packet_scratch = Vec::new();
        demuxer.read_video_frame(0, &mut packet_scratch)?;
        decoder.decode_frame(&packet_scratch)?;

        let mut audio_active = false;
        let mut audio_bytes_per_sec = 0u32;
        let mut audio_block_align = 1u16;
        let mut audio_write_max_bytes = AUDIO_WRITE_MAX_BYTES;
        let mut audio_lead_bytes = 0u64;
        let mut audio_eof = true;

        if !audio.is_silent()
            && let Some(ainfo) = demuxer.audio_info()
            && ainfo.is_valid_pcm()
            && ainfo.chunk_count > 0
        {
            let fmt = AviAudioFormat {
                sample_rate: ainfo.sample_rate,
                channels: ainfo.channels,
                bits_per_sample: ainfo.bits_per_sample,
                block_align: ainfo.block_align,
            };
            let block_bytes = ainfo.avg_bytes_per_sec.max(u32::from(ainfo.block_align));
            if audio
                .engine()
                .avi_open(fmt, block_bytes, None, None)
                .is_ok()
            {
                let align = usize::from(ainfo.block_align.max(1));
                audio_active = true;
                audio_bytes_per_sec = ainfo.avg_bytes_per_sec;
                audio_block_align = ainfo.block_align.max(1);
                audio_write_max_bytes = (AUDIO_WRITE_MAX_BYTES / align).max(1) * align;
                audio_lead_bytes = ((ainfo.avg_bytes_per_sec as f64) * AUDIO_LEAD_SECS)
                    .max(f64::from(ainfo.block_align)) as u64;
                audio_eof = false;
            }
        }

        let mut player = Self {
            demuxer,
            decoder,
            mode,
            width: vinfo.width,
            height: vinfo.height,
            fps: vinfo.fps,
            frame_count: vinfo.frame_count,
            current_frame: 0,
            packet_scratch,
            audio_active,
            audio_started: false,
            audio_bytes_per_sec,
            audio_block_align,
            audio_write_max_bytes,
            audio_lead_bytes,
            next_audio_chunk: 0,
            audio_chunk_scratch: Vec::new(),
            pending_audio_slice_offset: 0,
            submitted_audio_bytes: 0,
            last_played_bytes: 0,
            audio_stall_secs: 0.0,
            audio_eof,
            elapsed_secs: 0.0,
            playback_wall_secs: 0.0,
            active_touches: BTreeSet::new(),
            last_touch_tap: None,
            suspended: false,
            was_music_playing,
            texture_id: TextureId::INVALID,
            texture_dirty: true,
        };

        // Pre-buffer initial PCM audio without starting playback yet; `avi_start()` is deferred
        // to the first non-suspended `step()` so cold-launch intro audio waits for window/GPU init.
        if player.audio_active {
            player.pump_audio(audio.engine());
        }

        Ok(player)
    }

    #[must_use]
    pub const fn mode(&self) -> MovieMode {
        self.mode
    }

    #[must_use]
    pub const fn was_music_playing(&self) -> bool {
        self.was_music_playing
    }

    #[must_use]
    pub const fn current_frame(&self) -> usize {
        self.current_frame
    }

    #[must_use]
    pub const fn is_audio_active(&self) -> bool {
        self.audio_active
    }

    /// Returns `true` when skip inputs are currently accepted for this movie.
    ///
    /// Front-end movies (`Intro`, `Demo`, `NewGame`) can be skipped immediately; in-game movies
    /// enforce [`IN_GAME_SKIP_GRACE_SECS`] so inputs held or tapped right as a clip starts are ignored.
    #[must_use]
    pub fn can_skip(&self) -> bool {
        // Deviation DEV-055: grace period protects in-game cutscenes from accidental skip right on trigger.
        !self.mode.is_over_game() || self.playback_wall_secs >= IN_GAME_SKIP_GRACE_SECS
    }

    /// Returns `true` if a non-repeat key press should skip the active movie.
    #[must_use]
    pub fn should_skip_on_key(&self, code: KeyCode) -> bool {
        // Deviation DEV-055: restrict movie skip to dedicated keys so driving keys (gas, steering,
        // brake, and in-game `Space` ignition/handbrake) cannot accidentally dismiss cutscenes.
        if !self.can_skip() {
            return false;
        }
        if self.mode.is_over_game() {
            matches!(
                code,
                KeyCode::Escape | KeyCode::Enter | KeyCode::NumpadEnter
            )
        } else {
            match code {
                KeyCode::Escape | KeyCode::Space => true,
                KeyCode::Enter | KeyCode::NumpadEnter => self.mode != MovieMode::Demo,
                _ => false,
            }
        }
    }

    /// Returns `true` if a mouse button press should skip the active movie.
    #[must_use]
    pub fn should_skip_on_mouse_button(&self, button: MouseButton) -> bool {
        // Deviation DEV-055: only left-click on front-end movies skips; in-game clips ignore mouse
        // clicks so cab mouse-look or window focus clicks never dismiss a cutscene.
        !self.mode.is_over_game() && button == MouseButton::Left
    }

    /// Returns `true` if a gamepad button rising-edge bitmask should skip the active movie.
    #[must_use]
    pub fn should_skip_on_gamepad_rising(&self, rising_mask: u32) -> bool {
        // Deviation DEV-055: restrict gamepad skip to `Start`/`Select` (+ in-game grace period).
        self.can_skip() && (rising_mask & GAMEPAD_SKIP_BUTTON_MASK) != 0
    }

    /// Processes a touchscreen [`TouchEvent`] and returns `true` if it should skip the movie.
    ///
    /// Front-end movies skip on a single tap; in-game movies require a single-finger double tap
    /// within [`TOUCH_DOUBLE_TAP_WINDOW_SECS`] and [`TOUCH_DOUBLE_TAP_MAX_DIST_PX`] (normalized to
    /// `720p`) after [`IN_GAME_SKIP_GRACE_SECS`] so two-thumb virtual pedal touches cannot skip.
    pub fn should_skip_on_touch(&mut self, touch: TouchEvent, viewport_h: f32) -> bool {
        // Deviation DEV-055: single tap for front-end movies; localized single-finger double tap
        // after grace period in-game (multi-touch cancels armed tap).
        match touch.phase {
            AppTouchPhase::Ended => {
                self.active_touches.remove(&touch.id);
                return false;
            }
            AppTouchPhase::Cancelled => {
                if self.active_touches.remove(&touch.id) {
                    self.last_touch_tap = None;
                }
                return false;
            }
            AppTouchPhase::Moved => return false,
            AppTouchPhase::Started => {}
        }

        if !touch.x.is_finite() || !touch.y.is_finite() {
            return false;
        }
        self.active_touches.insert(touch.id);
        if self.active_touches.len() >= 2 {
            self.last_touch_tap = None;
            return false;
        }
        if !self.can_skip() {
            return false;
        }
        if !self.mode.is_over_game() {
            return true;
        }
        let scale = if viewport_h.is_finite() && viewport_h > 0.0 {
            (viewport_h / 720.0).clamp(0.75, 3.0)
        } else {
            1.0
        };
        let nx = touch.x / scale;
        let ny = touch.y / scale;
        let now = self.playback_wall_secs;
        if let Some((prev_t, px, py)) = self.last_touch_tap
            && (now - prev_t) >= 0.0
            && (now - prev_t) <= TOUCH_DOUBLE_TAP_WINDOW_SECS
            && (nx - px).hypot(ny - py) <= TOUCH_DOUBLE_TAP_MAX_DIST_PX
        {
            self.last_touch_tap = None;
            return true;
        }
        self.last_touch_tap = Some((now, nx, ny));
        false
    }

    pub fn on_suspend(&mut self) {
        self.suspended = true;
        self.audio_stall_secs = 0.0;
        self.active_touches.clear();
        self.last_touch_tap = None;
    }

    pub fn on_resume(&mut self) {
        self.suspended = false;
    }

    /// Tops up the audio ring buffer to `audio_lead_bytes`, retaining any backpressured slice
    /// cleanly when `AudioEngine::avi_write` returns `false`.
    fn pump_audio(&mut self, engine: &AudioEngine) {
        self.pump_audio_with(engine.avi_played_bytes(), |slice| engine.avi_write(slice));
    }

    fn pump_audio_with<F>(&mut self, played: u64, mut write_pcm: F)
    where
        F: FnMut(&[u8]) -> bool,
    {
        if !self.audio_active || self.audio_eof {
            return;
        }
        let total_chunks = self.demuxer.audio_chunks().len();
        while self.submitted_audio_bytes.saturating_sub(played) < self.audio_lead_bytes {
            if self.pending_audio_slice_offset >= self.audio_chunk_scratch.len() {
                self.audio_chunk_scratch.clear();
                self.pending_audio_slice_offset = 0;
                if self.next_audio_chunk >= total_chunks {
                    self.audio_eof = true;
                    break;
                }
                if let Err(err) = self
                    .demuxer
                    .read_audio_chunk(self.next_audio_chunk, &mut self.audio_chunk_scratch)
                {
                    log::warn!("movie_player: audio chunk read error: {err}");
                    self.audio_eof = true;
                    break;
                }
                self.next_audio_chunk += 1;
                if self.audio_chunk_scratch.is_empty() {
                    continue;
                }
            }

            let rem = &self.audio_chunk_scratch[self.pending_audio_slice_offset..];
            let len = rem.len().min(self.audio_write_max_bytes);
            let slice = &rem[..len];
            if write_pcm(slice) {
                self.submitted_audio_bytes = self
                    .submitted_audio_bytes
                    .saturating_add(slice.len() as u64);
                self.pending_audio_slice_offset += slice.len();
            } else {
                // Queue full: retain unread tail in `audio_chunk_scratch` and retry next tick.
                break;
            }
        }
    }

    /// Advances playback by `dt_secs`, pumping PCM audio and sequentially decoding video frames
    /// up to the synchronized target frame.
    pub fn step(&mut self, dt_secs: f64, audio: &WorldAudioPresenter) -> MovieStepOutcome {
        if self.suspended {
            return MovieStepOutcome::Playing;
        }
        let safe_dt = if dt_secs.is_finite() && dt_secs > 0.0 {
            dt_secs
        } else {
            0.0
        };
        self.playback_wall_secs += safe_dt;

        if self.audio_active && !self.audio_started {
            if audio.engine().avi_start() {
                self.audio_started = true;
            } else {
                audio.engine().avi_close();
                self.audio_active = false;
                self.audio_eof = true;
            }
        }

        if self.audio_active {
            self.pump_audio(audio.engine());
            let played = audio.engine().avi_played_bytes();
            if self.audio_eof
                && self.submitted_audio_bytes.saturating_sub(played)
                    < u64::from(self.audio_block_align)
            {
                // Audio finished slightly before the final video frame (or ended on a sub-frame
                // tail byte): hand off seamlessly to monotonic `dt` so video reaches EOF cleanly.
                self.elapsed_secs += safe_dt;
            } else if self.audio_bytes_per_sec > 0 {
                if played != self.last_played_bytes {
                    self.last_played_bytes = played;
                    self.audio_stall_secs = 0.0;
                    let audio_secs = played as f64 / f64::from(self.audio_bytes_per_sec);
                    self.elapsed_secs = self.elapsed_secs.max(audio_secs);
                } else {
                    self.audio_stall_secs += safe_dt;
                    if self.audio_stall_secs >= 0.5 {
                        // Audio stream stalled (e.g. device disconnect): fall back to monotonic dt.
                        self.elapsed_secs += safe_dt;
                    }
                }
            }
        } else {
            self.elapsed_secs += safe_dt;
        }

        let total_dur_secs = (self.frame_count as f64) / self.fps;
        if self.elapsed_secs >= total_dur_secs {
            return MovieStepOutcome::Finished;
        }

        let target_frame = ((self.elapsed_secs * self.fps).floor() as usize)
            .min(self.frame_count.saturating_sub(1));
        let mut decoded = 0usize;
        while self.current_frame < target_frame && decoded < MAX_DECODE_CATCHUP_FRAMES {
            let next_idx = self.current_frame + 1;
            if let Err(err) = self
                .demuxer
                .read_video_frame(next_idx, &mut self.packet_scratch)
                .and_then(|()| self.decoder.decode_frame(&self.packet_scratch).map(|_| ()))
            {
                log::warn!("movie_player: video frame {next_idx} decode error: {err}");
                return MovieStepOutcome::Finished;
            }
            self.current_frame = next_idx;
            self.texture_dirty = true;
            decoded += 1;
        }

        MovieStepOutcome::Playing
    }

    /// Uploads the latest decoded RGBA8 frame (if dirty) and draws a centered aspect-preserving
    /// letterboxed quad over a black viewport clear.
    pub fn render(&mut self, engine: &mut RenderEngine) -> Result<(), RenderError> {
        if self.texture_dirty || self.texture_id == TextureId::INVALID {
            let mip = Rgba8MipLevel {
                width: self.width,
                height: self.height,
                data: self.decoder.current_rgba(),
            };
            self.texture_id = engine.upload_rgba8_mips(self.texture_id, &[mip], false, false)?;
            self.texture_dirty = false;
        }

        engine.clear_ldr([0.0, 0.0, 0.0, 1.0]);
        let (sw, sh) = engine.scene_size();
        let lb = letterbox_rect(sw as i32, sh as i32, self.width as i32, self.height as i32);
        let desc = Draw2DBatchDesc {
            source: Quad2DSource::Texture(self.texture_id),
            logical_width: self.width,
            logical_height: self.height,
            output_box: ScissorRect {
                x: lb.x.max(0) as u32,
                y: lb.y.max(0) as u32,
                width: lb.width.max(1) as u32,
                height: lb.height.max(1) as u32,
            },
            filter: FilterMode::Linear,
            color_key: false,
            sharp_2d: false,
        };
        let fw = self.width as f32;
        let fh = self.height as f32;
        let v = |x: f32, y: f32, u: f32, v: f32| Vertex2D {
            pos: [x, y],
            uv: [u, v],
            ..Vertex2D::default()
        };
        let verts = [
            v(0.0, 0.0, 0.0, 0.0),
            v(fw, 0.0, 1.0, 0.0),
            v(fw, fh, 1.0, 1.0),
            v(0.0, 0.0, 0.0, 0.0),
            v(fw, fh, 1.0, 1.0),
            v(0.0, fh, 0.0, 1.0),
        ];
        engine.draw_2d_quads(&desc, &verts);
        Ok(())
    }

    /// Stops AVI audio and releases the GPU texture handle.
    ///
    /// When `engine` is `None` (e.g. closing from `step_sim` or `handle_event`), returns any
    /// allocated `TextureId` so the caller can destroy it on the next `render()` or `shutdown()`.
    pub fn close(
        &mut self,
        audio: &WorldAudioPresenter,
        engine: Option<&mut RenderEngine>,
    ) -> Option<TextureId> {
        if self.audio_active {
            audio.engine().avi_close();
            self.audio_active = false;
        }
        if self.texture_id == TextureId::INVALID {
            return None;
        }
        let old_id = self.texture_id;
        self.texture_id = TextureId::INVALID;
        if let Some(eng) = engine {
            eng.destroy_texture(old_id);
            None
        } else {
            Some(old_id)
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use openkor_audio::DEFAULT_SAMPLE_RATE;
    use openkor_vfs::MemoryVfs;

    use super::*;

    fn push_chunk(out: &mut Vec<u8>, id: &[u8; 4], payload: &[u8]) {
        out.extend_from_slice(id);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        if (payload.len() & 1) != 0 {
            out.push(0);
        }
    }

    fn push_list(out: &mut Vec<u8>, list_type: &[u8; 4], body: &[u8]) {
        out.extend_from_slice(b"LIST");
        out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
        out.extend_from_slice(list_type);
        out.extend_from_slice(body);
        if (body.len() & 1) != 0 {
            out.push(0);
        }
    }

    fn build_cinepak_4x4_packet(grey: u8) -> Vec<u8> {
        let cb = [grey, grey, grey, grey];
        let mut strip = Vec::new();
        // 0x2600 grey V1 codebook (8 bytes) + 0x3200 V1 vector (5 bytes)
        strip.extend_from_slice(&0x2600u16.to_be_bytes());
        strip.extend_from_slice(&8u16.to_be_bytes());
        strip.extend_from_slice(&cb);
        strip.extend_from_slice(&0x3200u16.to_be_bytes());
        strip.extend_from_slice(&5u16.to_be_bytes());
        strip.push(0);

        let strip_sz = (strip.len() + 12) as u16;
        let total = 10 + strip_sz as usize;
        let mut pkt = Vec::with_capacity(total);
        pkt.push(0);
        pkt.push(0);
        pkt.push(((total >> 8) & 0xFF) as u8);
        pkt.push((total & 0xFF) as u8);
        pkt.extend_from_slice(&4u16.to_be_bytes());
        pkt.extend_from_slice(&4u16.to_be_bytes());
        pkt.extend_from_slice(&1u16.to_be_bytes());
        pkt.extend_from_slice(&0x1000u16.to_be_bytes());
        pkt.extend_from_slice(&strip_sz.to_be_bytes());
        pkt.extend_from_slice(&0u16.to_be_bytes());
        pkt.extend_from_slice(&0u16.to_be_bytes());
        pkt.extend_from_slice(&4u16.to_be_bytes());
        pkt.extend_from_slice(&4u16.to_be_bytes());
        pkt.extend_from_slice(&strip);
        pkt
    }

    pub(crate) fn build_synthetic_cinepak_avi(num_frames: usize, pcm_bytes: usize) -> Vec<u8> {
        let mut avih = vec![0u8; 56];
        avih[0..4].copy_from_slice(&83_333u32.to_le_bytes());
        avih[16..20].copy_from_slice(&(num_frames as u32).to_le_bytes());
        avih[24..28].copy_from_slice(&(if pcm_bytes > 0 { 2u32 } else { 1u32 }).to_le_bytes());
        avih[32..36].copy_from_slice(&4u32.to_le_bytes());
        avih[36..40].copy_from_slice(&4u32.to_le_bytes());

        let mut v_strh = vec![0u8; 56];
        v_strh[0..4].copy_from_slice(b"vids");
        v_strh[4..8].copy_from_slice(b"cvid");
        v_strh[20..24].copy_from_slice(&1u32.to_le_bytes());
        v_strh[24..28].copy_from_slice(&12u32.to_le_bytes());

        let mut v_strf = vec![0u8; 40];
        v_strf[0..4].copy_from_slice(&40u32.to_le_bytes());
        v_strf[4..8].copy_from_slice(&4i32.to_le_bytes());
        v_strf[8..12].copy_from_slice(&4i32.to_le_bytes());
        v_strf[14..16].copy_from_slice(&24u16.to_le_bytes());
        v_strf[16..20].copy_from_slice(b"cvid");

        let mut v_strl = Vec::new();
        push_chunk(&mut v_strl, b"strh", &v_strh);
        push_chunk(&mut v_strl, b"strf", &v_strf);

        let mut hdrl = Vec::new();
        push_chunk(&mut hdrl, b"avih", &avih);
        push_list(&mut hdrl, b"strl", &v_strl);

        if pcm_bytes > 0 {
            let mut a_strh = vec![0u8; 56];
            a_strh[0..4].copy_from_slice(b"auds");
            a_strh[20..24].copy_from_slice(&2u32.to_le_bytes());
            a_strh[24..28].copy_from_slice(&44_100u32.to_le_bytes());

            let mut a_strf = vec![0u8; 16];
            a_strf[0..2].copy_from_slice(&1u16.to_le_bytes());
            a_strf[2..4].copy_from_slice(&1u16.to_le_bytes());
            a_strf[4..8].copy_from_slice(&22_050u32.to_le_bytes());
            a_strf[8..12].copy_from_slice(&44_100u32.to_le_bytes());
            a_strf[12..14].copy_from_slice(&2u16.to_le_bytes());
            a_strf[14..16].copy_from_slice(&16u16.to_le_bytes());

            let mut a_strl = Vec::new();
            push_chunk(&mut a_strl, b"strh", &a_strh);
            push_chunk(&mut a_strl, b"strf", &a_strf);
            push_list(&mut hdrl, b"strl", &a_strl);
        }

        let mut movi = Vec::new();
        for f in 0..num_frames {
            let pkt = build_cinepak_4x4_packet((f as u8).wrapping_mul(30));
            push_chunk(&mut movi, b"00dc", &pkt);
        }
        if pcm_bytes > 0 {
            push_chunk(&mut movi, b"01wb", &vec![0u8; pcm_bytes]);
        }

        let mut body = Vec::new();
        body.extend_from_slice(b"AVI ");
        push_list(&mut body, b"hdrl", &hdrl);
        push_list(&mut body, b"movi", &movi);

        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn resolve_movie_vfs_path_strips_leading_and_trailing_separators() {
        assert_eq!(
            resolve_movie_vfs_path(Some(r".\"), r"\Kotr.avi", MovieMode::Intro),
            "Kotr.avi"
        );
        assert_eq!(
            resolve_movie_vfs_path(Some("   "), r"\KotrDemo.avi", MovieMode::Demo),
            "KotrDemo.avi"
        );
        assert_eq!(
            resolve_movie_vfs_path(Some(r"MOVIES\"), r"\Kotr.avi", MovieMode::Intro),
            "MOVIES/Kotr.avi"
        );
        // In-game .bne clips always ignore [INSTALL] movie and stay relative to VFS root.
        assert_eq!(
            resolve_movie_vfs_path(Some(r"D:\CDROM\"), r"\trp.bne", MovieMode::InGameClip),
            "trp.bne"
        );
    }

    #[test]
    fn silent_audio_uses_monotonic_clock_and_reaches_eof_cleanly() {
        let vfs = MemoryVfs::new();
        // 3 frames @ 12 fps = 0.25 s, with PCM audio included.
        let avi = build_synthetic_cinepak_avi(3, 4096);
        vfs.write("Kotr.avi", &avi).unwrap();

        let audio = WorldAudioPresenter::init_with_silent_fallback(DEFAULT_SAMPLE_RATE, true);
        let mut player =
            MoviePlayer::open(&vfs, "Kotr.avi", MovieMode::Intro, &audio, false).unwrap();
        assert!(!player.is_audio_active());
        assert_eq!(player.current_frame(), 0);

        // Suspended freezes playback.
        player.on_suspend();
        assert_eq!(player.step(1.0, &audio), MovieStepOutcome::Playing);
        assert_eq!(player.current_frame(), 0);
        player.on_resume();

        assert_eq!(player.step(0.10, &audio), MovieStepOutcome::Playing);
        assert_eq!(player.current_frame(), 1);
        assert_eq!(player.step(0.10, &audio), MovieStepOutcome::Playing);
        assert_eq!(player.current_frame(), 2);
        assert_eq!(player.step(0.10, &audio), MovieStepOutcome::Finished);
        player.close(&audio, None);
    }

    #[test]
    fn audio_shorter_than_video_hands_off_to_monotonic_tail_without_hanging() {
        let vfs = MemoryVfs::new();
        // 4 frames @ 12 fps = 0.333 s; audio is only 0.1 s (4410 bytes at 44100 B/s).
        let avi = build_synthetic_cinepak_avi(4, 4410);
        vfs.write("trp.bne", &avi).unwrap();

        let audio = WorldAudioPresenter::init_with_silent_fallback(DEFAULT_SAMPLE_RATE, true);
        let mut player =
            MoviePlayer::open(&vfs, "trp.bne", MovieMode::InGameClip, &audio, false).unwrap();

        // Simulate audio-active state where PCM ended on a 1-byte sub-frame tail
        // (`block_align == 2`, `submitted - played == 1 < block_align`).
        player.audio_active = true;
        player.audio_started = true;
        player.audio_bytes_per_sec = 44_100;
        player.audio_block_align = 2;
        player.audio_eof = true;
        player.submitted_audio_bytes = 1;

        assert_eq!(player.step(0.10, &audio), MovieStepOutcome::Playing);
        assert_eq!(player.current_frame(), 1);
        assert_eq!(player.step(0.25, &audio), MovieStepOutcome::Finished);
        assert_eq!(player.close(&audio, None), None);
    }

    #[test]
    fn audio_write_backpressure_retains_slice_and_retries_without_data_loss() {
        let vfs = MemoryVfs::new();
        let avi = build_synthetic_cinepak_avi(3, 1024);
        vfs.write("Kotr.avi", &avi).unwrap();

        let audio = WorldAudioPresenter::init_with_silent_fallback(DEFAULT_SAMPLE_RATE, true);
        let mut player =
            MoviePlayer::open(&vfs, "Kotr.avi", MovieMode::Intro, &audio, false).unwrap();
        player.audio_active = true;
        player.audio_eof = false;
        player.audio_lead_bytes = 2048;
        player.audio_write_max_bytes = 512;

        // First pump accepts 512 bytes then hits backpressure on the second 512-byte slice.
        let mut written = Vec::new();
        let mut calls = 0usize;
        player.pump_audio_with(0, |slice| {
            calls += 1;
            if calls == 1 {
                written.extend_from_slice(slice);
                true
            } else {
                false
            }
        });
        assert_eq!(written.len(), 512);
        assert_eq!(player.submitted_audio_bytes, 512);
        assert!(!player.audio_eof);

        // Next pump resumes from offset 512 and drains cleanly to EOF.
        player.pump_audio_with(0, |slice| {
            written.extend_from_slice(slice);
            true
        });
        assert_eq!(written.len(), 1024);
        assert_eq!(player.submitted_audio_bytes, 1024);
        assert!(player.audio_eof);

        // Closing without a RenderEngine returns any allocated TextureId for deferred destruction.
        player.texture_id = TextureId(42);
        assert_eq!(player.close(&audio, None), Some(TextureId(42)));
        assert_eq!(player.close(&audio, None), None);
    }

    #[test]
    fn stalled_audio_clock_falls_back_to_monotonic_dt_and_finishes() {
        let vfs = MemoryVfs::new();
        let avi = build_synthetic_cinepak_avi(4, 88_200);
        vfs.write("Stall.avi", &avi).unwrap();

        let audio = WorldAudioPresenter::init_with_silent_fallback(DEFAULT_SAMPLE_RATE, true);
        let mut player =
            MoviePlayer::open(&vfs, "Stall.avi", MovieMode::Intro, &audio, false).unwrap();
        // Simulate an active audio stream whose `avi_played_bytes()` never advances (device disconnect).
        player.audio_active = true;
        player.audio_started = true;
        player.audio_bytes_per_sec = 44_100;
        player.audio_block_align = 2;
        player.audio_eof = false;
        player.submitted_audio_bytes = 44_100;

        let mut finished = false;
        for _ in 0..40 {
            if player.step(0.1, &audio) == MovieStepOutcome::Finished {
                finished = true;
                break;
            }
        }
        assert!(
            finished,
            "stalled audio clock must fall back to monotonic dt and finish cleanly"
        );
    }

    #[test]
    fn skip_policy_separates_frontend_from_ingame_with_grace_period_and_double_tap() {
        let vfs = MemoryVfs::new();
        let avi = build_synthetic_cinepak_avi(48, 0);
        vfs.write("Clip.avi", &avi).unwrap();
        let audio = WorldAudioPresenter::init_with_silent_fallback(DEFAULT_SAMPLE_RATE, true);
        let mk_touch =
            |id: u64, phase: AppTouchPhase, x: f32, y: f32| TouchEvent { id, phase, x, y };

        // Front-end Intro: immediate skip on dedicated keys, LMB, Start/Select, single tap;
        // driving keys, RMB, and gamepad driving buttons must not skip.
        let mut intro =
            MoviePlayer::open(&vfs, "Clip.avi", MovieMode::Intro, &audio, false).unwrap();
        assert!(intro.can_skip());
        assert!(!intro.should_skip_on_key(KeyCode::ArrowUp));
        assert!(!intro.should_skip_on_key(KeyCode::W));
        assert!(!intro.should_skip_on_key(KeyCode::LShift));
        assert!(intro.should_skip_on_key(KeyCode::Escape));
        assert!(intro.should_skip_on_key(KeyCode::Space));
        assert!(intro.should_skip_on_key(KeyCode::Enter));
        assert!(intro.should_skip_on_key(KeyCode::NumpadEnter));
        assert!(intro.should_skip_on_mouse_button(MouseButton::Left));
        assert!(!intro.should_skip_on_mouse_button(MouseButton::Right));
        assert!(!intro.should_skip_on_gamepad_rising(1 << 0)); // A (boost)
        assert!(!intro.should_skip_on_gamepad_rising(1 << 1)); // B (horn)
        assert!(intro.should_skip_on_gamepad_rising(1 << 6)); // Select
        assert!(intro.should_skip_on_gamepad_rising(1 << 7)); // Start
        assert!(
            intro.should_skip_on_touch(mk_touch(1, AppTouchPhase::Started, 100.0, 100.0), 720.0)
        );

        // Demo preserves retail Enter/NumpadEnter block while still allowing Escape/Space/LMB/tap.
        let mut demo = MoviePlayer::open(&vfs, "Clip.avi", MovieMode::Demo, &audio, false).unwrap();
        assert!(!demo.should_skip_on_key(KeyCode::Enter));
        assert!(!demo.should_skip_on_key(KeyCode::NumpadEnter));
        assert!(demo.should_skip_on_key(KeyCode::Escape));
        assert!(demo.should_skip_on_key(KeyCode::Space));
        assert!(
            demo.should_skip_on_touch(mk_touch(1, AppTouchPhase::Started, 100.0, 100.0), 720.0)
        );

        // In-game clip: grace period blocks all skips (including Escape, Start, repeated taps),
        // and suspended playback must not advance the grace timer.
        let mut ingame =
            MoviePlayer::open(&vfs, "Clip.avi", MovieMode::InGameClip, &audio, false).unwrap();
        assert!(!ingame.can_skip());
        assert!(!ingame.should_skip_on_key(KeyCode::Escape));
        assert!(!ingame.should_skip_on_key(KeyCode::Enter));
        assert!(!ingame.should_skip_on_mouse_button(MouseButton::Left));
        assert!(!ingame.should_skip_on_gamepad_rising(GAMEPAD_SKIP_BUTTON_MASK));
        assert!(
            !ingame.should_skip_on_touch(mk_touch(1, AppTouchPhase::Started, 100.0, 100.0), 720.0)
        );
        assert!(
            !ingame.should_skip_on_touch(mk_touch(1, AppTouchPhase::Ended, 100.0, 100.0), 720.0)
        );
        assert!(
            !ingame.should_skip_on_touch(mk_touch(2, AppTouchPhase::Started, 100.0, 100.0), 720.0)
        );
        assert!(
            !ingame.should_skip_on_touch(mk_touch(2, AppTouchPhase::Ended, 100.0, 100.0), 720.0)
        );

        ingame.on_suspend();
        assert_eq!(ingame.step(1.0, &audio), MovieStepOutcome::Playing);
        assert!(
            !ingame.can_skip(),
            "suspended step must not bypass grace period"
        );
        ingame.on_resume();

        // A finger held across the grace boundary stays tracked so a second thumb cancels multi-touch.
        assert!(
            !ingame.should_skip_on_touch(mk_touch(10, AppTouchPhase::Started, 60.0, 650.0), 720.0)
        );
        assert_eq!(
            ingame.step(IN_GAME_SKIP_GRACE_SECS + 0.05, &audio),
            MovieStepOutcome::Playing
        );
        assert!(ingame.can_skip());
        assert!(
            !ingame.should_skip_on_touch(mk_touch(11, AppTouchPhase::Started, 65.0, 650.0), 720.0),
            "second finger while first is still held must not arm or skip"
        );
        assert!(
            !ingame.should_skip_on_touch(mk_touch(10, AppTouchPhase::Ended, 60.0, 650.0), 720.0)
        );
        assert!(
            !ingame.should_skip_on_touch(mk_touch(11, AppTouchPhase::Ended, 65.0, 650.0), 720.0)
        );

        // Driving keys, Space (ignition), mouse clicks, and face gamepad buttons remain blocked.
        assert!(!ingame.should_skip_on_key(KeyCode::ArrowUp));
        assert!(!ingame.should_skip_on_key(KeyCode::W));
        assert!(!ingame.should_skip_on_key(KeyCode::Space));
        assert!(!ingame.should_skip_on_mouse_button(MouseButton::Left));
        assert!(!ingame.should_skip_on_mouse_button(MouseButton::Right));
        assert!(!ingame.should_skip_on_gamepad_rising(0x3F)); // A/B/X/Y/LB/RB

        // Dedicated Escape/Enter and Start/Select skip after grace period.
        assert!(ingame.should_skip_on_key(KeyCode::Escape));
        assert!(ingame.should_skip_on_key(KeyCode::Enter));
        assert!(ingame.should_skip_on_key(KeyCode::NumpadEnter));
        assert!(ingame.should_skip_on_gamepad_rising(1 << 6));
        assert!(ingame.should_skip_on_gamepad_rising(1 << 7));

        // Simultaneous two-finger pedal touches and taps on opposite sides of the screen must not skip.
        assert!(
            !ingame.should_skip_on_touch(mk_touch(20, AppTouchPhase::Started, 60.0, 650.0), 720.0)
        );
        assert!(
            !ingame.should_skip_on_touch(mk_touch(20, AppTouchPhase::Ended, 60.0, 650.0), 720.0)
        );
        assert!(
            !ingame
                .should_skip_on_touch(mk_touch(21, AppTouchPhase::Started, 1200.0, 650.0), 720.0),
            "second tap far from first tap must re-arm rather than skip"
        );
        assert!(
            !ingame.should_skip_on_touch(mk_touch(21, AppTouchPhase::Ended, 1200.0, 650.0), 720.0)
        );

        // Expired window re-arms; timely nearby single-finger second tap skips.
        assert_eq!(
            ingame.step(TOUCH_DOUBLE_TAP_WINDOW_SECS + 0.10, &audio),
            MovieStepOutcome::Playing
        );
        assert!(
            !ingame
                .should_skip_on_touch(mk_touch(22, AppTouchPhase::Started, 1200.0, 650.0), 720.0),
            "tap after window expiry must re-arm rather than skip"
        );
        assert!(
            !ingame.should_skip_on_touch(mk_touch(22, AppTouchPhase::Ended, 1200.0, 650.0), 720.0)
        );
        // Untracked pre-movie Ended event must not disturb the armed tap.
        assert!(!ingame.should_skip_on_touch(mk_touch(999, AppTouchPhase::Ended, 0.0, 0.0), 720.0));
        assert_eq!(ingame.step(0.15, &audio), MovieStepOutcome::Playing);
        assert!(
            ingame.should_skip_on_touch(mk_touch(23, AppTouchPhase::Started, 1210.0, 655.0), 720.0),
            "nearby single-finger second tap inside window must skip in-game clip"
        );
    }
}
