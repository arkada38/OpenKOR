//! Thread-safe [`AudioEngine`] bridging [`MixerCore`] to `cpal` OS audio output
//! with silent headless/replay mode and Android `pause()`/`resume()` lifecycle.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, Stream, StreamConfig};
use openkor_vfs::Vfs;

use crate::AudioError;
use crate::mixer::{
    AviAudioFormat, AviEventCallback, DEFAULT_SAMPLE_RATE, MixerCore, MusicState, VoiceFormat,
    write_interleaved,
};
use crate::music::{AudioSource, MusicStream};

const MIX_CHUNK_FRAMES: usize = 512;

/// Configuration passed to [`AudioEngine::init`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AudioConfig {
    pub sample_rate: u32,
    pub silent: bool,
}

impl Default for AudioConfig {
    fn default() -> Self {
        Self {
            sample_rate: DEFAULT_SAMPLE_RATE,
            silent: false,
        }
    }
}

struct OutputLifecycle {
    initialized: bool,
    silent: bool,
    sample_rate: u32,
    stream: Option<Stream>,
    last_recovery_attempt: Option<Instant>,
    /// True when `resume()` failed to reopen an interactive stream (e.g. device unplugged at
    /// resume time), allowing `try_recover_stream()` to retry once a device returns.
    resume_failed: bool,
}

/// Pauses an interactive stream slot. If `pause` fails (e.g. Android AAudio disconnected
/// before suspend), keeps `paused = true` and drops the dead stream so the next `resume()`
/// rebuilds a fresh stream instead of staying permanently muted.
fn pause_stream_slot<S, PauseFn>(
    stream: &mut Option<S>,
    paused: &AtomicBool,
    pause: PauseFn,
) -> Result<(), AudioError>
where
    PauseFn: FnOnce(&S) -> Result<(), String>,
{
    if paused.swap(true, Ordering::AcqRel) {
        return Ok(());
    }
    if let Some(active) = stream.as_ref()
        && let Err(err) = pause(active)
    {
        log::warn!(
            "openkor-audio: stream.pause() failed ({err}); dropping dead stream for resume rebuild"
        );
        drop(stream.take());
        return Err(AudioError::Device(format!("failed to pause stream: {err}")));
    }
    Ok(())
}

/// Resumes an interactive stream slot, dropping and rebuilding the stream once if `play`
/// reports a disconnected/invalidated device (e.g. Android AAudio `StreamInvalidated`).
fn resume_stream_slot<S, PlayFn, OpenFn>(
    stream: &mut Option<S>,
    paused: &AtomicBool,
    play: PlayFn,
    open: OpenFn,
) -> Result<(), AudioError>
where
    PlayFn: FnOnce(&S) -> Result<(), String>,
    OpenFn: FnOnce() -> Result<S, AudioError>,
{
    if !paused.swap(false, Ordering::AcqRel) {
        return Ok(());
    }
    let needs_rebuild = match stream.as_ref() {
        Some(active) => play(active).err(),
        None => Some("stream previously invalidated".to_owned()),
    };
    if let Some(err) = needs_rebuild {
        log::warn!("openkor-audio: interactive resume needs stream rebuild ({err})");
        drop(stream.take());
        match open() {
            Ok(rebuilt) => {
                *stream = Some(rebuilt);
            }
            Err(rebuild_err) => {
                paused.store(true, Ordering::Release);
                return Err(AudioError::Device(format!(
                    "failed to resume stream ({err}) and rebuild failed: {rebuild_err}"
                )));
            }
        }
    }
    Ok(())
}

/// Top-level pure-Rust audio engine owning the software mixer and optional `cpal` stream.
///
/// Field declaration order (`lifecycle` before `mixer`) and [`Drop`] guarantee the
/// OS audio stream stops and joins before [`MixerCore`] / [`MusicStream`] drop.
///
/// Lock hierarchy (deadlock-free by construction):
/// 1. `lifecycle` -> `mixer` (never reversed).
/// 2. `AviCallbackGate::in_flight` is acquired strictly outside both `lifecycle` and `mixer`.
/// 3. `cpal::Stream` drop and music decoder `join()` run strictly outside `mixer`.
pub struct AudioEngine {
    lifecycle: Mutex<OutputLifecycle>,
    paused: Arc<AtomicBool>,
    stream_errored: Arc<AtomicBool>,
    mixer: Arc<Mutex<MixerCore>>,
}

impl AudioEngine {
    #[must_use]
    pub fn new() -> Self {
        Self {
            lifecycle: Mutex::new(OutputLifecycle {
                initialized: false,
                silent: false,
                sample_rate: DEFAULT_SAMPLE_RATE,
                stream: None,
                last_recovery_attempt: None,
                resume_failed: false,
            }),
            paused: Arc::new(AtomicBool::new(false)),
            stream_errored: Arc::new(AtomicBool::new(false)),
            mixer: Arc::new(Mutex::new(MixerCore::new(DEFAULT_SAMPLE_RATE))),
        }
    }

    fn lock_mixer(&self) -> std::sync::MutexGuard<'_, MixerCore> {
        self.mixer.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Initializes the audio engine in `silent` (headless/replay) or interactive `cpal` mode.
    ///
    /// Idempotent when already initialized; returns `Err` on interactive device failure
    /// without marking the engine initialized.
    pub fn init(&self, config: AudioConfig) -> Result<(), AudioError> {
        let mut life = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        if life.initialized {
            return Ok(());
        }

        let requested_rate = if config.sample_rate > 0 {
            config.sample_rate
        } else {
            DEFAULT_SAMPLE_RATE
        };
        self.paused.store(false, Ordering::Release);
        self.stream_errored.store(false, Ordering::Release);
        life.last_recovery_attempt = None;
        life.resume_failed = false;

        if config.silent {
            self.lock_mixer().set_output_sample_rate(requested_rate);
            life.initialized = true;
            life.silent = true;
            life.sample_rate = requested_rate;
            life.stream = None;
            return Ok(());
        }

        let stream = open_and_start_interactive_stream(
            requested_rate,
            &self.mixer,
            &self.paused,
            &self.stream_errored,
        )?;

        life.initialized = true;
        life.silent = false;
        life.sample_rate = requested_rate;
        life.stream = Some(stream);
        Ok(())
    }

    #[must_use]
    pub fn is_initialized(&self) -> bool {
        self.lifecycle
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .initialized
    }

    /// Shuts down OS audio playback, joins any music decoder thread, drains/signals active AVI,
    /// clears all 64 voice slots, and resets `paused = false` while preserving volumes.
    pub fn shutdown(&self) {
        let (old_music, old_avi) = {
            let mut life = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
            life.initialized = false;
            life.silent = false;
            life.sample_rate = DEFAULT_SAMPLE_RATE;
            life.last_recovery_attempt = None;
            life.resume_failed = false;
            self.paused.store(false, Ordering::Release);
            self.stream_errored.store(false, Ordering::Release);
            // Drop `cpal::Stream` while `mixer` is NOT locked so the RT callback thread exits cleanly.
            drop(life.stream.take());

            let mut m = self.lock_mixer();
            m.bump_shutdown_epoch();
            let old_music = m.take_music_decoder();
            let old_avi = m.avi_close();
            m.clear_voices();
            (old_music, old_avi)
        };

        // Join music decoder thread and drain/signal AVI callbacks outside all engine locks.
        drop(old_music);
        if let Some(avi_res) = old_avi {
            avi_res.finish();
        }
    }

    /// Pauses audio playback (Android `Suspended` lifecycle hook). Idempotent.
    ///
    /// If `stream.pause()` fails due to an invalidated device stream, retains `paused = true`
    /// and drops the dead stream so [`Self::resume`] rebuilds it cleanly.
    pub fn pause(&self) -> Result<(), AudioError> {
        let mut life = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        life.resume_failed = false;
        if !life.initialized || life.silent {
            self.paused.store(true, Ordering::Release);
            return Ok(());
        }
        pause_stream_slot(&mut life.stream, &self.paused, |stream| {
            stream.pause().map_err(|e| e.to_string())
        })
    }

    /// Resumes audio playback (Android `Resumed` lifecycle hook). Idempotent.
    ///
    /// Attempts a single interactive stream rebuild if `stream.play()` fails (e.g., Android
    /// AAudio `StreamInvalidated` after backgrounding or headphone/Bluetooth route changes).
    pub fn resume(&self) -> Result<(), AudioError> {
        self.resume_with_opener(|sample_rate| {
            open_and_start_interactive_stream(
                sample_rate,
                &self.mixer,
                &self.paused,
                &self.stream_errored,
            )
        })
    }

    fn resume_with_opener(
        &self,
        open: impl FnOnce(u32) -> Result<Stream, AudioError>,
    ) -> Result<(), AudioError> {
        let mut life = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        if !life.initialized || life.silent {
            life.resume_failed = false;
            self.paused.store(false, Ordering::Release);
            return Ok(());
        }
        let sample_rate = life.sample_rate;
        let res = resume_stream_slot(
            &mut life.stream,
            &self.paused,
            |stream| stream.play().map_err(|e| e.to_string()),
            || {
                self.stream_errored.store(false, Ordering::Release);
                open(sample_rate)
            },
        );
        match res {
            Ok(()) => {
                life.resume_failed = false;
                self.stream_errored.store(false, Ordering::Release);
                Ok(())
            }
            Err(err) => {
                // Keep recovery armed so `try_recover_stream()` retries once an output device returns.
                life.resume_failed = true;
                self.stream_errored.store(true, Ordering::Release);
                Err(err)
            }
        }
    }

    /// Rebuilds the interactive `cpal` output stream after a runtime device disconnect/error
    /// (with a 1-second retry cooldown). No-op when silent, paused, or uninitialized.
    pub fn try_recover_stream(&self) -> bool {
        if !self.stream_errored.load(Ordering::Acquire) {
            return false;
        }
        let mut life = self.lifecycle.lock().unwrap_or_else(|e| e.into_inner());
        if !life.initialized
            || life.silent
            || (self.paused.load(Ordering::Acquire) && !life.resume_failed)
        {
            return false;
        }
        let now = Instant::now();
        if let Some(prev) = life.last_recovery_attempt
            && now.duration_since(prev) < Duration::from_secs(1)
        {
            return false;
        }
        life.last_recovery_attempt = Some(now);
        // Drop the dying stream BEFORE clearing `stream_errored` so a teardown error callback
        // on the old stream cannot re-arm recovery for the freshly opened replacement.
        drop(life.stream.take());
        self.stream_errored.store(false, Ordering::Release);
        let was_resume_failed = life.resume_failed;
        if was_resume_failed {
            self.paused.store(false, Ordering::Release);
        }
        match open_and_start_interactive_stream(
            life.sample_rate,
            &self.mixer,
            &self.paused,
            &self.stream_errored,
        ) {
            Ok(rebuilt) => {
                life.stream = Some(rebuilt);
                life.resume_failed = false;
                log::info!("openkor-audio: recovered output stream after device error");
                true
            }
            Err(err) => {
                if was_resume_failed {
                    self.paused.store(true, Ordering::Release);
                }
                self.stream_errored.store(true, Ordering::Release);
                log::warn!("openkor-audio: output stream recovery failed (will retry): {err}");
                false
            }
        }
    }

    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Acquire)
    }

    pub fn set_master_volume(&self, volume: f32) {
        self.lock_mixer().set_master_volume(volume);
    }

    #[must_use]
    pub fn master_volume(&self) -> f32 {
        self.lock_mixer().master_volume()
    }

    pub fn voice_alloc(
        &self,
        fmt: VoiceFormat,
        pcm_data: &[u8],
        looping: bool,
    ) -> Result<u32, AudioError> {
        self.lock_mixer().voice_alloc(fmt, pcm_data, looping)
    }

    pub fn voice_play(&self, voice_id: u32, looping: bool) {
        self.lock_mixer().voice_play(voice_id, looping);
    }

    pub fn voice_stop(&self, voice_id: u32) {
        self.lock_mixer().voice_stop(voice_id);
    }

    pub fn voice_set_volume(&self, voice_id: u32, millibels: i32) {
        self.lock_mixer().voice_set_volume(voice_id, millibels);
    }

    pub fn voice_set_pan(&self, voice_id: u32, millibels_pan: i32) {
        self.lock_mixer().voice_set_pan(voice_id, millibels_pan);
    }

    pub fn voice_set_frequency(&self, voice_id: u32, freq: i32) {
        self.lock_mixer().voice_set_frequency(voice_id, freq);
    }

    #[must_use]
    pub fn voice_is_playing(&self, voice_id: u32) -> bool {
        self.lock_mixer().voice_is_playing(voice_id)
    }

    pub fn voice_free(&self, voice_id: u32) {
        self.lock_mixer().voice_free(voice_id);
    }

    /// Opens a streaming music track from any [`AudioSource`], probing and validating
    /// unlocked while guarding against concurrent [`Self::shutdown`] via `shutdown_epoch`.
    pub fn open_music_source(
        &self,
        source: Box<dyn AudioSource>,
        ext_hint: Option<&str>,
    ) -> Result<(), AudioError> {
        let epoch = self.lock_mixer().shutdown_epoch();
        let stream = MusicStream::open_source(source, ext_hint)?;
        self.install_opened_music(stream, epoch)
    }

    /// Opens a streaming music track from owned bytes.
    pub fn open_music_bytes(
        &self,
        bytes: Vec<u8>,
        ext_hint: Option<&str>,
    ) -> Result<(), AudioError> {
        let epoch = self.lock_mixer().shutdown_epoch();
        let stream = MusicStream::open_bytes(bytes, ext_hint)?;
        self.install_opened_music(stream, epoch)
    }

    /// Opens a streaming music track via [`openkor_vfs::Vfs`] (zero direct `std::fs`).
    pub fn open_music_vfs(&self, vfs: &dyn Vfs, path: &str) -> Result<(), AudioError> {
        let epoch = self.lock_mixer().shutdown_epoch();
        let stream = MusicStream::open_vfs(vfs, path)?;
        self.install_opened_music(stream, epoch)
    }

    fn install_opened_music(
        &self,
        mut stream: MusicStream,
        expected_epoch: u64,
    ) -> Result<(), AudioError> {
        let old_handle = {
            let mut m = self.lock_mixer();
            if m.shutdown_epoch() != expected_epoch {
                let aborted = stream.take_decoder_handle();
                drop(m);
                drop(aborted);
                return Err(AudioError::EngineShutdown);
            }
            m.install_music(stream)
        };
        drop(old_handle);
        Ok(())
    }

    pub fn music_play(&self) -> bool {
        self.lock_mixer().music_play()
    }

    pub fn music_stop(&self) {
        self.lock_mixer().music_stop();
    }

    pub fn music_close(&self) {
        let old_handle = self.lock_mixer().take_music_decoder();
        drop(old_handle);
    }

    pub fn music_set_volume(&self, linear_volume: f64) {
        self.lock_mixer().music_set_volume(linear_volume);
    }

    #[must_use]
    pub fn music_get_state(&self) -> MusicState {
        self.lock_mixer().music_get_state()
    }

    pub fn avi_open(
        &self,
        fmt: AviAudioFormat,
        block_bytes: u32,
        on_block: Option<AviEventCallback>,
        on_stop: Option<AviEventCallback>,
    ) -> Result<(), AudioError> {
        let prev = self
            .lock_mixer()
            .avi_open(fmt, block_bytes, on_block, on_stop)?;
        if let Some(res) = prev {
            res.finish();
        }
        Ok(())
    }

    pub fn avi_write(&self, pcm_data: &[u8]) -> bool {
        self.lock_mixer().avi_write(pcm_data)
    }

    pub fn avi_start(&self) -> bool {
        self.lock_mixer().avi_start()
    }

    pub fn avi_stop(&self) {
        if let Some((gate, cb)) = self.lock_mixer().avi_stop() {
            gate.invoke_if_active(&cb);
        }
    }

    pub fn avi_close(&self) {
        let prev = self.lock_mixer().avi_close();
        if let Some(res) = prev {
            res.finish();
        }
    }

    #[must_use]
    pub fn avi_played_bytes(&self) -> u64 {
        self.lock_mixer().avi_played_bytes()
    }
}

impl Default for AudioEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for AudioEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn is_supported_sample_format(fmt: SampleFormat) -> bool {
    matches!(
        fmt,
        SampleFormat::F32
            | SampleFormat::I16
            | SampleFormat::U16
            | SampleFormat::I32
            | SampleFormat::U8
            | SampleFormat::F64
    )
}

fn apply_preferred_buffer_size(
    host: &cpal::Host,
    cfg: &mut StreamConfig,
    supported: cpal::SupportedBufferSize,
) {
    #[cfg(target_os = "linux")]
    if host.id() == cpal::HostId::PulseAudio
        && let cpal::SupportedBufferSize::Range { min, max } = supported
    {
        // PulseAudio's `BufferSize::Default` sends `u32::MAX` (~2 s server buffer), stalling
        // SFX responsiveness and AVI block events; clamp to a ~21-23 ms callback period.
        cfg.buffer_size = cpal::BufferSize::Fixed(1024_u32.clamp(min, max));
    }
    #[cfg(not(target_os = "linux"))]
    let _ = (host, cfg, supported);
}

fn select_device_config(
    host: &cpal::Host,
    device: &cpal::Device,
    requested_rate: u32,
) -> Result<(StreamConfig, SampleFormat), AudioError> {
    if let Ok(default_cfg) = device.default_output_config()
        && is_supported_sample_format(default_cfg.sample_format())
        && default_cfg.channels() >= 1
        && default_cfg.sample_rate() > 0
    {
        let fmt = default_cfg.sample_format();
        let supported_buf = *default_cfg.buffer_size();
        let mut cfg: StreamConfig = default_cfg.into();
        apply_preferred_buffer_size(host, &mut cfg, supported_buf);
        return Ok((cfg, fmt));
    }

    let ranges = device
        .supported_output_configs()
        .map_err(|e| AudioError::Device(format!("failed to query output configs: {e}")))?;

    let mut best: Option<(StreamConfig, SampleFormat, u8)> = None;
    for range in ranges {
        let fmt = range.sample_format();
        if !is_supported_sample_format(fmt) || range.channels() == 0 {
            continue;
        }
        let fmt_rank = match fmt {
            SampleFormat::F32 => 4,
            SampleFormat::I16 => 3,
            SampleFormat::U16 => 2,
            _ => 1,
        };
        let ch_rank = match range.channels() {
            2 => 20,
            3.. => 10,
            _ => 0,
        };
        let score = ch_rank + fmt_rank;
        let rate = requested_rate.clamp(range.min_sample_rate(), range.max_sample_rate());
        if rate == 0 {
            continue;
        }
        let supported_buf = *range.buffer_size();
        let mut cfg: StreamConfig = range.with_sample_rate(rate).into();
        apply_preferred_buffer_size(host, &mut cfg, supported_buf);
        if best.as_ref().is_none_or(|(_, _, s)| score > *s) {
            best = Some((cfg, fmt, score));
        }
    }

    best.map(|(cfg, fmt, _)| (cfg, fmt))
        .ok_or(AudioError::UnsupportedOutputFormat)
}

fn build_typed_stream<T>(
    device: &cpal::Device,
    config: &StreamConfig,
    mixer: Arc<Mutex<MixerCore>>,
    paused: Arc<AtomicBool>,
    stream_errored: Arc<AtomicBool>,
) -> Result<Stream, AudioError>
where
    T: cpal::SizedSample + Sample + FromSample<f32>,
{
    let channels = usize::from(config.channels);
    device
        .build_output_stream(
            *config,
            move |data: &mut [T], _info: &cpal::OutputCallbackInfo| {
                if paused.load(Ordering::Acquire) {
                    data.fill(T::from_sample(0.0_f32));
                    return;
                }
                if channels == 0 {
                    return;
                }
                let mut stereo = [0.0_f32; MIX_CHUNK_FRAMES * 2];
                for chunk in data.chunks_mut(MIX_CHUNK_FRAMES * channels) {
                    let frames = chunk.len() / channels;
                    if frames == 0 {
                        chunk.fill(T::from_sample(0.0_f32));
                        continue;
                    }
                    let events = {
                        let mut m = mixer.lock().unwrap_or_else(|e| e.into_inner());
                        m.render_stereo_f32(&mut stereo[..frames * 2])
                    };
                    // Strictly outside `mixer` lock, guarded by per-stream `AviCallbackGate`.
                    events.dispatch();
                    write_interleaved(&stereo[..frames * 2], chunk, channels);
                }
            },
            move |err| {
                stream_errored.store(true, Ordering::Release);
                log::warn!("cpal output stream error: {err}");
            },
            None,
        )
        .map_err(|e| AudioError::Device(format!("failed to build output stream: {e}")))
}

fn try_open_on_host(
    host: &cpal::Host,
    requested_rate: u32,
    mixer: &Arc<Mutex<MixerCore>>,
    paused: &Arc<AtomicBool>,
    stream_errored: &Arc<AtomicBool>,
) -> Result<Stream, AudioError> {
    let device = host
        .default_output_device()
        .ok_or(AudioError::NoOutputDevice)?;
    let (stream_config, sample_format) = select_device_config(host, &device, requested_rate)?;
    let device_rate = stream_config.sample_rate;

    mixer
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .set_output_sample_rate(device_rate);

    let m = Arc::clone(mixer);
    let p = Arc::clone(paused);
    let e = Arc::clone(stream_errored);
    let stream = match sample_format {
        SampleFormat::F32 => build_typed_stream::<f32>(&device, &stream_config, m, p, e)?,
        SampleFormat::I16 => build_typed_stream::<i16>(&device, &stream_config, m, p, e)?,
        SampleFormat::U16 => build_typed_stream::<u16>(&device, &stream_config, m, p, e)?,
        SampleFormat::I32 => build_typed_stream::<i32>(&device, &stream_config, m, p, e)?,
        SampleFormat::U8 => build_typed_stream::<u8>(&device, &stream_config, m, p, e)?,
        SampleFormat::F64 => build_typed_stream::<f64>(&device, &stream_config, m, p, e)?,
        _ => return Err(AudioError::UnsupportedOutputFormat),
    };
    if let Err(err) = stream.play() {
        drop(stream);
        return Err(AudioError::Device(format!("failed to start stream: {err}")));
    }
    Ok(stream)
}

fn open_and_start_interactive_stream(
    requested_rate: u32,
    mixer: &Arc<Mutex<MixerCore>>,
    paused: &Arc<AtomicBool>,
    stream_errored: &Arc<AtomicBool>,
) -> Result<Stream, AudioError> {
    let default_host = cpal::default_host();
    let default_id = default_host.id();
    let mut last_err =
        match try_open_on_host(&default_host, requested_rate, mixer, paused, stream_errored) {
            Ok(ok) => return Ok(ok),
            Err(err) => err,
        };

    for host_id in cpal::available_hosts() {
        if host_id == default_id {
            continue;
        }
        if let Ok(host) = cpal::host_from_id(host_id) {
            match try_open_on_host(&host, requested_rate, mixer, paused, stream_errored) {
                Ok(ok) => return Ok(ok),
                Err(err) => last_err = err,
            }
        }
    }
    Err(last_err)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mixer::AviCallbackGate;
    use openkor_vfs::MemoryVfs;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;
    use std::thread;
    use std::time::Duration;

    fn make_short_wav_bytes(samples: usize) -> Vec<u8> {
        let data_bytes = (samples * 2) as u32;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&22_050u32.to_le_bytes());
        out.extend_from_slice(&44_100u32.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        out.resize(44 + data_bytes as usize, 0);
        out
    }

    #[test]
    fn silent_mode_invariance_volume_persistence_and_pause_resume() {
        let engine = AudioEngine::new();
        // Pause/resume before init are idempotent no-ops; volumes persist across init/shutdown.
        engine.set_master_volume(0.75);
        engine.music_set_volume(0.4);
        assert!(engine.pause().is_ok());
        assert!(engine.resume().is_ok());

        engine
            .init(AudioConfig {
                sample_rate: 44_100,
                silent: true,
            })
            .unwrap();
        // Idempotent second init succeeds.
        engine
            .init(AudioConfig {
                sample_rate: 48_000,
                silent: true,
            })
            .unwrap();
        assert!(engine.is_initialized());
        assert_eq!(engine.master_volume(), 0.75);

        let vid = engine
            .voice_alloc(
                VoiceFormat {
                    sample_rate: 22_050,
                    channels: 1,
                    bits_per_sample: 16,
                },
                &[0u8; 32],
                false,
            )
            .unwrap();
        engine.voice_play(vid, false);

        let vfs = MemoryVfs::new();
        vfs.create_dir_all("music").unwrap();
        vfs.write("music/short.wav", &make_short_wav_bytes(16))
            .unwrap();
        engine.open_music_vfs(&vfs, "MUSIC\\SHORT.WAV").unwrap();
        assert!(engine.music_play());
        assert_eq!(engine.music_get_state(), MusicState::Playing);

        let stop_count = Arc::new(AtomicUsize::new(0));
        let sc = Arc::clone(&stop_count);
        engine
            .avi_open(
                AviAudioFormat {
                    sample_rate: 22_050,
                    channels: 1,
                    bits_per_sample: 16,
                    block_align: 2,
                },
                64,
                None,
                Some(Arc::new(move || {
                    sc.fetch_add(1, Ordering::SeqCst);
                })),
            )
            .unwrap();
        assert!(engine.avi_write(&[0u8; 128]));
        assert!(engine.avi_start());

        // 100 ms wall-clock sleep must not advance silent audio state.
        thread::sleep(Duration::from_millis(100));
        assert!(engine.voice_is_playing(vid));
        assert_eq!(engine.music_get_state(), MusicState::Playing);
        assert_eq!(engine.avi_played_bytes(), 0);

        // Pause/resume are idempotent in silent mode and reset on shutdown.
        engine.pause().unwrap();
        engine.pause().unwrap();
        assert!(engine.is_paused());
        engine.shutdown();
        assert!(!engine.is_initialized());
        assert!(!engine.is_paused());
        assert_eq!(
            stop_count.load(Ordering::SeqCst),
            1,
            "shutdown stops active AVI and signals on_stop"
        );
        assert_eq!(
            engine.master_volume(),
            0.75,
            "master volume persists across shutdown"
        );
    }

    #[test]
    fn avi_callback_gate_drains_in_flight_and_prevents_post_close_dispatch() {
        let gate = Arc::new(AviCallbackGate::new());
        let entered = Arc::new(Barrier::new(2));
        let finish_flag = Arc::new(AtomicBool::new(false));
        let post_close_calls = Arc::new(AtomicUsize::new(0));

        let g1 = Arc::clone(&gate);
        let b1 = Arc::clone(&entered);
        let f1 = Arc::clone(&finish_flag);
        let cb: AviEventCallback = Arc::new(move || {
            b1.wait();
            thread::sleep(Duration::from_millis(30));
            f1.store(true, Ordering::Release);
        });

        let rt = thread::spawn(move || {
            g1.invoke_if_active(&cb);
        });

        // Wait until RT callback is inside `on_block`, then cancel_and_drain.
        entered.wait();
        gate.cancel_and_drain();
        assert!(
            finish_flag.load(Ordering::Acquire),
            "cancel_and_drain must block until active on_block completes"
        );
        rt.join().unwrap();

        // Subsequent dispatches on canceled gate must never invoke callback.
        let pc = Arc::clone(&post_close_calls);
        let cb2: AviEventCallback = Arc::new(move || {
            pc.fetch_add(1, Ordering::SeqCst);
        });
        gate.invoke_if_active(&cb2);
        assert_eq!(post_close_calls.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn avi_on_block_can_reenter_engine_queries_without_deadlock() {
        let engine = Arc::new(AudioEngine::new());
        engine
            .init(AudioConfig {
                sample_rate: 22_050,
                silent: true,
            })
            .unwrap();

        let eng_cb = Arc::clone(&engine);
        let seen_played = Arc::new(AtomicUsize::new(0));
        let sp = Arc::clone(&seen_played);
        engine
            .avi_open(
                AviAudioFormat {
                    sample_rate: 22_050,
                    channels: 1,
                    bits_per_sample: 16,
                    block_align: 2,
                },
                32,
                Some(Arc::new(move || {
                    let bytes = eng_cb.avi_played_bytes() as usize;
                    sp.store(bytes, Ordering::SeqCst);
                })),
                None,
            )
            .unwrap();
        assert!(engine.avi_write(&[0u8; 64]));
        assert!(engine.avi_start());

        // Simulate RT chunk: lock mixer, render, unlock mixer, dispatch out-of-lock.
        let mut stereo = [0.0f32; 64];
        let events = {
            let mut m = engine.lock_mixer();
            m.render_stereo_f32(&mut stereo)
        };
        events.dispatch();
        assert_eq!(seen_played.load(Ordering::SeqCst), 64);
    }

    #[test]
    fn shutdown_epoch_rejects_stale_unlocked_music_install() {
        let engine = AudioEngine::new();
        engine
            .init(AudioConfig {
                sample_rate: 44_100,
                silent: true,
            })
            .unwrap();

        let stale_epoch = engine.lock_mixer().shutdown_epoch();
        let stream = MusicStream::open_bytes(make_short_wav_bytes(32), Some("wav")).unwrap();

        // Simulate concurrent shutdown incrementing epoch before install.
        engine.shutdown();
        let res = engine.install_opened_music(stream, stale_epoch);
        assert!(matches!(res, Err(AudioError::EngineShutdown)));
        assert_eq!(engine.music_get_state(), MusicState::Stopped);
        assert!(!engine.music_play());
    }

    #[test]
    fn avi_stop_racing_avi_close_drains_on_stop_before_close_returns() {
        let engine = Arc::new(AudioEngine::new());
        engine
            .init(AudioConfig {
                sample_rate: 22_050,
                silent: true,
            })
            .unwrap();

        let entered = Arc::new(Barrier::new(2));
        let stop_finished = Arc::new(AtomicBool::new(false));
        let b1 = Arc::clone(&entered);
        let f1 = Arc::clone(&stop_finished);
        engine
            .avi_open(
                AviAudioFormat {
                    sample_rate: 22_050,
                    channels: 1,
                    bits_per_sample: 16,
                    block_align: 2,
                },
                64,
                None,
                Some(Arc::new(move || {
                    b1.wait();
                    thread::sleep(Duration::from_millis(30));
                    f1.store(true, Ordering::Release);
                })),
            )
            .unwrap();
        assert!(engine.avi_start());

        let eng_stop = Arc::clone(&engine);
        let stopper = thread::spawn(move || {
            eng_stop.avi_stop();
        });

        // Wait until `avi_stop()` has entered `on_stop` outside `mixer`, then call `avi_close()`.
        entered.wait();
        engine.avi_close();
        assert!(
            stop_finished.load(Ordering::Acquire),
            "avi_close() must wait for an in-flight avi_stop() callback before returning"
        );
        stopper.join().unwrap();
    }

    #[test]
    fn resume_stream_slot_rebuilds_invalidated_stream_and_recovers_after_failed_rebuild() {
        let paused = AtomicBool::new(true);
        let mut stream = Some(1u32);

        // 1. Normal play succeeds without rebuild.
        resume_stream_slot(&mut stream, &paused, |_| Ok(()), || Ok(99)).unwrap();
        assert!(!paused.load(Ordering::Acquire));
        assert_eq!(stream, Some(1));

        // Idempotent when already running.
        resume_stream_slot(
            &mut stream,
            &paused,
            |_| Err("must not be called".to_owned()),
            || Ok(99),
        )
        .unwrap();
        assert_eq!(stream, Some(1));

        // 2. Disconnected stream fails play -> drops stale stream and installs rebuilt stream.
        paused.store(true, Ordering::Release);
        resume_stream_slot(
            &mut stream,
            &paused,
            |_| Err("AAUDIO_ERROR_DISCONNECTED".to_owned()),
            || Ok(2),
        )
        .unwrap();
        assert!(!paused.load(Ordering::Acquire));
        assert_eq!(stream, Some(2));

        // 3. Failed rebuild restores paused=true and clears stale stream slot.
        paused.store(true, Ordering::Release);
        let err = resume_stream_slot(
            &mut stream,
            &paused,
            |_| Err("StreamInvalidated".to_owned()),
            || Err(AudioError::Device("no output device".to_owned())),
        );
        assert!(matches!(err, Err(AudioError::Device(_))));
        assert!(paused.load(Ordering::Acquire));
        assert_eq!(stream, None);

        // 4. Subsequent resume with stream=None retries open and recovers cleanly.
        resume_stream_slot(
            &mut stream,
            &paused,
            |_| unreachable!("no active stream to play"),
            || Ok(3),
        )
        .unwrap();
        assert!(!paused.load(Ordering::Acquire));
        assert_eq!(stream, Some(3));

        // 5. Failed pause() on an already-disconnected stream drops it, keeps paused=true,
        // and allows the following resume() to rebuild cleanly.
        let pause_err = pause_stream_slot(&mut stream, &paused, |_| {
            Err("AAUDIO_ERROR_DISCONNECTED".to_owned())
        });
        assert!(matches!(pause_err, Err(AudioError::Device(_))));
        assert!(paused.load(Ordering::Acquire));
        assert_eq!(stream, None);

        resume_stream_slot(
            &mut stream,
            &paused,
            |_| unreachable!("dead stream was dropped on pause failure"),
            || Ok(4),
        )
        .unwrap();
        assert!(!paused.load(Ordering::Acquire));
        assert_eq!(stream, Some(4));
    }

    #[test]
    fn try_recover_stream_is_noop_when_uninitialized_silent_or_paused() {
        let engine = AudioEngine::new();
        engine.stream_errored.store(true, Ordering::Release);
        assert!(
            !engine.try_recover_stream(),
            "uninitialized engine must not attempt stream recovery"
        );

        engine
            .init(AudioConfig {
                sample_rate: DEFAULT_SAMPLE_RATE,
                silent: true,
            })
            .unwrap();
        engine.stream_errored.store(true, Ordering::Release);
        assert!(
            !engine.try_recover_stream(),
            "silent engine must not attempt OS stream recovery"
        );

        engine.pause().unwrap();
        assert!(
            !engine.try_recover_stream(),
            "paused engine must not attempt OS stream recovery"
        );

        // Failed interactive resume must arm `stream_errored` + `resume_failed`, and a
        // subsequent `pause()` must disarm `resume_failed` so suspended sessions stay quiet.
        {
            let mut life = engine.lifecycle.lock().unwrap();
            life.initialized = true;
            life.silent = false;
            life.stream = None;
        }
        engine.paused.store(true, Ordering::Release);
        engine.stream_errored.store(false, Ordering::Release);
        assert!(
            engine
                .resume_with_opener(|_| Err(AudioError::Device("unplugged".into())))
                .is_err()
        );
        assert!(engine.stream_errored.load(Ordering::Acquire));
        assert!(engine.lifecycle.lock().unwrap().resume_failed);
        assert!(engine.paused.load(Ordering::Acquire));
        engine.pause().unwrap();
        assert!(!engine.lifecycle.lock().unwrap().resume_failed);
        assert!(!engine.try_recover_stream());
        engine.shutdown();
    }
}
