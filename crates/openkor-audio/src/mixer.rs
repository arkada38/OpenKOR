//! Hardware-independent stereo `f32` software mixer (`MixerCore`).

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use cpal::{FromSample, Sample};

use crate::AudioError;
use crate::music::{MusicDecoderHandle, MusicStream};

/// Maximum simultaneous PCM voice slots (1-based IDs `1..=64`).
pub const MAX_VOICES: usize = 64;

/// Default output sample rate when caller passes `0` or initializes in silent mode.
pub const DEFAULT_SAMPLE_RATE: u32 = 44_100;

/// Maximum buffered stereo frames in the AVI queue (~32 MiB, ~87 s at 48 kHz).
pub const MAX_AVI_QUEUE_FRAMES: usize = 4 * 1024 * 1024;

#[inline]
fn clamp_audio_sample(s: f32) -> f32 {
    if s.is_nan() { 0.0 } else { s.clamp(-1.0, 1.0) }
}

/// Thread-safe event callback invoked for AVI block-boundary and stop signals.
pub type AviEventCallback = Arc<dyn Fn() + Send + Sync>;

/// DirectShow-compatible music playback state (`1 = stopped`, `2 = paused`, `3 = playing`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum MusicState {
    Stopped = 1,
    Paused = 2,
    Playing = 3,
}

/// PCM voice descriptor (unpacked from `WAVEFORMATEX`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VoiceFormat {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
}

/// Streaming AVI audio descriptor (unpacked from `WAVEFORMATEX`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AviAudioFormat {
    pub sample_rate: u32,
    pub channels: u16,
    pub bits_per_sample: u16,
    pub block_align: u16,
}

/// Converts DirectSound hundredths of a decibel (`[-10000, 0]`) to linear gain `[0.0, 1.0]`.
#[must_use]
pub fn millibels_to_gain(mb: i32) -> f32 {
    if mb <= -10_000 {
        return 0.0;
    }
    if mb >= 0 {
        return 1.0;
    }
    10.0_f32.powf(mb as f32 / 2000.0)
}

#[inline]
fn sanitize_unit_volume(v: f32) -> f32 {
    if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) }
}

/// Owned PCM sample storage copied at voice allocation time.
enum VoicePcm {
    U8Mono(Vec<u8>),
    U8Stereo(Vec<[u8; 2]>),
    I16Mono(Vec<i16>),
    I16Stereo(Vec<[i16; 2]>),
}

impl VoicePcm {
    fn from_bytes(fmt: VoiceFormat, data: &[u8]) -> Result<Self, AudioError> {
        if fmt.sample_rate == 0 {
            return Err(AudioError::InvalidInput("voice sample_rate must be > 0"));
        }
        match (fmt.bits_per_sample, fmt.channels) {
            (8, 1) => {
                if data.is_empty() {
                    return Err(AudioError::InvalidInput("voice PCM has zero frames"));
                }
                Ok(Self::U8Mono(data.to_vec()))
            }
            (8, 2) => {
                let mut frames = Vec::with_capacity(data.len() / 2);
                for ch in data.as_chunks::<2>().0 {
                    frames.push([ch[0], ch[1]]);
                }
                if frames.is_empty() {
                    return Err(AudioError::InvalidInput("voice PCM has zero frames"));
                }
                Ok(Self::U8Stereo(frames))
            }
            (16, 1) => {
                let mut frames = Vec::with_capacity(data.len() / 2);
                for ch in data.as_chunks::<2>().0 {
                    frames.push(i16::from_le_bytes([ch[0], ch[1]]));
                }
                if frames.is_empty() {
                    return Err(AudioError::InvalidInput("voice PCM has zero frames"));
                }
                Ok(Self::I16Mono(frames))
            }
            (16, 2) => {
                let mut frames = Vec::with_capacity(data.len() / 4);
                for ch in data.as_chunks::<4>().0 {
                    frames.push([
                        i16::from_le_bytes([ch[0], ch[1]]),
                        i16::from_le_bytes([ch[2], ch[3]]),
                    ]);
                }
                if frames.is_empty() {
                    return Err(AudioError::InvalidInput("voice PCM has zero frames"));
                }
                Ok(Self::I16Stereo(frames))
            }
            _ => Err(AudioError::InvalidInput(
                "voice format must be 8/16-bit mono or stereo",
            )),
        }
    }

    #[inline]
    fn frame_count(&self) -> usize {
        match self {
            Self::U8Mono(v) => v.len(),
            Self::U8Stereo(v) => v.len(),
            Self::I16Mono(v) => v.len(),
            Self::I16Stereo(v) => v.len(),
        }
    }

    #[inline]
    fn sample_lerp(&self, idx0: usize, idx1: usize, frac: f32) -> [f32; 2] {
        match self {
            Self::U8Mono(v) => {
                let s0 = (f32::from(v[idx0]) - 128.0) / 128.0;
                let s1 = (f32::from(v[idx1]) - 128.0) / 128.0;
                let s = s0 + frac * (s1 - s0);
                [s, s]
            }
            Self::U8Stereo(v) => {
                let s0l = (f32::from(v[idx0][0]) - 128.0) / 128.0;
                let s1l = (f32::from(v[idx1][0]) - 128.0) / 128.0;
                let s0r = (f32::from(v[idx0][1]) - 128.0) / 128.0;
                let s1r = (f32::from(v[idx1][1]) - 128.0) / 128.0;
                [s0l + frac * (s1l - s0l), s0r + frac * (s1r - s0r)]
            }
            Self::I16Mono(v) => {
                let s0 = f32::from(v[idx0]) / 32_768.0;
                let s1 = f32::from(v[idx1]) / 32_768.0;
                let s = s0 + frac * (s1 - s0);
                [s, s]
            }
            Self::I16Stereo(v) => {
                let s0l = f32::from(v[idx0][0]) / 32_768.0;
                let s1l = f32::from(v[idx1][0]) / 32_768.0;
                let s0r = f32::from(v[idx0][1]) / 32_768.0;
                let s1r = f32::from(v[idx1][1]) / 32_768.0;
                [s0l + frac * (s1l - s0l), s0r + frac * (s1r - s0r)]
            }
        }
    }
}

/// Preserves pitch intent cleanly across output sample-rate changes even for `base_freq <= 5000`.
#[derive(Debug, Clone, Copy)]
enum FreqMode {
    Base,
    Ratio(f64),
    RawHz(f64),
}

impl FreqMode {
    fn from_param(freq: i32) -> Self {
        if freq == 0 || freq == 1000 {
            Self::Base
        } else if freq < 100 {
            Self::Ratio(0.1)
        } else if freq <= 5000 {
            Self::Ratio(f64::from(freq) / 1000.0)
        } else {
            Self::RawHz(f64::from(freq))
        }
    }

    fn step_per_sample(self, base_rate: u32, output_rate: u32) -> f64 {
        let out = f64::from(output_rate.max(1));
        let base = f64::from(base_rate);
        let step = match self {
            Self::Base => base / out,
            Self::Ratio(r) => (base * r) / out,
            Self::RawHz(hz) => hz / out,
        };
        if step > 0.0 { step } else { 1.0 }
    }
}

struct VoiceSlot {
    pcm: VoicePcm,
    sample_rate: u32,
    freq_mode: FreqMode,
    step_per_sample: f64,
    volume_mb: i32,
    pan_mb: i32,
    gain_left: f32,
    gain_right: f32,
    sample_pos: f64,
    looping: bool,
    playing: bool,
}

impl VoiceSlot {
    fn update_gain(&mut self, master_volume: f32) {
        let vol = millibels_to_gain(self.volume_mb) * master_volume;
        let mut left = vol;
        let mut right = vol;
        if self.pan_mb < 0 {
            right *= millibels_to_gain(self.pan_mb);
        } else if self.pan_mb > 0 {
            left *= millibels_to_gain(-self.pan_mb);
        }
        self.gain_left = left;
        self.gain_right = right;
    }

    fn update_step(&mut self, output_rate: u32) {
        self.step_per_sample = self
            .freq_mode
            .step_per_sample(self.sample_rate, output_rate);
    }
}

/// Per-AVI-stream callback gate preventing post-close execution of out-of-lock `on_block`.
///
/// Lock order invariant: `in_flight` is acquired **only outside** the mixer mutex,
/// so `on_block` may safely query the engine without deadlocking while `avi_close()`
/// waits for any active invocation to finish before callers destroy event handles.
pub struct AviCallbackGate {
    canceled: AtomicBool,
    in_flight: Mutex<()>,
}

impl AviCallbackGate {
    #[must_use]
    pub fn new() -> Self {
        Self {
            canceled: AtomicBool::new(false),
            in_flight: Mutex::new(()),
        }
    }

    /// Invokes `cb` if this AVI stream has not been closed/canceled.
    pub fn invoke_if_active(&self, cb: &AviEventCallback) {
        let _guard = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
        if !self.canceled.load(Ordering::Acquire) {
            cb();
        }
    }

    /// Cancels future callbacks and blocks until any currently running `on_block` finishes.
    pub fn cancel_and_drain(&self) {
        self.canceled.store(true, Ordering::Release);
        let _guard = self.in_flight.lock().unwrap_or_else(|e| e.into_inner());
    }
}

impl Default for AviCallbackGate {
    fn default() -> Self {
        Self::new()
    }
}

/// Out-of-lock events returned by [`MixerCore::render_stereo_f32`].
pub struct MixerRenderEvents {
    pub avi_block: Option<(Arc<AviCallbackGate>, AviEventCallback)>,
}

impl MixerRenderEvents {
    /// Dispatches pending events strictly outside the mixer mutex.
    pub fn dispatch(self) {
        if let Some((gate, cb)) = self.avi_block {
            gate.invoke_if_active(&cb);
        }
    }
}

/// Resources returned by closing/replacing an AVI stream to finish strictly outside locks.
pub struct AviClosedResources {
    pub on_stop: Option<AviEventCallback>,
    pub gate: Arc<AviCallbackGate>,
}

impl AviClosedResources {
    /// Drains any active `on_block` callback and then fires `on_stop` (if stream was playing).
    pub fn finish(self) {
        self.gate.cancel_and_drain();
        if let Some(cb) = self.on_stop {
            cb();
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AviSampleBits {
    U8,
    I16,
    I32,
}

impl AviSampleBits {
    fn byte_width(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::I16 => 2,
            Self::I32 => 4,
        }
    }
}

struct AviStreamState {
    src_rate: u32,
    src_channels: usize,
    src_bits: AviSampleBits,
    frame_stride: usize,
    block_bytes: u32,
    playing: bool,
    written_bytes: u64,
    played_bytes_frac: f64,
    notified_block: u64,
    pending_bytes: Vec<u8>,
    pcm_queue: VecDeque<[f32; 2]>,
    cur: Option<[f32; 2]>,
    next: Option<[f32; 2]>,
    frac: f64,
    on_block: Option<AviEventCallback>,
    on_stop: Option<AviEventCallback>,
    gate: Arc<AviCallbackGate>,
}

impl AviStreamState {
    fn new(
        fmt: AviAudioFormat,
        block_bytes: u32,
        on_block: Option<AviEventCallback>,
        on_stop: Option<AviEventCallback>,
    ) -> Result<Self, AudioError> {
        let channels = if fmt.channels == 0 {
            1usize
        } else if fmt.channels <= 8 {
            usize::from(fmt.channels)
        } else {
            return Err(AudioError::InvalidInput("AVI channels must be in 0..=8"));
        };
        let src_rate = if fmt.sample_rate > 0 {
            fmt.sample_rate
        } else {
            22_050
        };
        let src_bits = match fmt.bits_per_sample {
            8 => AviSampleBits::U8,
            32 => AviSampleBits::I32,
            _ => AviSampleBits::I16,
        };
        let min_frame_bytes = channels * src_bits.byte_width();
        let frame_stride = usize::from(fmt.block_align).max(min_frame_bytes);

        Ok(Self {
            src_rate,
            src_channels: channels,
            src_bits,
            frame_stride,
            block_bytes,
            playing: false,
            written_bytes: 0,
            played_bytes_frac: 0.0,
            notified_block: 0,
            pending_bytes: Vec::new(),
            pcm_queue: VecDeque::new(),
            cur: None,
            next: None,
            frac: 0.0,
            on_block,
            on_stop,
            gate: Arc::new(AviCallbackGate::new()),
        })
    }

    fn decode_frame(&self, frame: &[u8]) -> [f32; 2] {
        let read_sample = |ch: usize| -> f32 {
            match self.src_bits {
                AviSampleBits::U8 => (f32::from(frame[ch]) - 128.0) / 128.0,
                AviSampleBits::I16 => {
                    let off = ch * 2;
                    f32::from(i16::from_le_bytes([frame[off], frame[off + 1]])) / 32_768.0
                }
                AviSampleBits::I32 => {
                    let off = ch * 4;
                    let v = i32::from_le_bytes([
                        frame[off],
                        frame[off + 1],
                        frame[off + 2],
                        frame[off + 3],
                    ]);
                    (f64::from(v) / 2_147_483_648.0) as f32
                }
            }
        };

        let l = read_sample(0);
        let r = if self.src_channels == 1 {
            l
        } else {
            read_sample(1)
        };
        [l, r]
    }

    fn push_pcm(&mut self, data: &[u8]) -> bool {
        if data.is_empty() {
            return true;
        }
        let stride = self.frame_stride;
        let new_frames = self.pending_bytes.len().saturating_add(data.len()) / stride;
        if self.pcm_queue.len().saturating_add(new_frames) > MAX_AVI_QUEUE_FRAMES {
            return false;
        }
        self.written_bytes = self.written_bytes.saturating_add(data.len() as u64);

        let mut slice = data;
        if !self.pending_bytes.is_empty() {
            let need = stride - self.pending_bytes.len();
            if slice.len() < need {
                self.pending_bytes.extend_from_slice(slice);
                return true;
            }
            self.pending_bytes.extend_from_slice(&slice[..need]);
            let frame = self.decode_frame(&self.pending_bytes);
            self.pcm_queue.push_back(frame);
            self.pending_bytes.clear();
            slice = &slice[need..];
        }

        let chunks = slice.chunks_exact(stride);
        let rem = chunks.remainder();
        self.pcm_queue.reserve(chunks.len());
        for ch in chunks {
            let frame = self.decode_frame(ch);
            self.pcm_queue.push_back(frame);
        }
        if !rem.is_empty() {
            self.pending_bytes.extend_from_slice(rem);
        }
        true
    }

    fn has_buffered_frames(&self) -> bool {
        self.cur.is_some() || self.next.is_some() || !self.pcm_queue.is_empty()
    }

    fn mix_into(
        &mut self,
        out: &mut [f32],
        dst_rate: u32,
        master_volume: f32,
    ) -> Option<(Arc<AviCallbackGate>, AviEventCallback)> {
        if !self.playing || dst_rate == 0 {
            return None;
        }
        let frames = out.len() / 2;
        if frames == 0 {
            return None;
        }

        let step = f64::from(self.src_rate) / f64::from(dst_rate);
        let mut produced_frames = 0usize;

        if self.src_rate == dst_rate
            && self.frac == 0.0
            && self.cur.is_none()
            && self.next.is_none()
        {
            for frame in 0..frames {
                let Some([l, r]) = self.pcm_queue.pop_front() else {
                    break;
                };
                out[frame * 2] += l * master_volume;
                out[frame * 2 + 1] += r * master_volume;
                produced_frames += 1;
            }
        } else {
            for frame in 0..frames {
                if self.cur.is_none() {
                    self.cur = self.pcm_queue.pop_front();
                }
                let Some(c) = self.cur else {
                    break;
                };
                if self.next.is_none() {
                    self.next = self.pcm_queue.pop_front();
                }

                let (l, r) = if let Some(n) = self.next {
                    let frac = self.frac as f32;
                    (c[0] + (n[0] - c[0]) * frac, c[1] + (n[1] - c[1]) * frac)
                } else {
                    (c[0], c[1])
                };

                out[frame * 2] += l * master_volume;
                out[frame * 2 + 1] += r * master_volume;
                produced_frames += 1;

                self.frac += step;
                while self.frac >= 1.0 {
                    self.frac -= 1.0;
                    self.cur = self.next.take();
                    self.next = self.pcm_queue.pop_front();
                    if self.cur.is_none() {
                        self.frac = 0.0;
                        break;
                    }
                }
            }
        }

        if produced_frames == 0 {
            return None;
        }

        let src_frames = (produced_frames as f64) * step;
        self.played_bytes_frac += src_frames * (self.frame_stride as f64);
        let written = self.written_bytes as f64;
        if self.played_bytes_frac > written || !self.has_buffered_frames() {
            self.played_bytes_frac = written;
        }

        if self.block_bytes > 0 {
            let cur_block = (self.played_bytes_frac as u64) / u64::from(self.block_bytes);
            if cur_block > self.notified_block {
                self.notified_block = cur_block;
                if let Some(cb) = &self.on_block {
                    return Some((Arc::clone(&self.gate), Arc::clone(cb)));
                }
            }
        }
        None
    }
}

/// Hardware-independent stereo `f32` software mixer.
pub struct MixerCore {
    output_sample_rate: u32,
    master_volume: f32,
    music_volume: f32,
    shutdown_epoch: u64,
    voices: [Option<VoiceSlot>; MAX_VOICES],
    music: Option<MusicStream>,
    music_state: MusicState,
    avi: Option<AviStreamState>,
}

impl MixerCore {
    /// Creates a new `MixerCore` at `output_sample_rate` (defaulting to `44100` if `0`).
    #[must_use]
    pub fn new(output_sample_rate: u32) -> Self {
        Self {
            output_sample_rate: if output_sample_rate > 0 {
                output_sample_rate
            } else {
                DEFAULT_SAMPLE_RATE
            },
            master_volume: 1.0,
            music_volume: 1.0,
            shutdown_epoch: 0,
            voices: std::array::from_fn(|_| None),
            music: None,
            music_state: MusicState::Stopped,
            avi: None,
        }
    }

    #[must_use]
    pub fn output_sample_rate(&self) -> u32 {
        self.output_sample_rate
    }

    /// Updates output sample rate and recomputes step sizes for active voices.
    pub fn set_output_sample_rate(&mut self, rate: u32) {
        let effective = if rate > 0 { rate } else { DEFAULT_SAMPLE_RATE };
        self.output_sample_rate = effective;
        for v in self.voices.iter_mut().flatten() {
            v.update_step(effective);
        }
    }

    pub(crate) fn shutdown_epoch(&self) -> u64 {
        self.shutdown_epoch
    }

    pub(crate) fn bump_shutdown_epoch(&mut self) {
        self.shutdown_epoch = self.shutdown_epoch.wrapping_add(1);
    }

    /// Sets master volume (clamped to `[0.0, 1.0]`, `NaN -> 0.0`) and updates all active voices.
    ///
    /// Affects voices and AVI audio only; music volume is independent.
    pub fn set_master_volume(&mut self, volume: f32) {
        let v = sanitize_unit_volume(volume);
        self.master_volume = v;
        for slot in self.voices.iter_mut().flatten() {
            slot.update_gain(v);
        }
    }

    #[must_use]
    pub fn master_volume(&self) -> f32 {
        self.master_volume
    }

    /// Allocates a voice slot (`1..=64`), copying `pcm_data` into Rust ownership.
    ///
    /// Reuses a stopped non-looping slot if all 64 slots are occupied.
    pub fn voice_alloc(
        &mut self,
        fmt: VoiceFormat,
        pcm_data: &[u8],
        looping: bool,
    ) -> Result<u32, AudioError> {
        let pcm = VoicePcm::from_bytes(fmt, pcm_data)?;

        let slot_idx = self
            .voices
            .iter()
            .position(Option::is_none)
            .or_else(|| {
                self.voices
                    .iter()
                    .position(|s| matches!(s, Some(v) if !v.looping && !v.playing))
            })
            .ok_or(AudioError::InvalidInput("all 64 voice slots are active"))?;

        let mut slot = VoiceSlot {
            pcm,
            sample_rate: fmt.sample_rate,
            freq_mode: FreqMode::Base,
            step_per_sample: 1.0,
            volume_mb: 0,
            pan_mb: 0,
            gain_left: 1.0,
            gain_right: 1.0,
            sample_pos: 0.0,
            looping,
            playing: false,
        };
        slot.update_step(self.output_sample_rate);
        slot.update_gain(self.master_volume);
        self.voices[slot_idx] = Some(slot);
        Ok((slot_idx + 1) as u32)
    }

    fn voice_mut(&mut self, voice_id: u32) -> Option<&mut VoiceSlot> {
        let idx = voice_id.checked_sub(1)? as usize;
        self.voices.get_mut(idx)?.as_mut()
    }

    fn voice_ref(&self, voice_id: u32) -> Option<&VoiceSlot> {
        let idx = voice_id.checked_sub(1)? as usize;
        self.voices.get(idx)?.as_ref()
    }

    pub fn voice_play(&mut self, voice_id: u32, looping: bool) {
        if let Some(v) = self.voice_mut(voice_id) {
            v.looping = looping;
            v.sample_pos = 0.0;
            v.playing = true;
        }
    }

    pub fn voice_stop(&mut self, voice_id: u32) {
        if let Some(v) = self.voice_mut(voice_id) {
            v.playing = false;
            v.sample_pos = 0.0;
        }
    }

    pub fn voice_set_volume(&mut self, voice_id: u32, millibels: i32) {
        let master = self.master_volume;
        if let Some(v) = self.voice_mut(voice_id) {
            v.volume_mb = millibels;
            v.update_gain(master);
        }
    }

    pub fn voice_set_pan(&mut self, voice_id: u32, millibels_pan: i32) {
        let master = self.master_volume;
        if let Some(v) = self.voice_mut(voice_id) {
            v.pan_mb = millibels_pan;
            v.update_gain(master);
        }
    }

    pub fn voice_set_frequency(&mut self, voice_id: u32, freq: i32) {
        let out_rate = self.output_sample_rate;
        if let Some(v) = self.voice_mut(voice_id) {
            v.freq_mode = FreqMode::from_param(freq);
            v.update_step(out_rate);
        }
    }

    #[must_use]
    pub fn voice_is_playing(&self, voice_id: u32) -> bool {
        self.voice_ref(voice_id).is_some_and(|v| v.playing)
    }

    pub fn voice_free(&mut self, voice_id: u32) {
        if let Some(idx) = voice_id.checked_sub(1)
            && let Some(slot) = self.voices.get_mut(idx as usize)
        {
            *slot = None;
        }
    }

    pub fn clear_voices(&mut self) {
        for slot in &mut self.voices {
            *slot = None;
        }
    }

    /// Installs a validated [`MusicStream`] in stopped state (`1`), returning any previous
    /// decoder handle so the caller can stop and join it outside the lock.
    pub(crate) fn install_music(&mut self, stream: MusicStream) -> Option<MusicDecoderHandle> {
        let prev = self.take_music_decoder();
        self.music = Some(stream);
        self.music_state = MusicState::Stopped;
        prev
    }

    /// Removes the active [`MusicStream`] and resets state to [`MusicState::Stopped`],
    /// returning its decoder handle for out-of-lock `join()`.
    pub(crate) fn take_music_decoder(&mut self) -> Option<MusicDecoderHandle> {
        self.music_state = MusicState::Stopped;
        let mut old = self.music.take()?;
        old.take_decoder_handle()
    }

    /// Attaches a music stream directly (for hardware-free `MixerCore` callers/tests).
    pub fn set_music(&mut self, stream: MusicStream) {
        let _old = self.install_music(stream);
    }

    /// Closes the active music stream directly (stopping and joining its decoder thread).
    pub fn close_music(&mut self) {
        let _old = self.take_music_decoder();
    }

    pub fn music_play(&mut self) -> bool {
        if let Some(stream) = &self.music
            && stream.has_remaining_data()
        {
            self.music_state = MusicState::Playing;
            return true;
        }
        false
    }

    pub fn music_stop(&mut self) {
        if matches!(self.music_state, MusicState::Playing | MusicState::Paused) {
            self.music_state = MusicState::Stopped;
        }
    }

    /// Sets independent music volume (clamped to `[0.0, 1.0]`, `NaN -> 0.0`).
    pub fn music_set_volume(&mut self, linear_volume: f64) {
        self.music_volume = sanitize_unit_volume(linear_volume as f32);
    }

    #[must_use]
    pub fn music_volume(&self) -> f32 {
        self.music_volume
    }

    pub fn music_get_state(&mut self) -> MusicState {
        if let Some(stream) = &self.music {
            if self.music_state == MusicState::Playing && !stream.has_remaining_data() {
                self.music_state = MusicState::Stopped;
            }
            return self.music_state;
        }
        MusicState::Stopped
    }

    /// Opens a new AVI stream, returning any previous stream's close resources to drain outside locks.
    pub fn avi_open(
        &mut self,
        fmt: AviAudioFormat,
        block_bytes: u32,
        on_block: Option<AviEventCallback>,
        on_stop: Option<AviEventCallback>,
    ) -> Result<Option<AviClosedResources>, AudioError> {
        let new_avi = AviStreamState::new(fmt, block_bytes, on_block, on_stop)?;
        let prev = self.avi_close();
        self.avi = Some(new_avi);
        Ok(prev)
    }

    /// Appends AVI PCM bytes. Empty writes succeed (`true`) even when no AVI stream is open.
    /// Returns `false` if closed or if appending would exceed `MAX_AVI_QUEUE_FRAMES`.
    pub fn avi_write(&mut self, pcm_data: &[u8]) -> bool {
        if pcm_data.is_empty() {
            return true;
        }
        if let Some(avi) = &mut self.avi {
            return avi.push_pcm(pcm_data);
        }
        false
    }

    pub fn avi_start(&mut self) -> bool {
        if let Some(avi) = &mut self.avi {
            avi.playing = true;
            return true;
        }
        false
    }

    /// Stops AVI playback, returning `(gate, on_stop)` strictly on the `playing: true -> false`
    /// transition so the caller invokes `gate.invoke_if_active(&cb)` outside the mixer lock.
    pub fn avi_stop(&mut self) -> Option<(Arc<AviCallbackGate>, AviEventCallback)> {
        let avi = self.avi.as_mut()?;
        if avi.playing {
            avi.playing = false;
            return avi
                .on_stop
                .as_ref()
                .map(|cb| (Arc::clone(&avi.gate), Arc::clone(cb)));
        }
        None
    }

    /// Closes the active AVI stream, returning resources to drain/signal outside locks.
    pub fn avi_close(&mut self) -> Option<AviClosedResources> {
        let avi = self.avi.take()?;
        let on_stop = if avi.playing { avi.on_stop } else { None };
        Some(AviClosedResources {
            on_stop,
            gate: avi.gate,
        })
    }

    #[must_use]
    pub fn avi_played_bytes(&self) -> u64 {
        self.avi
            .as_ref()
            .map_or(0, |avi| avi.played_bytes_frac as u64)
    }

    /// Renders `out.len() / 2` interleaved stereo `f32` frames into `out`, returning any
    /// out-of-lock AVI block event to dispatch after unlocking.
    ///
    /// Zero heap allocations, zero file I/O, and zero decoding occur here.
    pub fn render_stereo_f32(&mut self, out: &mut [f32]) -> MixerRenderEvents {
        out.fill(0.0);
        let chunk_frames = out.len() / 2;
        if chunk_frames == 0 {
            return MixerRenderEvents { avi_block: None };
        }

        // 1. Mix active PCM voices.
        for v in self.voices.iter_mut().flatten() {
            if !v.playing {
                continue;
            }
            let total_frames = v.pcm.frame_count();
            if total_frames == 0 {
                v.playing = false;
                continue;
            }
            let step = if v.step_per_sample > 0.0 {
                v.step_per_sample
            } else {
                1.0
            };
            let g_l = v.gain_left;
            let g_r = v.gain_right;
            let total_f64 = total_frames as f64;

            for f in 0..chunk_frames {
                let mut idx0 = v.sample_pos as usize;
                if idx0 >= total_frames {
                    if v.looping {
                        v.sample_pos %= total_f64;
                        idx0 = (v.sample_pos as usize).min(total_frames - 1);
                    } else {
                        v.playing = false;
                        break;
                    }
                }
                let idx1 = if idx0 + 1 >= total_frames {
                    if v.looping { 0 } else { idx0 }
                } else {
                    idx0 + 1
                };
                let frac = (v.sample_pos - (idx0 as f64)) as f32;
                let [s_l, s_r] = v.pcm.sample_lerp(idx0, idx1, frac);
                out[f * 2] += s_l * g_l;
                out[f * 2 + 1] += s_r * g_r;
                v.sample_pos += step;
            }
        }

        // 2. Mix streaming music (scaled strictly by `music_volume`, NOT `master_volume`).
        if self.music_state == MusicState::Playing
            && let Some(music) = &mut self.music
        {
            let drained = music.mix_into(out, self.output_sample_rate, self.music_volume);
            if drained {
                self.music_state = MusicState::Stopped;
            }
        }

        // 3. Mix streaming AVI audio (scaled by `master_volume`).
        let avi_block = if let Some(avi) = &mut self.avi {
            avi.mix_into(out, self.output_sample_rate, self.master_volume)
        } else {
            None
        };

        // 4. Hard-clip final stereo mix to [-1.0, 1.0] (sanitizing any NaN to 0.0).
        for s in out.iter_mut() {
            *s = clamp_audio_sample(*s);
        }

        MixerRenderEvents { avi_block }
    }
}

/// Writes clamped stereo `f32` frames (`[L, R, ...]`) into a multi-channel device slice.
///
/// - `channels == 0`: safe no-op.
/// - `channels == 1`: mono downmix `0.5 * (L + R)`.
/// - `channels >= 2`: L -> channel 0, R -> channel 1, channels `2..` -> equilibrium silence.
pub fn write_interleaved<T: Sample + FromSample<f32>>(
    stereo_f32: &[f32],
    dst: &mut [T],
    channels: usize,
) {
    if channels == 0 || dst.is_empty() {
        return;
    }
    let silence = T::from_sample(0.0_f32);
    let mut written_samples = 0usize;
    for (out_frame, lr) in dst
        .chunks_exact_mut(channels)
        .zip(stereo_f32.as_chunks::<2>().0)
    {
        let l = clamp_audio_sample(lr[0]);
        let r = clamp_audio_sample(lr[1]);
        if channels == 1 {
            let mono = clamp_audio_sample((l + r) * 0.5);
            out_frame[0] = T::from_sample(mono);
        } else {
            out_frame[0] = T::from_sample(l);
            out_frame[1] = T::from_sample(r);
            for extra in &mut out_frame[2..] {
                *extra = silence;
            }
        }
        written_samples += channels;
    }
    for rem in &mut dst[written_samples..] {
        *rem = silence;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::MusicStream;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn voice_ownership_validation_truncation_and_lifecycle() {
        let mut mix = MixerCore::new(44_100);

        // Invalid formats rejected cleanly.
        assert!(
            mix.voice_alloc(
                VoiceFormat {
                    sample_rate: 0,
                    channels: 1,
                    bits_per_sample: 16
                },
                &[0, 0],
                false
            )
            .is_err()
        );
        assert!(
            mix.voice_alloc(
                VoiceFormat {
                    sample_rate: 22_050,
                    channels: 3,
                    bits_per_sample: 16
                },
                &[0; 12],
                false
            )
            .is_err()
        );
        assert!(
            mix.voice_alloc(
                VoiceFormat {
                    sample_rate: 22_050,
                    channels: 1,
                    bits_per_sample: 24
                },
                &[0; 12],
                false
            )
            .is_err()
        );
        // Zero complete frames (3 bytes for 16-bit stereo requires 4) rejected.
        assert!(
            mix.voice_alloc(
                VoiceFormat {
                    sample_rate: 22_050,
                    channels: 2,
                    bits_per_sample: 16
                },
                &[0; 3],
                false
            )
            .is_err()
        );

        // Trailing partial byte is cleanly truncated and source buffer is copied.
        let mut src = vec![0x00, 0x40, 0x00, 0x40, 0xFF]; // 2 x 16384 (0.5) + 1 trailing byte
        let vid = mix
            .voice_alloc(
                VoiceFormat {
                    sample_rate: 44_100,
                    channels: 1,
                    bits_per_sample: 16,
                },
                &src,
                false,
            )
            .unwrap();
        assert_eq!(vid, 1);
        assert!(!mix.voice_is_playing(vid), "alloc starts stopped");

        // Mutate original caller buffer -> Rust-owned copy unaffected.
        src.fill(0);
        mix.voice_play(vid, false);
        assert!(mix.voice_is_playing(vid));

        let mut out = [0.0f32; 8]; // 4 frames; voice has 2 frames
        mix.render_stereo_f32(&mut out);
        assert!((out[0] - 0.5).abs() < 1e-5);
        assert!((out[1] - 0.5).abs() < 1e-5);
        assert!((out[2] - 0.5).abs() < 1e-5);
        assert_eq!(out[4], 0.0);
        assert!(!mix.voice_is_playing(vid), "non-looping voice stops at EOF");

        // Re-playing resets sample_pos to 0; stop resets sample_pos to 0.
        mix.voice_play(vid, true);
        let mut out2 = [0.0f32; 6];
        mix.render_stereo_f32(&mut out2);
        assert!(mix.voice_is_playing(vid));
        assert!((out2[4] - 0.5).abs() < 1e-5, "loop wraps cleanly");
        mix.voice_stop(vid);
        assert!(!mix.voice_is_playing(vid));

        // Invalid IDs are safe no-ops.
        mix.voice_play(0, false);
        mix.voice_play(999, false);
        assert!(!mix.voice_is_playing(0));
        assert!(!mix.voice_is_playing(999));
        mix.voice_free(vid);
    }

    #[test]
    fn voice_db_volume_pan_and_independent_music_routing() {
        let mut mix = MixerCore::new(44_100);
        let pcm_s16 = 16_384i16.to_le_bytes(); // 0.5
        let mut pcm = Vec::new();
        for _ in 0..8 {
            pcm.extend_from_slice(&pcm_s16);
        }
        let vid = mix
            .voice_alloc(
                VoiceFormat {
                    sample_rate: 44_100,
                    channels: 1,
                    bits_per_sample: 16,
                },
                &pcm,
                true,
            )
            .unwrap();
        // -600 mb ~= 0.501187, pan = +600 mb attenuates left by -600 mb
        mix.voice_set_volume(vid, -600);
        mix.voice_set_pan(vid, 600);
        mix.voice_play(vid, true);

        let mut out = [0.0f32; 2];
        mix.render_stereo_f32(&mut out);
        let g = millibels_to_gain(-600);
        assert!((out[0] - 0.5 * g * g).abs() < 1e-4);
        assert!((out[1] - 0.5 * g).abs() < 1e-4);

        // Master volume = 0 silences voices & AVI, but MUST NOT silence music!
        let (music_stream, prod) = MusicStream::synthetic_for_test(44_100);
        prod.push(&[[0.4, -0.4]; 8]);
        prod.finish_eof();
        mix.set_music(music_stream);
        mix.music_set_volume(0.5);
        assert!(mix.music_play());

        mix.set_master_volume(0.0);
        let mut out_m = [0.0f32; 2];
        mix.render_stereo_f32(&mut out_m);
        assert!((out_m[0] - 0.2).abs() < 1e-5, "music ignores master_volume");
        assert!((out_m[1] + 0.2).abs() < 1e-5);

        // NaN -> 0.0, -Inf -> 0.0, +Inf -> 1.0
        mix.set_master_volume(f32::NAN);
        assert_eq!(mix.master_volume(), 0.0);
        mix.set_master_volume(f32::INFINITY);
        assert_eq!(mix.master_volume(), 1.0);
        mix.set_master_volume(f32::NEG_INFINITY);
        assert_eq!(mix.master_volume(), 0.0);
        mix.music_set_volume(f64::NAN);
        assert_eq!(mix.music_volume(), 0.0);
        mix.music_set_volume(f64::INFINITY);
        assert_eq!(mix.music_volume(), 1.0);
    }

    #[test]
    fn voice_frequency_regimes_and_output_rate_change_preserve_low_base_rate() {
        let mut mix = MixerCore::new(44_100);
        let pcm = vec![128u8, 255, 128, 0, 128, 255, 128, 0];
        // base_rate = 4000 Hz (<= 5000): rate change must NOT treat base_rate as 4.0x ratio!
        let vid = mix
            .voice_alloc(
                VoiceFormat {
                    sample_rate: 4_000,
                    channels: 1,
                    bits_per_sample: 8,
                },
                &pcm,
                true,
            )
            .unwrap();
        let expected_base = 4_000.0 / 44_100.0;
        assert!((mix.voice_ref(vid).unwrap().step_per_sample - expected_base).abs() < 1e-12);

        mix.set_output_sample_rate(48_000);
        let expected_48k = 4_000.0 / 48_000.0;
        assert!((mix.voice_ref(vid).unwrap().step_per_sample - expected_48k).abs() < 1e-12);

        // Negative & <100 -> 0.1x
        mix.voice_set_frequency(vid, -50);
        assert!((mix.voice_ref(vid).unwrap().step_per_sample - expected_48k * 0.1).abs() < 1e-12);
        mix.voice_set_frequency(vid, 50);
        assert!((mix.voice_ref(vid).unwrap().step_per_sample - expected_48k * 0.1).abs() < 1e-12);

        // 0 and 1000 -> 1.0x
        mix.voice_set_frequency(vid, 0);
        assert!((mix.voice_ref(vid).unwrap().step_per_sample - expected_48k).abs() < 1e-12);
        mix.voice_set_frequency(vid, 1000);
        assert!((mix.voice_ref(vid).unwrap().step_per_sample - expected_48k).abs() < 1e-12);

        // <=5000 -> freq / 1000.0
        mix.voice_set_frequency(vid, 2500);
        assert!((mix.voice_ref(vid).unwrap().step_per_sample - expected_48k * 2.5).abs() < 1e-12);

        // >5000 -> raw Hz
        mix.voice_set_frequency(vid, 24_000);
        assert!((mix.voice_ref(vid).unwrap().step_per_sample - 0.5).abs() < 1e-12);
    }

    #[test]
    fn voice_64_slot_saturation_and_stopped_nonloop_reuse() {
        let mut mix = MixerCore::new(44_100);
        let fmt = VoiceFormat {
            sample_rate: 22_050,
            channels: 1,
            bits_per_sample: 8,
        };
        for i in 1..=MAX_VOICES {
            let id = mix.voice_alloc(fmt, &[128, 128], true).unwrap();
            assert_eq!(id as usize, i);
            mix.voice_play(id, true);
        }
        // All 64 active & looping -> 65th fails
        assert!(mix.voice_alloc(fmt, &[128], false).is_err());

        // Turn slot 17 into a stopped non-looping voice -> 65th reuses slot 17
        mix.voice_play(17, false);
        mix.voice_stop(17);
        let reused = mix.voice_alloc(fmt, &[128], false).unwrap();
        assert_eq!(reused, 17);
    }

    #[test]
    fn avi_formats_block_and_stop_events_and_empty_writes() {
        let mut mix = MixerCore::new(48_000);
        // Empty write succeeds even before open; non-empty fails when closed.
        assert!(mix.avi_write(&[]));
        assert!(!mix.avi_write(&[1, 2, 3, 4]));

        let block_hits = Arc::new(AtomicUsize::new(0));
        let stop_hits = Arc::new(AtomicUsize::new(0));
        let bh = Arc::clone(&block_hits);
        let sh = Arc::clone(&stop_hits);

        // 32-bit 2ch with nBlockAlign == 0 -> must compute 2 * 4 = 8 bytes/frame!
        let prev = mix
            .avi_open(
                AviAudioFormat {
                    sample_rate: 24_000,
                    channels: 2,
                    bits_per_sample: 32,
                    block_align: 0,
                },
                32, // 4 source frames per block
                Some(Arc::new(move || {
                    bh.fetch_add(1, Ordering::SeqCst);
                })),
                Some(Arc::new(move || {
                    sh.fetch_add(1, Ordering::SeqCst);
                })),
            )
            .unwrap();
        assert!(prev.is_none());

        // Write 8 frames (64 bytes) split across odd byte boundaries (partial-frame remainder)
        let mut raw = Vec::new();
        for _ in 0..8 {
            raw.extend_from_slice(&(i32::MAX / 2).to_le_bytes()); // L ~= +0.5
            raw.extend_from_slice(&(i32::MIN / 2).to_le_bytes()); // R ~= -0.5
        }
        assert!(mix.avi_write(&raw[..5]));
        assert!(mix.avi_write(&raw[5..]));
        assert!(mix.avi_start());

        // 24 kHz -> 48 kHz = 2x upsampling; 16 output frames consume all 8 source frames (64 bytes)
        let mut out = [0.0f32; 32];
        let ev = mix.render_stereo_f32(&mut out);
        assert!(out[0] > 0.45 && out[1] < -0.45);
        assert_eq!(mix.avi_played_bytes(), 64);
        ev.dispatch();
        assert_eq!(block_hits.load(Ordering::SeqCst), 1);

        // First stop fires on_stop via gate; second stop is idempotent.
        if let Some((gate, cb)) = mix.avi_stop() {
            gate.invoke_if_active(&cb);
        }
        assert!(mix.avi_stop().is_none());
        assert_eq!(stop_hits.load(Ordering::SeqCst), 1);

        // Closing while playing fires on_stop via AviClosedResources::finish.
        assert!(mix.avi_start());
        mix.avi_close().unwrap().finish();
        assert_eq!(stop_hits.load(Ordering::SeqCst), 2);

        // Undersized block_align (2 for 16-bit stereo requiring 4) uses consistent frame_stride = 4.
        mix.avi_open(
            AviAudioFormat {
                sample_rate: 48_000,
                channels: 2,
                bits_per_sample: 16,
                block_align: 2,
            },
            0,
            None,
            None,
        )
        .unwrap();
        assert!(mix.avi_write(&[0u8; 8])); // 2 frames
        assert!(mix.avi_start());
        let mut out1 = [0.0f32; 2]; // render 1 of 2 frames -> 4 played bytes (not 2!)
        mix.render_stereo_f32(&mut out1);
        assert_eq!(mix.avi_played_bytes(), 4);

        // Queue capacity cap rejects oversized write cleanly without mutating written_bytes.
        let extra = vec![0u8; 4 * 1024];
        mix.avi_open(
            AviAudioFormat {
                sample_rate: 48_000,
                channels: 1,
                bits_per_sample: 8,
                block_align: 1,
            },
            0,
            None,
            None,
        )
        .unwrap();
        if let Some(avi) = &mut mix.avi {
            avi.pcm_queue.resize(MAX_AVI_QUEUE_FRAMES, [0.0, 0.0]);
        }
        assert!(!mix.avi_write(&extra));
    }

    #[test]
    fn stereo_voices_8_and_16_bit_and_nan_sanitization() {
        let mut mix = MixerCore::new(44_100);
        // 8-bit stereo: L = 192 (+0.5), R = 64 (-0.5)
        let v8 = mix
            .voice_alloc(
                VoiceFormat {
                    sample_rate: 44_100,
                    channels: 2,
                    bits_per_sample: 8,
                },
                &[192, 64, 192, 64],
                false,
            )
            .unwrap();
        mix.voice_play(v8, false);
        let mut out8 = [0.0f32; 4];
        mix.render_stereo_f32(&mut out8);
        assert!((out8[0] - 0.5).abs() < 1e-5 && (out8[1] + 0.5).abs() < 1e-5);
        mix.voice_free(v8);

        // 16-bit stereo: L = +16384 (+0.5), R = -8192 (-0.25)
        let mut pcm16 = Vec::new();
        pcm16.extend_from_slice(&16_384i16.to_le_bytes());
        pcm16.extend_from_slice(&(-8_192i16).to_le_bytes());
        let v16 = mix
            .voice_alloc(
                VoiceFormat {
                    sample_rate: 44_100,
                    channels: 2,
                    bits_per_sample: 16,
                },
                &pcm16,
                false,
            )
            .unwrap();
        mix.voice_play(v16, false);
        let mut out16 = [0.0f32; 2];
        mix.render_stereo_f32(&mut out16);
        assert!((out16[0] - 0.5).abs() < 1e-5 && (out16[1] + 0.25).abs() < 1e-5);
        mix.voice_free(v16);

        // NaN / +/-Inf injected via music stream are sanitized to 0.0 / +/-1.0
        let (ms, prod) = MusicStream::synthetic_for_test(44_100);
        prod.push(&[[f32::NAN, f32::INFINITY], [f32::NEG_INFINITY, 0.25]]);
        prod.finish_eof();
        mix.set_music(ms);
        assert!(mix.music_play());
        let mut out_nan = [0.0f32; 4];
        mix.render_stereo_f32(&mut out_nan);
        assert_eq!(out_nan, [0.0, 1.0, -1.0, 0.25]);
    }

    #[test]
    fn write_interleaved_formats_and_channels_and_zero_guard() {
        let stereo = [0.5_f32, -0.5, 2.0, -2.0, f32::NAN, f32::INFINITY];

        // 0 channels: safe no-op
        let mut z = [99.0_f32; 4];
        write_interleaved(&stereo, &mut z, 0);
        assert_eq!(z, [99.0; 4]);

        // 1 channel mono downmix
        let mut mono = [0.0_f32; 3];
        write_interleaved(&stereo, &mut mono, 1);
        assert!((mono[0] - 0.0).abs() < 1e-6);
        assert!((mono[1] - 0.0).abs() < 1e-6);
        assert!((mono[2] - 0.5).abs() < 1e-6);

        // 6-channel f32: ch0=L, ch1=R, ch2..5=0.0
        let mut ch6_f32 = [9.0_f32; 18];
        write_interleaved(&stereo, &mut ch6_f32, 6);
        assert_eq!(
            ch6_f32,
            [
                0.5, -0.5, 0.0, 0.0, 0.0, 0.0, // frame 0
                1.0, -1.0, 0.0, 0.0, 0.0, 0.0, // frame 1 (clamped)
                0.0, 1.0, 0.0, 0.0, 0.0, 0.0, // frame 2 (NaN -> 0, +Inf -> 1)
            ]
        );

        // 6-channel i16 & u16 & 2-channel i32 & u8 including frame 1 clipping saturation
        let mut ch6_i16 = [123_i16; 18];
        write_interleaved(&stereo, &mut ch6_i16, 6);
        assert!(ch6_i16[0] > 16_000 && ch6_i16[1] < -16_000);
        assert_eq!(&ch6_i16[2..6], &[0, 0, 0, 0]);
        assert_eq!(ch6_i16[6], i16::MAX);
        assert_eq!(ch6_i16[7], i16::MIN);
        assert_eq!(ch6_i16[12], 0);
        assert_eq!(ch6_i16[13], i16::MAX);

        let mut ch6_u16 = [0_u16; 18];
        write_interleaved(&stereo, &mut ch6_u16, 6);
        assert!(ch6_u16[0] > 48_000 && ch6_u16[1] < 17_000);
        assert_eq!(&ch6_u16[2..6], &[32_768, 32_768, 32_768, 32_768]);
        assert_eq!(ch6_u16[6], u16::MAX);
        assert_eq!(ch6_u16[7], 0);
        assert_eq!(ch6_u16[12], 32_768);
        assert_eq!(ch6_u16[13], u16::MAX);

        let mut ch2_i32 = [0_i32; 6];
        write_interleaved(&stereo, &mut ch2_i32, 2);
        assert!(ch2_i32[0] > 1_000_000_000 && ch2_i32[1] < -1_000_000_000);
        assert_eq!(ch2_i32[2], i32::MAX);
        assert_eq!(ch2_i32[3], i32::MIN);
        assert_eq!(ch2_i32[4], 0);

        let mut ch2_u8 = [0_u8; 6];
        write_interleaved(&stereo, &mut ch2_u8, 2);
        assert!(ch2_u8[0] > 180 && ch2_u8[1] < 75);
        assert_eq!(ch2_u8[2], u8::MAX);
        assert_eq!(ch2_u8[3], 0);
        assert_eq!(ch2_u8[4], 128);
    }
}
