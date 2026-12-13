#![forbid(unsafe_code)]

//! Pure-Rust audio subsystem for `OpenKOR` (`cpal` + streaming `symphonia`).
//!
//! Architecture:
//! - [`MixerCore`] is a hardware-independent stereo `f32` software mixer covering
//!   64 owned-PCM voices, streaming MP3/WAV music resampling, and streaming AVI
//!   PCM with out-of-lock event extraction.
//! - [`AudioEngine`] wraps [`MixerCore`] with an optional `cpal` OS output stream,
//!   Android-ready `pause()`/`resume()`, and deterministic `silent` mode for
//!   headless and oracle replay execution.

mod mixer;
mod music;
mod output;
pub mod scene_audio;
pub mod sound_bank;
pub mod world_audio;

use std::fmt;

pub use mixer::{
    AviAudioFormat, AviCallbackGate, AviClosedResources, AviEventCallback, DEFAULT_SAMPLE_RATE,
    MAX_VOICES, MixerCore, MixerRenderEvents, MusicState, VoiceFormat, millibels_to_gain,
    write_interleaved,
};
pub use music::{AudioSource, MAX_MUSIC_BYTES, MusicStream, extract_extension_hint};
pub use output::{AudioConfig, AudioEngine};
pub use scene_audio::{
    AudioListener, SpatialMix, spatialize_ear_point, spatialize_point, stereo_gains_to_dsound,
};
pub use sound_bank::{PcmSample, SoundBank, parse_wav_pcm};
pub use world_audio::{
    TrafficEngineVoiceInput, WorldAudioEvent, WorldAudioFrameInput, WorldAudioPresenter,
    linear_to_millibels, spatialize_kind25_sound,
};

/// Typed errors returned by [`AudioEngine`] and music decoding operations.
#[derive(Debug)]
pub enum AudioError {
    InvalidInput(&'static str),
    NoOutputDevice,
    UnsupportedOutputFormat,
    Device(String),
    Decode(String),
    Vfs(openkor_vfs::VfsError),
    ThreadSpawn(std::io::Error),
    EngineShutdown,
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid audio input: {msg}"),
            Self::NoOutputDevice => write!(f, "no audio output device available"),
            Self::UnsupportedOutputFormat => write!(f, "unsupported output sample format"),
            Self::Device(msg) => write!(f, "audio device error: {msg}"),
            Self::Decode(msg) => write!(f, "audio decode error: {msg}"),
            Self::Vfs(err) => write!(f, "audio VFS error: {err}"),
            Self::ThreadSpawn(err) => write!(f, "failed to spawn audio decoder thread: {err}"),
            Self::EngineShutdown => write!(f, "audio engine shut down while opening stream"),
        }
    }
}

impl std::error::Error for AudioError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Vfs(err) => Some(err),
            Self::ThreadSpawn(err) => Some(err),
            Self::InvalidInput(_)
            | Self::NoOutputDevice
            | Self::UnsupportedOutputFormat
            | Self::Device(_)
            | Self::Decode(_)
            | Self::EngineShutdown => None,
        }
    }
}
