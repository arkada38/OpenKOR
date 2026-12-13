# rust-audio Specification

## Purpose

Provides the pure-Rust `#![forbid(unsafe_code)]` audio subsystem (`crates/openkor-audio`) combining a hardware-independent stereo software mixer (`MixerCore`), 64-voice PCM playback, streaming `symphonia` MP3/WAV music decoding, streaming AVI audio with lock-free UAF-safe event signaling, `cpal` multi-format/multi-channel OS output with Android `pause()`/`resume()`, deterministic headless/replay silent mode, and a flat C-ABI FFI bridge in `crates/legacy-ffi` replacing SDL3 audio and `dr_mp3`.

## Requirements

### Requirement: Pure-Rust hardware-independent `MixerCore` and 64-voice PCM mixer
`crates/openkor-audio` SHALL enforce `#![forbid(unsafe_code)]` and expose a hardware-independent `MixerCore` rendering stereo `f32` frames across 64 owned-PCM voice slots (`u8`/`i16`, mono/stereo), preserving dB volume/pan (`10^(mb/2000)`), independent volume routing, linear interpolation, stopped non-loop slot reuse, and `SetFrequency` scaling (`0`/`1000`, `<100`, `<=5000`, `>5000`).

#### Scenario: Owned PCM voice rendering, validation, dB panning, and frequency scaling
- **WHEN** a caller allocates an 8-bit mono or 16-bit stereo voice (rejecting unsupported channels/bit-depths, zero sample rate, or zero complete frames, and truncating trailing partial-frame bytes), mutates or frees the original buffer, sets volume/pan and signed frequency (`-10`, `0`, `50`, `1000`, `2000`, `22050`), plays (`sample_pos = 0`), and renders stereo `f32` frames
- **THEN** `MixerCore` mixes from its Rust-owned copy with exact dB gain (`* master_volume`) and pan attenuation, preserves `FreqMode` across output-rate changes even for `base_freq <= 5000`, wraps looping voices, stops non-looping voices at end-of-buffer, and resets `sample_pos = 0` on `play`/`stop`

#### Scenario: Slot reuse when all 64 voice slots are allocated
- **WHEN** 64 voices are allocated and at least one non-looping voice has stopped or finished playing
- **THEN** allocating a 65th voice reuses a stopped non-looping slot and returns its 1-based ID (`1..=64`), whereas if all 64 slots are actively playing or looping, allocation returns failure (`0` / `None`)

#### Scenario: Independent volume routing, clamping, and persistence
- **WHEN** `master_volume` and `music_volume` are updated (including `NaN -> 0.0`, `-Inf -> 0.0`, `+Inf -> 1.0`) before or after `init`/`shutdown`/`music_close`
- **THEN** voices and AVI scale by `master_volume`, music scales strictly by `music_volume` (independent of `master_volume`), changing `master_volume` immediately updates all active voice gains, and both volumes persist at default `1.0` across `shutdown()` and `music_close()`

### Requirement: Streaming `symphonia` MP3 and WAV music decoder without direct `std::fs`
`crates/openkor-audio` SHALL decode MP3 and WAV streams via `symphonia` `0.6` (`default-features = false`, `["mp3", "pcm", "wav", "id3v1", "id3v2"]`) from `Read + Seek + Send + Sync`, `Vec<u8>`, or `&dyn openkor_vfs::Vfs` (enforcing a 128 MiB cap with zero `std::fs`), validating the first decoded packet synchronously before streaming via a background thread and bounded ring buffer with zero RT-callback I/O, allocation, or decoding.

#### Scenario: Validating MP3 and WAV streams on open and streaming to EOF
- **WHEN** a valid WAV (mono/stereo, 8/16-bit, including short 1- and 16-sample tracks), synthetic 3-frame MPEG-1 Layer III (`FF FB 90 00`), misnamed track, or retail `MUSIC/track01l.mp3` is opened via bytes, `Read + Seek`, or `openkor_vfs::Vfs`
- **THEN** `open` succeeds in stopped state (`1`), `play` transitions to playing (`3`), `MixerCore` linearly resamples buffered frames to the device rate, transient ring underruns (`!eof`) output silence while remaining in state `3`, state returns to `1` only after both decoder EOF and ring+resampler drain, and corrupt/empty/oversized inputs fail cleanly without spawning a decoder thread

#### Scenario: Decoding ID3v2-tagged custom MP3 streams
- **WHEN** a custom MPEG-1 Layer III track preceded by an ID3v2 tag header (or carrying a trailing ID3v1 tag) is opened via `MusicStream::open_bytes`, `open_source`, or `open_vfs`
- **THEN** probing skips the ID3 metadata cleanly, decodes audio frames at the stream sample rate, and drains cleanly to EOF without failing probe or emitting garbage frames

#### Scenario: Clean decoder thread teardown and shutdown race safety
- **WHEN** a playing or buffered music track is replaced by another `open`, closed via `close`, dropped, or raced against concurrent `shutdown()`
- **THEN** any prior decoder thread is signaled to stop and joined outside the mixer lock without deadlocking, and an in-flight `open` racing with `shutdown()` detects the incremented `shutdown_epoch`, joins its newly spawned thread, and does not install a leaked stream

### Requirement: Streaming AVI audio with UAF-safe out-of-lock event signaling
`crates/openkor-audio` SHALL stream AVI PCM (`u8`/`i16`/`i32`, `1..=8` channels, arbitrary sample rates, partial-frame remainder buffering), resample to the mixer rate, track fractional played source bytes clamped/snapped to written bytes, invoke `on_block` on crossing `block_bytes` multiples, and invoke `on_stop` synchronously on `playing: true -> false`, calling both outside the mixer lock with post-close drain safety.

#### Scenario: AVI block-boundary and idempotent stop callbacks outside mixer lock
- **WHEN** an AVI stream is opened with `block_bytes` (`nChannels == 0 -> 1`, `nSamplesPerSec == 0 -> 22050`, `nBlockAlign == 0 -> channels * (bits / 8)`), PCM spanning multiple blocks is written and started, `MixerCore` renders past a block boundary, and `stop` is called twice
- **THEN** `played_bytes` advances monotonically up to `written_bytes` (wrapping `u64 -> u32` at FFI), `on_block` fires strictly outside the mixer lock (allowing re-entrant mixer queries without deadlock), `on_stop` fires synchronously once on the `true -> false` transition (and on `close`/`open`-replace/`shutdown` while playing), and zero-byte writes return `true` even when closed

#### Scenario: No `on_block` callback executes after `avi_close()` returns
- **WHEN** `avi_close()` (or `avi_open()` replacement / `shutdown()`) runs concurrently with an active RT callback dispatching `on_block`
- **THEN** a per-stream callback gate cancels future dispatches and waits for any in-flight `on_block` invocation to finish outside the mixer lock before returning, guaranteeing callers can immediately destroy event handles safely

### Requirement: Cross-platform `cpal` output, Android pause/resume, and silent mode
`AudioEngine` SHALL open an interactive `cpal` output stream at the real device sample rate supporting `f32`/`i16`/`u16` (plus `i32`/`u8`/`f64` or supported-config fallback) and `>=2` channels (stereo on 0/1, zeroing `2..`, with 1-channel mono fallback), expose idempotent `pause()`/`resume()` returning `Result`, fail cleanly when no interactive device opens, and run strictly in memory in `silent` mode.

#### Scenario: Multi-channel and multi-format device output conversion and pause/resume
- **WHEN** stereo `f32` frames are written to an output buffer with 1, 2, 6, or 8 channels in `f32`, `i16`, `u16`, `i32`, `u8`, or `f64` format, or `pause()`/`resume()` are called repeatedly
- **THEN** samples clamp to `[-1.0, 1.0]`, channels 0/1 receive L/R (or mono downmix on 1ch), extra channels `2..` receive silence, `channels == 0` is safely guarded, `pause()`/`resume()` are idempotent (`Ok()` in silent/uninitialized state), and `shutdown()` resets `paused = false`

#### Scenario: Silent mode, idempotent `init`, and interactive device open failure
- **WHEN** `AudioEngine::init` runs with `silent = true`, is called idempotently, switches `silent <-> interactive` after `shutdown()`, or fails to open an interactive `cpal` output stream
- **THEN** `silent = true` succeeds without starting a `cpal` stream or advancing wall-clock playback, repeated `init` returns `Ok()`, and interactive device failure returns `Err` without marking the engine initialized

### Requirement: Flat C-ABI FFI bridge and SDL3 audio / `dr_mp3` removal
`crates/legacy-ffi` (`include/openkor_ffi.h`) SHALL expose 24 flat non-unwinding `extern "C"` exports for `Platform_Audio*`, `Platform_Music*`, and `Platform_AviAudio*` using scalar primitives, `int32_t`/`uint32_t` flags (no `bool`), `Option<Ht2AudioEventCb>`, and zero unused exports. `src/engine/platform_sdl.cpp` SHALL delegate all 24 APIs to `openkor_ffi`, delete all SDL3 audio code, and remove `external/dr_libs/dr_mp3.h`.

#### Scenario: Transitional C++ host delegates audio cleanly with zero SDL3 audio or `dr_mp3`
- **WHEN** `src/engine/platform_sdl.cpp` and `CMakeLists.txt` build across Windows (`x64`/`ARM64`, Release `/MT` & Debug `/MTd`) and Linux (`ARM64`)
- **THEN** all 24 `Platform_Audio*`/`Platform_Music*`/`Platform_AviAudio*` functions delegate via `openkor_ffi` into `openkor-audio` (unpacking `WAVEFORMATEX` scalars in C++, decoupling `Platform_AudioInit` from `g_sdlActive`, reading music via `Platform_Fopen` up to 128 MB), `external/dr_libs/dr_mp3.h` is deleted, no SDL3 audio or `dr_mp3` symbols remain in `platform_sdl.cpp`, and all CTest suites pass

### Requirement: Pure-Rust RIFF/WAVE PCM Decoder and VFS `.res` `SoundBank`
`crates/openkor-audio` SHALL decode uncompressed PCM RIFF/WAVE payloads (`format_tag == 1`, `8`/`16`-bit, `1`/`2` channels, skipping auxiliary chunks cleanly) and provide a `SoundBank` that parses `SOUNDFILES`/`SOUNDS` from retail `.res` packs via `&dyn openkor_vfs::Vfs` with zero `std::fs` calls, resolving sound aliases case-insensitively into owned PCM buffers.

#### Scenario: SoundBank loads retail `COMMON/COMMON.RES` sound aliases via VFS and rejects malformed WAVs
- **WHEN** `SoundBank::load_from_res_vfs` parses a valid `.res` pack containing `SOUNDFILES` and `SOUNDS` (including retail `COMMON/COMMON.RES`) and `parse_wav_pcm` inspects truncated or non-PCM payloads
- **THEN** retail aliases (`idleSound`, `fullSound`, `hornSound`, `gearSound`, `repairSound`, `alarmSound`, `crash2Sound`, `windSound`, `rainSound`, `thunderSound`) resolve case-insensitively to valid `VoiceFormat` + PCM samples, while truncated or compressed payloads return typed `AudioError::Decode` errors without panicking

### Requirement: Live World Audio Presenter over `AudioEngine`
`crates/openkor-audio` SHALL provide `WorldAudioPresenter` composing `AudioEngine` (interactive `cpal` or deterministic `silent` mode) and `SoundBank` to drive continuous player engine RPM/throttle pitch and volume modulation, weather ambience, bounded one-shot vehicle/world SFX, retail `MUSIC/track*.mp3` playlist control, and Android-safe `pause()`/`resume()`.

#### Scenario: WorldAudioPresenter updates engine, SFX, ambience, and music cleanly in silent mode without exhausting voice slots
- **WHEN** `WorldAudioPresenter` initializes with `silent = true`, loads a `SoundBank`, and steps 100+ frames triggering continuous engine modulation, weather wind/rain ambience, repeated horn/gear/repair/scrape/start-light one-shots, and playlist track cycling, then pauses, resumes, and shuts down
- **THEN** engine voices modulate frequency and volume cleanly, the bounded one-shot voice ring reclaims/evicts slots without hitting `MAX_VOICES`, pause/resume toggle cleanly, and shutdown stops all voices and music deterministically

### Requirement: Pure-Rust 3D Positional Audio Spatializer
`crates/openkor-audio` SHALL provide a `#![forbid(unsafe_code)]` 3D spatializer computing distance attenuation, stereo pan (`voice_set_pan`), and velocity-based Doppler pitch shift from listener camera position, basis, and velocity for world-space emitters.

#### Scenario: Emitter passing across camera pans left-to-right with distance falloff
- **WHEN** a world sound emitter moves from left to right across the listener camera
- **THEN** stereo pan transitions smoothly from negative to positive millibels and gain attenuates monotonically with distance

### Requirement: World Traffic, Police, Helicopter, Player Mechanical, and Ambient SFX
`WorldAudioPresenter` SHALL drive continuous and one-shot retail SFX for nearby AI traffic engines, police helicopter rotors, pursuing AI police sirens, AI bump horns, engine starter crank/dry-crank/shutoff ramp, tire puncture, breakdown cough, worn steering squeal, storm thunder, coastal sea surf, water splash, camera shutter, and UI clicks.

#### Scenario: Pursuing police cruiser and storm trigger distinct spatialized audio
- **WHEN** an AI police cruiser pursues the player during a coastal thunderstorm
- **THEN** the cruiser's siren and nearby traffic engines play with 3D spatial attenuation/pan, lightning flashes trigger `Thunder`, and coastal zones fade in `seaSound`

### Requirement: Custom MP3 Discovery, Shuffle Mode, and Menu Music Playback
`WorldAudioPresenter` SHALL discover both retail `track01l..12l.mp3` and custom user `.mp3` files under `MUSIC/` via case-insensitive `Vfs`, support a shuffle playlist mode, and play menu music when enabled on front-end screens.

#### Scenario: Custom user MP3 files play in shuffle mode via Vfs
- **WHEN** a user places additional `.mp3` files in `MUSIC/` and enables shuffle mode
- **THEN** `WorldAudioPresenter` includes all discovered `.mp3` tracks in deterministic order and advances using shuffle order without touching `std::fs`

### Requirement: B3D Kind 25 Ambient Emitters and Missing Retail SFX
`openkor-audio` SHALL support spatialized looping B3D Kind 25 world sound emitters (`wa_fallSound`, `applauseSound`) and one-shot retail events for `emptytankSound`, `timeoutSound`, `shieldSound`, and `blowgazstation0/1Sound`.

#### Scenario: Spatial B3D ambient source attenuates smoothly by min/max range
- **WHEN** `WorldAudioFrame` supplies an audible Kind 25 world emitter (e.g., `wa_fallSound` or `applauseSound`) with camera-relative distance and pan
- **THEN** `WorldAudioPresenter` starts and modulates a looping voice using retail distance attenuation and stops it cleanly when out of range.

### Requirement: Retail Mixer Bus Scaling and TRUCK.INI Music Path Discovery
`openkor-audio` SHALL scale starter, gear shift, air brake, and steering squeal voices by `engvol`, scale music volume by `sfxvol * midivol`, and discover music tracks from an optional `TRUCK.INI [INSTALL] music` path before falling back to `MUSIC/`.

#### Scenario: Adjusting sfxvol or engvol scales music and drivetrain cues
- **WHEN** `set_channel_volumes` updates `sfx` or `engine`
- **THEN** music bus gain reflects `sfx * music` and drivetrain one-shot/loop cues (starter, gear, air brake, steer squeal) scale with `engine`.

### Requirement: Spatialized Impact SFX and Kind 25 CopSiren Attenuation
`openkor-audio` SHALL accept optional stereo pan and distance gain for `VehicleHitSlot`, `blowkapot3Sound`, and gravel scrape SFX, and SHALL drive `policeSound` sirens using retail B3D Kind 25 `40..400 m` spatial attenuation across pursuing police cruisers.

#### Scenario: Off-center impact pans left or right and pursuing cruiser siren attenuates across 40..400 m
- **WHEN** `WorldAudioPresenter` triggers a spatialized `VehicleHitSlot` to the left of the camera or updates a Kind 25 `policeSound` emitter at `200 m`
- **THEN** the impact plays with negative stereo pan and the siren plays at attenuated linear range gain, stopping cleanly beyond `400 m`.


### Requirement: Multi-Format Soundtrack Discovery, Filter1 Shuffle & External-Camera 3D Engine Pan
`WorldAudioPresenter` MUST discover `.mp3` and `.wav` soundtrack files (matching compiled `symphonia` codecs), use retail `Filter1`-weighted anti-repeat selection (`Music_PickNext`) when shuffle is active, and apply 3D stereo panning (`player_engine_pan_mb`) to player engine and mechanical sounds when viewed from an external camera.

#### Scenario: Multi-format discovery and Filter1 anti-repeat selection
- **WHEN** a music directory contains `.mp3` and `.wav` files and shuffle is enabled across multiple tracks
- **THEN** all supported audio formats are discovered in deterministic order and `Filter1`-weighted selection suppresses immediate back-to-back repeats of the just-played track.

#### Scenario: External camera applies 3D stereo pan to player engine voices
- **WHEN** `WorldAudioFrameInput::player_engine_pan_mb` is non-zero
- **THEN** player engine (`idle`/`full`/`shutoff`) and external mechanical voices receive the requested stereo pan, whereas cab view (`0`) stays centered.

### Requirement: Android AAudio Disconnected-Stream Recovery on Resume
`crates/openkor-audio` (`AudioEngine::resume`) SHALL attempt a single interactive `cpal` stream rebuild (`open_and_start_interactive_stream`) when `stream.play()` fails (such as Android AAudio `StreamInvalidated` after backgrounding or audio-route changes), restoring playback and clearing `paused` if the rebuilt stream starts cleanly.

#### Scenario: Resume rebuilds an invalidated interactive stream cleanly
- **WHEN** `AudioEngine::resume()` is called after `pause()` and the existing interactive `cpal` stream fails `play()` due to device disconnect/invalidation
- **THEN** `AudioEngine` drops the stale stream, attempts one fresh interactive stream open/start at the configured sample rate, clears `paused` on success, or restores `paused = true` and returns `Err(AudioError::Device(_))` if rebuilding also fails

### Requirement: Automatic Audio Device Error Recovery
`AudioEngine` SHALL record `cpal` output stream errors via an atomic flag and automatically attempt bounded-backoff stream rebuilds during `WorldAudioPresenter::update` without requiring an OS suspend/resume cycle or process restart.

#### Scenario: Output stream error triggers automatic rebuild on update
- **WHEN** the `cpal` output stream error callback fires due to device disconnect or default-device change
- **THEN** `AudioEngine` marks the stream errored and rebuilds it on a subsequent update once the cooldown interval elapses

### Requirement: Resilient Playlist Auto-Advance and Streaming Track Open
`WorldAudioPresenter` SHALL skip corrupt or unreadable tracks when advancing the `MUSIC/` playlist until a valid track opens (up to `music_tracks.len()` attempts), and `MusicStream::open_vfs` SHALL stream through `Vfs::open_read` instead of buffering entire files eagerly in RAM.

#### Scenario: Corrupt track in MUSIC/ is skipped cleanly
- **WHEN** the `MUSIC/` playlist contains one corrupt audio file followed by a valid track
- **THEN** `start_music` / `next_music_track` logs the corrupt file once, advances to the valid track, and keeps `music_started == true`
