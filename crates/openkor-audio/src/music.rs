//! Streaming `symphonia` MP3/WAV decoder backed by a bounded lock-free SPSC ring.

use std::io::{Cursor, Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle, Thread};
use std::time::Duration;

use openkor_vfs::{Vfs, VfsReadSeek};
use symphonia::core::codecs::audio::{AudioDecoder, AudioDecoderOptions};
use symphonia::core::errors::Error as SymphoniaError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, FormatReader, TrackType};
use symphonia::core::io::{MediaSource, MediaSourceStream};
use symphonia::core::meta::MetadataOptions;

use crate::AudioError;

/// Maximum music payload size accepted from callers or VFS (128 MiB).
pub const MAX_MUSIC_BYTES: usize = 128 * 1024 * 1024;

/// Bounded stereo frame capacity of the lock-free SPSC ring (~0.74 s at 44.1 kHz, 256 KiB).
const RING_CAPACITY_FRAMES: usize = 32_768;
const RING_MASK: usize = RING_CAPACITY_FRAMES - 1;
const PRODUCER_PARK_TIMEOUT: Duration = Duration::from_millis(5);

/// Abstract seekable, thread-safe audio byte source (zero `std::fs` coupling).
pub trait AudioSource: Read + Seek + Send + Sync + 'static {}

impl<T: Read + Seek + Send + Sync + 'static> AudioSource for T {}

/// Adapts a streaming [`VfsReadSeek`] (`Send`) to Symphonia's `MediaSource` (`Send + Sync`).
struct VfsMediaSource {
    inner: Mutex<Box<dyn VfsReadSeek>>,
    byte_len: u64,
}

impl Read for VfsMediaSource {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.inner
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .read(buf)
    }
}

impl Seek for VfsMediaSource {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.inner
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .seek(pos)
    }
}

impl MediaSource for VfsMediaSource {
    fn is_seekable(&self) -> bool {
        true
    }

    fn byte_len(&self) -> Option<u64> {
        Some(self.byte_len)
    }
}

/// Adapts any [`AudioSource`] to Symphonia's [`MediaSource`].
struct ReadSeekMediaSource {
    inner: Box<dyn AudioSource>,
    byte_len: Option<u64>,
}

impl ReadSeekMediaSource {
    fn new(mut inner: Box<dyn AudioSource>) -> Self {
        let byte_len = match inner.seek(SeekFrom::End(0)) {
            Ok(len) => {
                let _ = inner.seek(SeekFrom::Start(0));
                Some(len)
            }
            Err(_) => {
                let _ = inner.seek(SeekFrom::Start(0));
                None
            }
        };
        Self { inner, byte_len }
    }
}

impl Read for ReadSeekMediaSource {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        self.inner.read(buf)
    }
}

impl Seek for ReadSeekMediaSource {
    fn seek(&mut self, pos: SeekFrom) -> std::io::Result<u64> {
        self.inner.seek(pos)
    }
}

impl MediaSource for ReadSeekMediaSource {
    fn is_seekable(&self) -> bool {
        true
    }

    fn byte_len(&self) -> Option<u64> {
        self.byte_len
    }
}

/// Extracts the extension suffix from the basename of `path` (ignoring directory dots).
#[must_use]
pub fn extract_extension_hint(path: &str) -> Option<&str> {
    let basename = path.rsplit(['/', '\\']).next().unwrap_or(path);
    let dot = basename.rfind('.')?;
    if dot == 0 || dot + 1 >= basename.len() {
        return None;
    }
    Some(&basename[dot + 1..])
}

fn normalize_extension_hint(ext: &str) -> Option<String> {
    let trimmed = ext.trim().trim_start_matches('.');
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed.to_ascii_lowercase())
}

/// Single-producer single-consumer lock-free stereo `f32` ring buffer.
struct SpscRing {
    buf: Box<[AtomicU32]>,
    head: AtomicUsize,
    tail: AtomicUsize,
    eof: AtomicBool,
    stop: AtomicBool,
    producer_parked: AtomicBool,
}

impl SpscRing {
    fn new() -> Self {
        let mut storage = Vec::with_capacity(RING_CAPACITY_FRAMES * 2);
        storage.resize_with(RING_CAPACITY_FRAMES * 2, || AtomicU32::new(0));
        Self {
            buf: storage.into_boxed_slice(),
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
            eof: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            producer_parked: AtomicBool::new(false),
        }
    }

    fn push_frames(&self, frames: &[[f32; 2]]) -> usize {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        let used = tail.wrapping_sub(head);
        let free = RING_CAPACITY_FRAMES.saturating_sub(used);
        let count = frames.len().min(free);
        for (i, &[l, r]) in frames[..count].iter().enumerate() {
            let slot = (tail.wrapping_add(i) & RING_MASK) * 2;
            self.buf[slot].store(l.to_bits(), Ordering::Relaxed);
            self.buf[slot + 1].store(r.to_bits(), Ordering::Relaxed);
        }
        if count > 0 {
            self.tail.store(tail.wrapping_add(count), Ordering::Release);
        }
        count
    }

    fn pop_frame(&self) -> Option<[f32; 2]> {
        let head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        if head == tail {
            return None;
        }
        let slot = (head & RING_MASK) * 2;
        let l = f32::from_bits(self.buf[slot].load(Ordering::Relaxed));
        let r = f32::from_bits(self.buf[slot + 1].load(Ordering::Relaxed));
        self.head.store(head.wrapping_add(1), Ordering::Release);
        Some([l, r])
    }

    fn available_frames(&self) -> usize {
        let head = self.head.load(Ordering::Acquire);
        let tail = self.tail.load(Ordering::Acquire);
        tail.wrapping_sub(head)
    }

    /// Loads `eof` (`Acquire`) *before* `tail` (`Acquire`) so the final frames written
    /// before `eof.store(true, Release)` are never missed.
    fn is_eof_and_empty(&self) -> bool {
        if !self.eof.load(Ordering::Acquire) {
            return false;
        }
        self.available_frames() == 0
    }
}

/// Owned join handle for the background music decoder thread.
///
/// Extracted from [`MusicStream`] under the mixer lock and dropped *outside* the
/// lock so `join()` can never deadlock with the RT callback.
pub(crate) struct MusicDecoderHandle {
    ring: Arc<SpscRing>,
    thread: Option<JoinHandle<()>>,
}

impl MusicDecoderHandle {
    pub(crate) fn thread(&self) -> Option<&Thread> {
        self.thread.as_ref().map(JoinHandle::thread)
    }

    pub(crate) fn stop_and_join(&mut self) {
        self.ring.stop.store(true, Ordering::Release);
        if let Some(handle) = self.thread.take() {
            handle.thread().unpark();
            let _ = handle.join();
        }
    }
}

impl Drop for MusicDecoderHandle {
    fn drop(&mut self) {
        self.stop_and_join();
    }
}

/// Streaming MP3/WAV decoder handle owned by [`crate::MixerCore`].
pub struct MusicStream {
    ring: Arc<SpscRing>,
    src_rate: u32,
    decoder_handle: Option<MusicDecoderHandle>,
    cur: Option<[f32; 2]>,
    next: Option<[f32; 2]>,
    frac: f64,
}

impl MusicStream {
    /// Opens and validates a music stream from an abstract seekable source.
    ///
    /// Probes the format and decodes the first non-empty audio packet synchronously
    /// before spawning the background decoder thread.
    pub fn open_source(
        source: Box<dyn AudioSource>,
        ext_hint: Option<&str>,
    ) -> Result<Self, AudioError> {
        let media = ReadSeekMediaSource::new(source);
        if media.byte_len == Some(0) {
            return Err(AudioError::Decode("empty music stream".into()));
        }
        Self::open_media_source(Box::new(media), ext_hint)
    }

    fn open_media_source(
        media: Box<dyn MediaSource>,
        ext_hint: Option<&str>,
    ) -> Result<Self, AudioError> {
        let mss = MediaSourceStream::new(media, Default::default());

        let mut hint = Hint::new();
        if let Some(norm) = ext_hint.and_then(normalize_extension_hint) {
            hint.with_extension(&norm);
        }

        let mut format = symphonia::default::get_probe()
            .probe(
                &hint,
                mss,
                FormatOptions::default(),
                MetadataOptions::default(),
            )
            .map_err(|e| AudioError::Decode(format!("format probe failed: {e}")))?;

        let (track_id, codec_params) = format
            .first_track_known_codec(TrackType::Audio)
            .and_then(|t| Some((t.id, t.codec_params.as_ref()?.audio()?.clone())))
            .ok_or_else(|| AudioError::Decode("no supported audio track found".into()))?;

        // Disable gapless trimming (0.5 default) so headerless VBR MP3s aren't truncated by 17-frame length estimates.
        let mut decoder = symphonia::default::get_codecs()
            .make_audio_decoder(
                &codec_params,
                &AudioDecoderOptions::default().gapless(false),
            )
            .map_err(|e| AudioError::Decode(format!("decoder init failed: {e}")))?;

        let mut interleaved_scratch = Vec::new();
        let mut stereo_scratch = Vec::new();
        let Some(src_rate) = decode_next_nonempty_chunk(
            format.as_mut(),
            decoder.as_mut(),
            track_id,
            &mut interleaved_scratch,
            &mut stereo_scratch,
        )?
        else {
            return Err(AudioError::Decode(
                "stream produced zero audio frames".into(),
            ));
        };

        let ring = Arc::new(SpscRing::new());
        let pushed = ring.push_frames(&stereo_scratch);
        let initial_remainder = stereo_scratch[pushed..].to_vec();

        let thread_ring = Arc::clone(&ring);
        let join_handle = thread::Builder::new()
            .name("openkor-music-dec".into())
            .spawn(move || {
                decoder_thread_main(
                    thread_ring,
                    format,
                    decoder,
                    track_id,
                    interleaved_scratch,
                    initial_remainder,
                );
            })
            .map_err(AudioError::ThreadSpawn)?;

        let decoder_handle = Some(MusicDecoderHandle {
            ring: Arc::clone(&ring),
            thread: Some(join_handle),
        });

        Ok(Self {
            ring,
            src_rate,
            decoder_handle,
            cur: None,
            next: None,
            frac: 0.0,
        })
    }

    /// Opens and validates a music stream from an owned byte buffer.
    pub fn open_bytes(bytes: Vec<u8>, ext_hint: Option<&str>) -> Result<Self, AudioError> {
        if bytes.is_empty() || bytes.len() > MAX_MUSIC_BYTES {
            return Err(AudioError::InvalidInput(
                "music payload empty or exceeds 128 MiB",
            ));
        }
        Self::open_source(Box::new(Cursor::new(bytes)), ext_hint)
    }

    /// Opens and validates a music stream through [`openkor_vfs::Vfs`] using streaming `open_read`
    /// (enforcing the 128 MiB cap without eagerly reading the whole file into RAM).
    pub fn open_vfs(vfs: &dyn Vfs, path: &str) -> Result<Self, AudioError> {
        let meta = vfs.stat(path).map_err(AudioError::Vfs)?;
        if meta.is_dir || meta.size == 0 || meta.size > MAX_MUSIC_BYTES as u64 {
            return Err(AudioError::InvalidInput(
                "VFS music entry is empty, a directory, or exceeds 128 MiB",
            ));
        }
        let reader = vfs.open_read(path).map_err(AudioError::Vfs)?;
        let ext = extract_extension_hint(path);
        Self::open_media_source(
            Box::new(VfsMediaSource {
                inner: Mutex::new(reader),
                byte_len: meta.size,
            }),
            ext,
        )
    }

    #[must_use]
    pub fn source_sample_rate(&self) -> u32 {
        self.src_rate
    }

    /// Returns `true` while buffered/resampler frames remain or the decoder has not hit EOF.
    #[must_use]
    pub fn has_remaining_data(&self) -> bool {
        self.cur.is_some() || self.next.is_some() || !self.ring.is_eof_and_empty()
    }

    /// Detaches the decoder join handle so the caller can stop and join outside the mixer lock.
    pub(crate) fn take_decoder_handle(&mut self) -> Option<MusicDecoderHandle> {
        self.decoder_handle.take()
    }

    fn maybe_unpark_producer(&self) {
        if self.ring.available_frames() < RING_CAPACITY_FRAMES / 2
            && self.ring.producer_parked.swap(false, Ordering::AcqRel)
            && let Some(t) = self
                .decoder_handle
                .as_ref()
                .and_then(MusicDecoderHandle::thread)
        {
            t.unpark();
        }
    }

    /// Mixes up to `out.len() / 2` stereo frames into `out` scaled by `volume`,
    /// linearly resampling from `self.src_rate` to `dst_rate`.
    ///
    /// Returns `true` if the stream has completely drained (EOF reached and zero
    /// buffered or resampler frames remain).
    pub(crate) fn mix_into(&mut self, out: &mut [f32], dst_rate: u32, volume: f32) -> bool {
        let frames = out.len() / 2;
        if frames == 0 || dst_rate == 0 {
            return !self.has_remaining_data();
        }

        let drained = if self.src_rate == dst_rate
            && self.frac == 0.0
            && self.cur.is_none()
            && self.next.is_none()
        {
            let mut hit_eof = false;
            for frame in 0..frames {
                if let Some([l, r]) = self.ring.pop_frame() {
                    out[frame * 2] += l * volume;
                    out[frame * 2 + 1] += r * volume;
                } else {
                    hit_eof = self.ring.is_eof_and_empty();
                    break;
                }
            }
            hit_eof || !self.has_remaining_data()
        } else {
            let step = f64::from(self.src_rate) / f64::from(dst_rate);
            let mut ended = false;
            for frame in 0..frames {
                // Consume any pending downsampling skips left over from a prior transient underrun.
                while self.cur.is_none() && self.frac >= 1.0 {
                    if self.ring.pop_frame().is_some() {
                        self.frac -= 1.0;
                    } else if self.ring.is_eof_and_empty() {
                        self.frac = 0.0;
                        ended = true;
                        break;
                    } else {
                        break;
                    }
                }
                if ended || (self.cur.is_none() && self.frac >= 1.0) {
                    break;
                }

                if self.cur.is_none() {
                    self.cur = self.ring.pop_frame();
                }
                let Some(c) = self.cur else {
                    if self.ring.is_eof_and_empty() {
                        self.frac = 0.0;
                        ended = true;
                    }
                    break;
                };

                if self.next.is_none() {
                    self.next = self.ring.pop_frame();
                }

                if let Some(n) = self.next {
                    let frac = self.frac as f32;
                    let l = c[0] + (n[0] - c[0]) * frac;
                    let r = c[1] + (n[1] - c[1]) * frac;
                    out[frame * 2] += l * volume;
                    out[frame * 2 + 1] += r * volume;

                    self.frac += step;
                    while self.frac >= 1.0 {
                        if let Some(nxt) = self.next.take() {
                            self.cur = Some(nxt);
                            self.next = self.ring.pop_frame();
                            self.frac -= 1.0;
                        } else if self.cur.is_some() {
                            // Drop `cur` and preserve remaining `self.frac` (>= 0.0) across any underrun.
                            self.cur = self.ring.pop_frame();
                            self.frac -= 1.0;
                            if self.cur.is_none() {
                                if self.ring.is_eof_and_empty() {
                                    self.frac = 0.0;
                                    ended = true;
                                }
                                break;
                            }
                        } else if self.ring.pop_frame().is_some() {
                            self.frac -= 1.0;
                        } else {
                            if self.ring.is_eof_and_empty() {
                                self.frac = 0.0;
                                ended = true;
                            }
                            break;
                        }
                    }
                    if ended {
                        break;
                    }
                } else if self.ring.is_eof_and_empty() {
                    // Hold the final source frame across its last fractional output span.
                    out[frame * 2] += c[0] * volume;
                    out[frame * 2 + 1] += c[1] * volume;
                    self.frac += step;
                    if self.frac >= 1.0 {
                        self.cur = None;
                        self.frac = 0.0;
                        ended = true;
                        break;
                    }
                } else {
                    // Transient underrun while decoder thread is still running: emit silence
                    // without mutating `cur` or `frac` and keep playback running.
                    break;
                }
            }
            ended || !self.has_remaining_data()
        };

        self.maybe_unpark_producer();
        drained
    }

    /// Test-only helper constructing a synthetic streaming ring for deterministic
    /// underrun/drain unit tests without audio files.
    #[cfg(test)]
    pub(crate) fn synthetic_for_test(src_rate: u32) -> (Self, SyntheticRingProducer) {
        let ring = Arc::new(SpscRing::new());
        let prod = SyntheticRingProducer {
            ring: Arc::clone(&ring),
        };
        let stream = Self {
            ring,
            src_rate,
            decoder_handle: None,
            cur: None,
            next: None,
            frac: 0.0,
        };
        (stream, prod)
    }
}

#[cfg(test)]
pub(crate) struct SyntheticRingProducer {
    ring: Arc<SpscRing>,
}

#[cfg(test)]
impl SyntheticRingProducer {
    pub(crate) fn push(&self, frames: &[[f32; 2]]) -> usize {
        self.ring.push_frames(frames)
    }

    pub(crate) fn finish_eof(&self) {
        self.ring.eof.store(true, Ordering::Release);
    }
}

fn push_all_or_stop(ring: &SpscRing, mut slice: &[[f32; 2]]) -> bool {
    while !slice.is_empty() {
        if ring.stop.load(Ordering::Acquire) {
            return false;
        }
        let n = ring.push_frames(slice);
        if n > 0 {
            slice = &slice[n..];
        } else {
            ring.producer_parked.store(true, Ordering::Release);
            if ring.stop.load(Ordering::Acquire) {
                ring.producer_parked.store(false, Ordering::Relaxed);
                return false;
            }
            if ring.available_frames() >= RING_CAPACITY_FRAMES {
                thread::park_timeout(PRODUCER_PARK_TIMEOUT);
            }
            ring.producer_parked.store(false, Ordering::Relaxed);
        }
    }
    true
}

fn decoder_thread_main(
    ring: Arc<SpscRing>,
    mut format: Box<dyn FormatReader>,
    mut decoder: Box<dyn AudioDecoder>,
    track_id: u32,
    mut interleaved_scratch: Vec<f32>,
    initial_remainder: Vec<[f32; 2]>,
) {
    if !push_all_or_stop(&ring, &initial_remainder) {
        ring.eof.store(true, Ordering::Release);
        return;
    }

    let mut stereo_scratch = Vec::new();
    while !ring.stop.load(Ordering::Acquire) {
        match decode_next_nonempty_chunk(
            format.as_mut(),
            decoder.as_mut(),
            track_id,
            &mut interleaved_scratch,
            &mut stereo_scratch,
        ) {
            Ok(Some(_rate)) => {
                if !push_all_or_stop(&ring, &stereo_scratch) {
                    break;
                }
            }
            Ok(None) => break,
            Err(err) => {
                log::warn!("music decoder stopped on error: {err}");
                break;
            }
        }
    }
    ring.eof.store(true, Ordering::Release);
}

fn decode_next_nonempty_chunk(
    format: &mut dyn FormatReader,
    decoder: &mut dyn AudioDecoder,
    track_id: u32,
    interleaved_scratch: &mut Vec<f32>,
    out_stereo: &mut Vec<[f32; 2]>,
) -> Result<Option<u32>, AudioError> {
    out_stereo.clear();
    loop {
        let packet = match format.next_packet() {
            Ok(Some(pkt)) => pkt,
            Ok(None) => return Ok(None),
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                return Ok(None);
            }
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(err) => return Err(AudioError::Decode(format!("demux error: {err}"))),
        };

        if packet.track_id != track_id {
            continue;
        }

        let decoded = match decoder.decode(&packet) {
            Ok(buf) => buf,
            Err(SymphoniaError::DecodeError(_)) => continue,
            Err(SymphoniaError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(SymphoniaError::IoError(err))
                if err.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                return Ok(None);
            }
            Err(err) => return Err(AudioError::Decode(format!("decode error: {err}"))),
        };

        let frames = decoded.frames();
        if frames == 0 {
            continue;
        }
        let rate = decoded.spec().rate();
        let channels = decoded.num_planes();
        if rate == 0 || channels == 0 {
            return Err(AudioError::Decode(
                "decoded audio buffer has zero rate or channels".into(),
            ));
        }

        decoded.copy_to_vec_interleaved(interleaved_scratch);

        out_stereo.clear();
        out_stereo.reserve(frames);
        let sanitize = |s: f32| if s.is_finite() { s } else { 0.0 };
        if channels == 1 {
            for &s in interleaved_scratch.iter() {
                let v = sanitize(s);
                out_stereo.push([v, v]);
            }
        } else {
            for ch_frame in interleaved_scratch.chunks_exact(channels) {
                out_stereo.push([sanitize(ch_frame[0]), sanitize(ch_frame[1])]);
            }
        }

        if !out_stereo.is_empty() {
            return Ok(Some(rate));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use openkor_vfs::MemoryVfs;

    pub(crate) fn make_wav_pcm16(sample_rate: u32, channels: u16, samples: &[i16]) -> Vec<u8> {
        let data_bytes = (samples.len() * 2) as u32;
        let byte_rate = sample_rate * u32::from(channels) * 2;
        let block_align = channels * 2;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        for &s in samples {
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn make_wav_pcm8(sample_rate: u32, channels: u16, samples: &[u8]) -> Vec<u8> {
        let data_bytes = samples.len() as u32;
        let byte_rate = sample_rate * u32::from(channels);
        let block_align = channels;
        let mut out = Vec::with_capacity(44 + data_bytes as usize);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_bytes.to_le_bytes());
        out.extend_from_slice(samples);
        out
    }

    pub(crate) fn make_synthetic_3frame_mp3() -> Vec<u8> {
        let mut data = Vec::with_capacity(417 * 3);
        for _ in 0..3 {
            let mut frame = [0u8; 417];
            frame[0] = 0xFF;
            frame[1] = 0xFB;
            frame[2] = 0x90;
            frame[3] = 0x00;
            data.extend_from_slice(&frame);
        }
        data
    }

    #[test]
    fn extension_hint_extracts_basename_only() {
        assert_eq!(extract_extension_hint("MUSIC/track01l.MP3"), Some("MP3"));
        assert_eq!(extract_extension_hint(r"..\game\track.wav"), Some("wav"));
        assert_eq!(extract_extension_hint("../dir.with.dot/noext"), None);
        assert_eq!(extract_extension_hint(".hidden"), None);
        assert_eq!(extract_extension_hint("trailing."), None);
    }

    #[test]
    fn read_seek_media_source_reports_byte_len() {
        let src = ReadSeekMediaSource::new(Box::new(Cursor::new(vec![1u8, 2, 3, 4, 5])));
        assert!(src.is_seekable());
        assert_eq!(src.byte_len(), Some(5));
    }

    #[test]
    fn decodes_wav_8_and_16_bit_including_1_sample_and_16_sample() {
        // 1-sample mono 16-bit WAV at 22050 Hz resampled to 44100 Hz
        let wav1 = make_wav_pcm16(22_050, 1, &[16_384]);
        let mut s1 = MusicStream::open_bytes(wav1, Some("WAV")).expect("1-sample wav");
        assert_eq!(s1.source_sample_rate(), 22_050);
        // Wait briefly for decoder thread EOF
        while !s1.ring.eof.load(Ordering::Acquire) {
            thread::yield_now();
        }
        assert!(s1.has_remaining_data());
        let mut out = [0.0f32; 8];
        let drained = s1.mix_into(&mut out, 44_100, 1.0);
        assert!(drained);
        assert!((out[0] - 0.5).abs() < 1e-3);
        assert!((out[2] - 0.5).abs() < 1e-3);
        assert_eq!(out[4], 0.0);

        // 16-sample mono 16-bit WAV
        let wav16 = make_wav_pcm16(22_050, 1, &[8_192; 16]);
        let mut s16 = MusicStream::open_bytes(wav16, Some(".wav")).expect("16-sample wav");
        while !s16.ring.eof.load(Ordering::Acquire) {
            thread::yield_now();
        }
        let mut buf = [0.0f32; 128];
        assert!(s16.mix_into(&mut buf, 44_100, 1.0));
        assert!(!s16.has_remaining_data());

        // 8-bit stereo WAV
        let wav8 = make_wav_pcm8(22_050, 2, &[192, 64, 192, 64, 128, 128]);
        let mut s8 = MusicStream::open_bytes(wav8, None).expect("8-bit stereo wav");
        while !s8.ring.eof.load(Ordering::Acquire) {
            thread::yield_now();
        }
        let mut b8 = [0.0f32; 16];
        assert!(s8.mix_into(&mut b8, 22_050, 1.0));
        assert!(b8[0] > 0.4 && b8[1] < -0.4);
    }

    #[test]
    fn decodes_synthetic_3frame_mp3_and_misnamed_hints_and_rejects_corrupt() {
        let mp3 = make_synthetic_3frame_mp3();
        let mut s = MusicStream::open_bytes(mp3.clone(), Some("mp3")).expect("synthetic mp3");
        assert_eq!(s.source_sample_rate(), 44_100);
        assert!(s.has_remaining_data());
        drop(s.take_decoder_handle());

        // Misnamed extension hint (.wav on MP3 bytes, .mp3 on WAV bytes) still succeeds.
        let s_mis1 = MusicStream::open_bytes(mp3, Some("wav")).expect("misnamed mp3 as wav");
        drop(s_mis1);
        let wav = make_wav_pcm16(22_050, 1, &[1000; 32]);
        let s_mis2 = MusicStream::open_bytes(wav, Some("mp3")).expect("misnamed wav as mp3");
        drop(s_mis2);

        // Corrupt & empty inputs fail cleanly without spawning a thread.
        assert!(MusicStream::open_bytes(Vec::new(), Some("mp3")).is_err());
        assert!(
            MusicStream::open_bytes(b"NOT_AN_MP3_FILE_AT_ALL_1234567890".to_vec(), Some("mp3"))
                .is_err()
        );
    }

    #[test]
    fn vfs_loading_and_128mb_cap_and_rapid_open_close() {
        let vfs = MemoryVfs::new();
        vfs.create_dir_all("MUSIC").unwrap();
        let wav = make_wav_pcm16(22_050, 1, &[4_096; 64]);
        vfs.write("MUSIC/TestTrack.WAV", &wav).unwrap();

        for _ in 0..8 {
            let mut s = MusicStream::open_vfs(&vfs, "music\\testtrack.wav").expect("vfs wav");
            assert!(s.has_remaining_data());
            if let Some(mut h) = s.take_decoder_handle() {
                h.stop_and_join();
            }
        }

        // Empty file rejected via stat before read
        vfs.write("MUSIC/empty.mp3", &[]).unwrap();
        assert!(MusicStream::open_vfs(&vfs, "MUSIC/empty.mp3").is_err());

        // Oversized (>128 MiB) rejected via stat BEFORE calling read()
        struct OversizedStatVfs;
        impl Vfs for OversizedStatVfs {
            fn read(&self, _path: &str) -> Result<Vec<u8>, openkor_vfs::VfsError> {
                panic!("open_vfs must reject >128 MiB from stat() before calling read()");
            }
            fn write(&self, _path: &str, _data: &[u8]) -> Result<(), openkor_vfs::VfsError> {
                unreachable!()
            }
            fn write_atomic(&self, _path: &str, _data: &[u8]) -> Result<(), openkor_vfs::VfsError> {
                unreachable!()
            }
            fn stat(&self, _path: &str) -> Result<openkor_vfs::VfsMetadata, openkor_vfs::VfsError> {
                Ok(openkor_vfs::VfsMetadata {
                    size: (MAX_MUSIC_BYTES as u64) + 1,
                    mtime_nanos: 0,
                    is_dir: false,
                })
            }
            fn list_dir(
                &self,
                _dir: &str,
            ) -> Result<Vec<openkor_vfs::VfsDirEntry>, openkor_vfs::VfsError> {
                unreachable!()
            }
            fn create_dir_all(&self, _path: &str) -> Result<(), openkor_vfs::VfsError> {
                unreachable!()
            }
            fn remove_file(&self, _path: &str) -> Result<(), openkor_vfs::VfsError> {
                unreachable!()
            }
        }
        assert!(MusicStream::open_vfs(&OversizedStatVfs, "MUSIC/huge.mp3").is_err());
    }

    #[test]
    fn transient_underrun_emits_silence_and_preserves_resampler_phase() {
        let (mut stream, prod) = MusicStream::synthetic_for_test(22_050);
        // Push only 1 frame, do NOT mark EOF yet.
        assert_eq!(prod.push(&[[0.5, -0.5]]), 1);
        let mut out = [0.0f32; 8];
        let drained = stream.mix_into(&mut out, 44_100, 1.0);
        assert!(!drained, "must not drain before EOF");
        assert!(stream.has_remaining_data());
        assert_eq!(out, [0.0; 8], "transient underrun outputs silence");

        // Now push second frame and mark EOF; phase was preserved at frac=0.0.
        assert_eq!(prod.push(&[[1.0, -1.0]]), 1);
        prod.finish_eof();
        let mut out2 = [0.0f32; 10];
        let drained2 = stream.mix_into(&mut out2, 44_100, 1.0);
        assert!(drained2);
        // Frame 0: 0.5, Frame 1: midpoint 0.75, Frame 2 & 3: held 1.0
        assert!((out2[0] - 0.5).abs() < 1e-5);
        assert!((out2[2] - 0.75).abs() < 1e-5);
        assert!((out2[4] - 1.0).abs() < 1e-5);
        assert!((out2[6] - 1.0).abs() < 1e-5);
        assert_eq!(out2[8], 0.0);
    }

    #[test]
    fn downsampling_preserves_phase_across_mid_stream_underrun() {
        // 48 kHz -> 44.1 kHz and 96 kHz -> 44.1 kHz (step > 2.0, skips multiple frames)
        let (mut s48, p48) = MusicStream::synthetic_for_test(48_000);
        let ramp48: Vec<[f32; 2]> = (0..16)
            .map(|i| [i as f32 * 0.05, -(i as f32 * 0.05)])
            .collect();
        p48.push(&ramp48);
        p48.finish_eof();
        let mut out48 = [0.0f32; 32];
        assert!(s48.mix_into(&mut out48, 44_100, 1.0));
        assert!(out48[0].abs() < 1e-6);
        assert!(out48[2] > 0.05 && out48[2] < 0.06);

        // 96 kHz -> 44.1 kHz (step ~= 2.17687): push only 2 frames, trigger underrun,
        // then push frames 2..6 and verify exact fractional phase at source pos 2.17687!
        let (mut s96, p96) = MusicStream::synthetic_for_test(96_000);
        let ramp96: Vec<[f32; 2]> = (0..8).map(|i| [i as f32 * 0.1, 0.0]).collect();
        assert_eq!(p96.push(&ramp96[..2]), 2);
        let mut first = [0.0f32; 4]; // request 2 output frames; frame 1 hits underrun
        assert!(!s96.mix_into(&mut first, 44_100, 1.0));
        assert!((first[0] - 0.0).abs() < 1e-6);
        assert_eq!(first[2], 0.0, "underrun frame emits silence");

        // Supply remaining frames + EOF: next output frame must sample source pos 2.17687 -> ~0.217687
        assert_eq!(p96.push(&ramp96[2..]), 6);
        p96.finish_eof();
        let mut rest = [0.0f32; 8];
        assert!(s96.mix_into(&mut rest, 44_100, 1.0));
        let expected_pos1 = (96_000.0_f64 / 44_100.0_f64) * 0.1;
        assert!(
            (f64::from(rest[0]) - expected_pos1).abs() < 1e-4,
            "expected {expected_pos1}, got {}",
            rest[0]
        );
    }

    #[test]
    fn ring_wraparound_park_unpark_and_close_while_parked() {
        // 40,000 frames (> RING_CAPACITY_FRAMES = 32,768) exercises ring fill, producer park,
        // consumer unpark, full wrap-around, and clean EOF drain.
        let total = 40_000usize;
        let samples: Vec<i16> = (0..total).map(|i| ((i % 100) as i16) * 200).collect();
        let wav = make_wav_pcm16(44_100, 1, &samples);

        // Case A: Stream through full wrap-around to EOF.
        let mut s = MusicStream::open_bytes(wav.clone(), Some("wav")).expect("40k wav");
        let mut chunk = [0.0f32; 512 * 2];
        let mut rendered_frames = 0usize;
        for _ in 0..2000 {
            chunk.fill(0.0);
            let drained = s.mix_into(&mut chunk, 44_100, 1.0);
            for lr in chunk.as_chunks::<2>().0 {
                if lr[0] != 0.0 || lr[1] != 0.0 {
                    rendered_frames += 1;
                }
            }
            if drained {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert!(
            !s.has_remaining_data(),
            "40k-frame stream must drain to EOF"
        );
        // Every 100th sample is 0; 99% of 40,000 = 39,600 non-zero frames.
        assert_eq!(rendered_frames, 39_600);

        // Case B: Close/drop while decoder thread is parked on a full 32,768-frame ring.
        let mut s_park = MusicStream::open_bytes(wav, Some("wav")).expect("40k wav park");
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !s_park.ring.producer_parked.load(Ordering::Acquire)
            && std::time::Instant::now() < deadline
        {
            thread::sleep(Duration::from_millis(1));
        }
        if let Some(mut handle) = s_park.take_decoder_handle() {
            handle.stop_and_join();
        }
    }

    #[test]
    fn decodes_id3v2_and_id3v1_tagged_mp3_and_drains_to_eof() {
        // Exceed Symphonia's 1 MiB max_probe_depth so removing the `id3v2` feature fails probing.
        const ID3V2_PAYLOAD_LEN: usize = (64 << 14) + 32; // 1_048_608 bytes
        let mut tagged = Vec::with_capacity(10 + ID3V2_PAYLOAD_LEN + 417 * 3 + 128);
        // 10-byte ID3v2.3 header (synchsafe size = 1_048_608) + valid TIT2 frame + zero padding.
        tagged.extend_from_slice(b"ID3");
        tagged.extend_from_slice(&[3, 0, 0, 0, 64, 0, 32]);
        tagged.extend_from_slice(b"TIT2");
        tagged.extend_from_slice(&5u32.to_be_bytes());
        tagged.extend_from_slice(&[0, 0, 0]);
        tagged.extend_from_slice(b"Test");
        tagged.resize(10 + ID3V2_PAYLOAD_LEN, 0);

        tagged.extend_from_slice(&make_synthetic_3frame_mp3());

        // 128-byte trailing ID3v1 tag.
        let mut id3v1 = [0u8; 128];
        id3v1[..3].copy_from_slice(b"TAG");
        id3v1[3..7].copy_from_slice(b"Test");
        tagged.extend_from_slice(&id3v1);

        let mut s = MusicStream::open_bytes(tagged, Some("mp3")).expect("tagged mp3");
        assert_eq!(s.source_sample_rate(), 44_100);
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !s.ring.eof.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
            thread::yield_now();
        }
        assert!(s.ring.eof.load(Ordering::Acquire), "decoder must reach EOF");
        let mut buf = [0.0f32; 2048 * 2];
        let mut drained = false;
        for _ in 0..16 {
            buf.fill(0.0);
            if s.mix_into(&mut buf, 44_100, 1.0) {
                drained = true;
                break;
            }
        }
        assert!(drained, "tagged mp3 must drain cleanly to EOF");
        assert!(!s.has_remaining_data());
    }

    #[test]
    fn decodes_headerless_mixed_bitrate_vbr_mp3_without_truncation() {
        // 17 frames @ 320 kbps (1044 B) + 23 frames @ 128 kbps (417 B) = 40 MPEG frames (46,080 PCM frames).
        // Symphonia's 17-frame estimator guesses ~26 frames; gapless(false) must decode all 40 frames.
        let mut vbr = Vec::with_capacity(17 * 1044 + 23 * 417);
        for _ in 0..17 {
            let mut frame = [0u8; 1044];
            frame[0..4].copy_from_slice(&[0xFF, 0xFB, 0xE0, 0x00]);
            vbr.extend_from_slice(&frame);
        }
        for _ in 0..23 {
            let mut frame = [0u8; 417];
            frame[0..4].copy_from_slice(&[0xFF, 0xFB, 0x90, 0x00]);
            vbr.extend_from_slice(&frame);
        }

        let s = MusicStream::open_bytes(vbr, Some("mp3")).expect("vbr mp3");
        assert_eq!(s.source_sample_rate(), 44_100);
        let mut drained_frames = 0usize;
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !s.ring.is_eof_and_empty() && std::time::Instant::now() < deadline {
            if s.ring.pop_frame().is_some() {
                drained_frames += 1;
                s.maybe_unpark_producer();
            } else {
                thread::yield_now();
            }
        }
        assert!(s.ring.is_eof_and_empty(), "vbr mp3 must reach EOF");
        assert_eq!(drained_frames, 40 * 1152);
    }

    #[test]
    fn decodes_4ch_wav_selecting_front_lr_channels() {
        let samples: [i16; 8] = [16_384, -16_384, 32_767, -32_768, 8_192, -8_192, 0, 0];
        let wav = make_wav_pcm16(22_050, 4, &samples);
        let mut s = MusicStream::open_bytes(wav, Some("wav")).expect("4ch wav");
        assert_eq!(s.source_sample_rate(), 22_050);
        while !s.ring.eof.load(Ordering::Acquire) {
            thread::yield_now();
        }
        let mut out = [0.0f32; 8];
        assert!(s.mix_into(&mut out, 22_050, 1.0));
        assert!((out[0] - 0.5).abs() < 1e-3);
        assert!((out[1] + 0.5).abs() < 1e-3);
        assert!((out[2] - 0.25).abs() < 1e-3);
        assert!((out[3] + 0.25).abs() < 1e-3);
        assert_eq!(out[4], 0.0);
    }

    #[test]
    fn opens_and_streams_retail_track01l_mp3_via_host_fs_when_present() {
        let game_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("game");
        if !game_dir.join("MUSIC").join("track01l.mp3").is_file() {
            return;
        }
        let host_fs = openkor_vfs::HostFs::with_root(&game_dir);
        let mut s = MusicStream::open_vfs(&host_fs, "MUSIC/track01l.mp3").expect("retail mp3");
        assert_eq!(s.source_sample_rate(), 22_050);
        assert!(s.has_remaining_data());

        // Mix chunks at native 22.05 kHz until audible samples appear (~0.77 s leading silence in track01l.mp3).
        let mut out = [0.0f32; 1024 * 2];
        let mut peak = 0.0f32;
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while std::time::Instant::now() < deadline {
            out.fill(0.0);
            let drained = s.mix_into(&mut out, 22_050, 1.0);
            peak = out.iter().fold(peak, |acc, &v| acc.max(v.abs()));
            if peak > 1e-4 || drained {
                break;
            }
            thread::sleep(Duration::from_millis(1));
        }
        assert!(peak > 1e-4, "retail track01l.mp3 produced silent output");

        if let Some(mut handle) = s.take_decoder_handle() {
            handle.stop_and_join();
        }
    }

    #[test]
    fn opens_and_streams_wav_via_memory_vfs() {
        let vfs = openkor_vfs::MemoryVfs::new();
        vfs.create_dir_all("MUSIC").unwrap();
        let wav = make_wav_pcm16(22_050, 2, &[16_384, -16_384, 8_192, -8_192]);
        vfs.write("MUSIC/test.wav", &wav).unwrap();

        let mut s = MusicStream::open_vfs(&vfs, "MUSIC/test.wav").expect("memory vfs wav");
        assert_eq!(s.source_sample_rate(), 22_050);
        while !s.ring.eof.load(Ordering::Acquire) {
            thread::yield_now();
        }
        let mut out = [0.0f32; 4];
        assert!(s.mix_into(&mut out, 22_050, 1.0));
        assert!((out[0] - 0.5).abs() < 1e-3);
        assert!((out[1] + 0.5).abs() < 1e-3);
    }
}
