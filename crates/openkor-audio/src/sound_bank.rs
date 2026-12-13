//! Pure-Rust RIFF/WAVE PCM decoder and VFS-backed retail `.res` `SOUNDFILES`/`SOUNDS`
//! [`SoundBank`] (`#![forbid(unsafe_code)]`, Stage `4d-2a`).

use std::collections::BTreeMap;

use openkor_formats::scene_res::parse_scene_res;
use openkor_vfs::Vfs;

use crate::{AudioError, VoiceFormat};

/// Decoded uncompressed PCM sound sample ready for [`crate::AudioEngine::voice_alloc`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PcmSample {
    pub format: VoiceFormat,
    pub pcm_data: Vec<u8>,
}

/// Decodes a standard uncompressed PCM RIFF/WAVE payload (`format_tag == 1`, `8` or `16` bits,
/// `1` or `2` channels), cleanly skipping auxiliary RIFF chunks (`LIST`, `fact`, `cue `, etc.).
pub fn parse_wav_pcm(bytes: &[u8]) -> Result<PcmSample, AudioError> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(AudioError::Decode(
            "invalid WAV header (missing RIFF/WAVE)".into(),
        ));
    }

    let mut fmt: Option<VoiceFormat> = None;
    let mut pcm_slice: Option<&[u8]> = None;
    let mut cursor = 12usize;

    while cursor + 8 <= bytes.len() {
        let chunk_id = &bytes[cursor..cursor + 4];
        let chunk_size = u32::from_le_bytes([
            bytes[cursor + 4],
            bytes[cursor + 5],
            bytes[cursor + 6],
            bytes[cursor + 7],
        ]) as usize;
        let data_start = cursor + 8;
        let Some(data_end) = data_start.checked_add(chunk_size) else {
            return Err(AudioError::Decode("WAV chunk size overflow".into()));
        };
        if data_end > bytes.len() {
            return Err(AudioError::Decode(format!(
                "truncated WAV chunk {:?}: need {data_end}, have {}",
                String::from_utf8_lossy(chunk_id),
                bytes.len()
            )));
        }

        if chunk_id == b"fmt " {
            if chunk_size < 16 {
                return Err(AudioError::Decode(format!(
                    "WAV fmt chunk too small: {chunk_size} < 16"
                )));
            }
            let d = &bytes[data_start..data_start + 16];
            let format_tag = u16::from_le_bytes([d[0], d[1]]);
            if format_tag != 1 {
                return Err(AudioError::Decode(format!(
                    "unsupported WAV format tag {format_tag} (only PCM=1 supported)"
                )));
            }
            let channels = u16::from_le_bytes([d[2], d[3]]);
            let sample_rate = u32::from_le_bytes([d[4], d[5], d[6], d[7]]);
            let bits_per_sample = u16::from_le_bytes([d[14], d[15]]);
            if !(1..=2).contains(&channels) {
                return Err(AudioError::Decode(format!(
                    "unsupported WAV channel count {channels}"
                )));
            }
            if bits_per_sample != 8 && bits_per_sample != 16 {
                return Err(AudioError::Decode(format!(
                    "unsupported WAV bits_per_sample {bits_per_sample}"
                )));
            }
            if sample_rate == 0 {
                return Err(AudioError::Decode(
                    "WAV sample_rate must be non-zero".into(),
                ));
            }
            fmt = Some(VoiceFormat {
                channels,
                sample_rate,
                bits_per_sample,
            });
        } else if chunk_id == b"data" {
            pcm_slice = Some(&bytes[data_start..data_end]);
        }

        // RIFF chunks are word-aligned (padded by 1 byte when `chunk_size` is odd).
        let padded = data_end.saturating_add(chunk_size & 1);
        if padded <= cursor {
            break;
        }
        cursor = padded;
    }

    let format = fmt.ok_or_else(|| AudioError::Decode("WAV missing fmt chunk".into()))?;
    let raw_pcm = pcm_slice.ok_or_else(|| AudioError::Decode("WAV missing data chunk".into()))?;
    let frame_bytes = usize::from(format.channels) * usize::from(format.bits_per_sample / 8);
    let aligned_len = (raw_pcm.len() / frame_bytes) * frame_bytes;
    if aligned_len == 0 {
        return Err(AudioError::Decode(
            "WAV data chunk contains zero frames".into(),
        ));
    }

    Ok(PcmSample {
        format,
        pcm_data: raw_pcm[..aligned_len].to_vec(),
    })
}

/// Deterministic `BTreeMap`-backed PCM sound bank loaded from retail `.res` `SOUNDFILES`/`SOUNDS`.
#[derive(Debug, Clone, Default)]
pub struct SoundBank {
    samples: Vec<Option<PcmSample>>,
    aliases: BTreeMap<String, usize>,
    by_name: BTreeMap<String, usize>,
}

impl SoundBank {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Inserts a single decoded [`PcmSample`] under `alias` (case-insensitive), returning its index.
    pub fn insert_alias(&mut self, alias: &str, sample: PcmSample) -> usize {
        let idx = self.samples.len();
        self.samples.push(Some(sample));
        self.aliases.insert(alias.to_ascii_lowercase(), idx);
        idx
    }

    /// Loads `SOUNDFILES` and `SOUNDS` from a retail `.res` pack (e.g., `"COMMON/COMMON.RES"`)
    /// through a case-insensitive [`Vfs`] with zero direct `std::fs` calls.
    pub fn load_from_res_vfs(vfs: &dyn Vfs, res_path: &str) -> Result<Self, AudioError> {
        let bytes = vfs.read(res_path).map_err(AudioError::Vfs)?;
        let res = parse_scene_res(&bytes)
            .map_err(|e| AudioError::Decode(format!("parse {res_path}: {e}")))?;
        let base_dir = parent_dir(res_path);

        let mut bank = Self {
            samples: Vec::with_capacity(res.sound_files.len()),
            aliases: BTreeMap::new(),
            by_name: BTreeMap::new(),
        };

        for (idx, entry) in res.sound_files.iter().enumerate() {
            let decoded = if let Some(range) = entry.payload.as_ref() {
                bytes
                    .get(range.clone())
                    .and_then(|slice| parse_wav_pcm(slice).ok())
            } else if !entry.noload && !entry.name.is_empty() {
                let rel = join_rel_path(&base_dir, &entry.name);
                vfs.read(&rel).ok().and_then(|b| parse_wav_pcm(&b).ok())
            } else {
                None
            };
            if decoded.is_some() && !entry.name.is_empty() {
                let normalized = entry.name.replace('\\', "/").to_ascii_lowercase();
                bank.by_name.insert(normalized.clone(), idx);
                if let Some(stem) = normalized
                    .rsplit('/')
                    .next()
                    .and_then(|f| f.strip_suffix(".wav"))
                {
                    bank.by_name.entry(stem.to_owned()).or_insert(idx);
                }
            }
            bank.samples.push(decoded);
        }

        for alias in &res.sounds {
            if let Ok(idx) = usize::try_from(alias.sample_index)
                && idx < bank.samples.len()
                && bank.samples[idx].is_some()
            {
                bank.aliases.insert(alias.name.to_ascii_lowercase(), idx);
            }
        }

        Ok(bank)
    }

    /// Resolves a sound sample by case-insensitive `SOUNDS` alias (e.g., `"idleSound"`) or filename/stem.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&PcmSample> {
        let lower = name.to_ascii_lowercase();
        let idx = self
            .aliases
            .get(&lower)
            .or_else(|| self.by_name.get(&lower))
            .copied()?;
        self.samples.get(idx)?.as_ref()
    }

    /// Number of decoded PCM samples stored in the bank.
    #[must_use]
    pub fn sample_count(&self) -> usize {
        self.samples.iter().filter(|s| s.is_some()).count()
    }

    /// Number of resolved `SOUNDS` aliases pointing to decoded samples.
    #[must_use]
    pub fn alias_count(&self) -> usize {
        self.aliases.len()
    }
}

fn parent_dir(path: &str) -> String {
    let norm = path.replace('\\', "/");
    match norm.rsplit_once('/') {
        Some((dir, _)) => dir.to_owned(),
        None => String::new(),
    }
}

fn join_rel_path(base_dir: &str, name: &str) -> String {
    let clean = name.replace('\\', "/");
    let clean = clean.trim_start_matches('/');
    if base_dir.is_empty() {
        clean.to_owned()
    } else {
        format!("{}/{clean}", base_dir.trim_end_matches('/'))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn build_test_wav(
        channels: u16,
        sample_rate: u32,
        bits: u16,
        pcm: &[u8],
    ) -> Vec<u8> {
        let byte_rate = sample_rate * u32::from(channels) * u32::from(bits / 8);
        let block_align = channels * (bits / 8);
        let riff_size = 4 + (8 + 16) + (8 + pcm.len() as u32 + (pcm.len() as u32 & 1));
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&riff_size.to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes()); // PCM
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&sample_rate.to_le_bytes());
        out.extend_from_slice(&byte_rate.to_le_bytes());
        out.extend_from_slice(&block_align.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        out.extend_from_slice(pcm);
        if pcm.len() & 1 != 0 {
            out.push(0);
        }
        out
    }

    #[test]
    fn parse_wav_pcm_decodes_valid_and_rejects_malformed() {
        let wav = build_test_wav(1, 11_025, 8, &[128, 130, 126, 128]);
        let sample = parse_wav_pcm(&wav).expect("valid 8-bit mono WAV");
        assert_eq!(sample.format.channels, 1);
        assert_eq!(sample.format.sample_rate, 11_025);
        assert_eq!(sample.format.bits_per_sample, 8);
        assert_eq!(sample.pcm_data, vec![128, 130, 126, 128]);

        // Reject missing header, truncated data, and non-PCM tag.
        assert!(parse_wav_pcm(b"NOT_A_WAV").is_err());
        assert!(parse_wav_pcm(&wav[..wav.len() - 2]).is_err());
        let mut adpcm = wav.clone();
        adpcm[20] = 2; // MS-ADPCM
        assert!(parse_wav_pcm(&adpcm).is_err());

        // Verify odd-sized auxiliary chunk (`JUNK` = 5 bytes + 1 pad byte) before `data`.
        let pcm = [10u8, 20, 30, 40];
        let mut padded = Vec::new();
        padded.extend_from_slice(b"RIFF");
        padded.extend_from_slice(&0u32.to_le_bytes()); // patched below
        padded.extend_from_slice(b"WAVE");
        padded.extend_from_slice(b"fmt ");
        padded.extend_from_slice(&16u32.to_le_bytes());
        padded.extend_from_slice(&1u16.to_le_bytes());
        padded.extend_from_slice(&1u16.to_le_bytes());
        padded.extend_from_slice(&11_025u32.to_le_bytes());
        padded.extend_from_slice(&11_025u32.to_le_bytes());
        padded.extend_from_slice(&1u16.to_le_bytes());
        padded.extend_from_slice(&8u16.to_le_bytes());
        padded.extend_from_slice(b"JUNK");
        padded.extend_from_slice(&5u32.to_le_bytes());
        padded.extend_from_slice(b"abcde");
        padded.push(0); // RIFF even-byte alignment pad
        padded.extend_from_slice(b"data");
        padded.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        padded.extend_from_slice(&pcm);
        let riff_len = (padded.len() - 8) as u32;
        padded[4..8].copy_from_slice(&riff_len.to_le_bytes());
        let parsed = parse_wav_pcm(&padded).expect("odd JUNK chunk must align to data");
        assert_eq!(parsed.pcm_data, pcm);
    }

    #[test]
    fn sound_bank_loads_synthetic_res_and_retail_common_res() {
        // Synthetic binary .res with 1 embedded WAV and 1 SOUNDS alias.
        let wav = build_test_wav(1, 22_050, 16, &[0, 0, 10, 0, 20, 0, 30, 0]);
        let mut res_bytes = Vec::new();
        res_bytes.extend_from_slice(b"SOUNDFILES 1\0snd\\idle.wav\0");
        res_bytes.extend_from_slice(&(wav.len() as i32).to_le_bytes());
        res_bytes.extend_from_slice(&wav);
        res_bytes.extend_from_slice(b"SOUNDS 1\0idleSound 1\0");

        let vfs = openkor_vfs::MemoryVfs::new();
        vfs.create_dir_all("COMMON").unwrap();
        vfs.write("COMMON/TEST.RES", &res_bytes).unwrap();
        let bank = SoundBank::load_from_res_vfs(&vfs, "COMMON/TEST.RES").unwrap();
        assert_eq!(bank.sample_count(), 1);
        assert_eq!(bank.alias_count(), 1);
        assert!(bank.get("IDLESOUND").is_some());
        assert!(bank.get("idle").is_some());

        // Retail COMMON/COMMON.RES check when local game data is present.
        let game_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("game");
        if game_dir.join("COMMON").join("COMMON.RES").is_file() {
            let host_fs = openkor_vfs::HostFs::with_root(&game_dir);
            let retail = SoundBank::load_from_res_vfs(&host_fs, "COMMON/COMMON.RES").unwrap();
            assert!(retail.sample_count() >= 100);
            for alias in [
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
                "windSound",
                "rainSound",
                "thunderSound",
                "blowgazstation0Sound",
                "blowgazstation1Sound",
                "blowgazstation2Sound",
                "blowgazstation3Sound",
                "blowkapot3Sound",
            ] {
                assert!(
                    retail.get(alias).is_some(),
                    "expected retail COMMON.RES alias '{alias}' to decode"
                );
            }
        }
    }
}
