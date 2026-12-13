//! Pure-Rust retail video container and codec decoders (`RIFF AVI 1.0`, Cinepak `cvid`, Indeo 5 `IV50`).

pub mod avi;
pub mod cinepak;
pub mod indeo5;

use std::fmt;

use openkor_vfs::VfsError;

/// Typed errors returned by AVI demuxing and video frame decoding.
#[derive(Debug)]
pub enum VideoError {
    Io(std::io::Error),
    Vfs(VfsError),
    InvalidFormat(String),
    TruncatedStream(&'static str),
    UnsupportedCodec([u8; 4]),
    UnsupportedFeature(&'static str),
    DecodeError(String),
}

impl fmt::Display for VideoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "video I/O error: {err}"),
            Self::Vfs(err) => write!(f, "video VFS error: {err}"),
            Self::InvalidFormat(msg) => write!(f, "invalid video format: {msg}"),
            Self::TruncatedStream(ctx) => write!(f, "truncated video stream: {ctx}"),
            Self::UnsupportedCodec(fcc) => write!(
                f,
                "unsupported video codec FourCC: {:?}",
                std::str::from_utf8(fcc).unwrap_or("????")
            ),
            Self::UnsupportedFeature(feat) => write!(f, "unsupported video feature: {feat}"),
            Self::DecodeError(msg) => write!(f, "video decode error: {msg}"),
        }
    }
}

impl std::error::Error for VideoError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Vfs(err) => Some(err),
            _ => None,
        }
    }
}

impl From<std::io::Error> for VideoError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<VfsError> for VideoError {
    fn from(err: VfsError) -> Self {
        Self::Vfs(err)
    }
}

/// Retail video codecs supported by `openkor-formats`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VideoCodec {
    /// Cinepak (`cvid`).
    Cinepak,
    /// Intel Indeo Video Interactive 5 (`IV50`).
    Indeo5,
}

impl VideoCodec {
    /// Identifies a supported codec from an AVI `strh`/`BITMAPINFOHEADER` FourCC.
    #[must_use]
    pub fn from_fourcc(fourcc: [u8; 4]) -> Option<Self> {
        if fourcc.eq_ignore_ascii_case(b"cvid") {
            Some(Self::Cinepak)
        } else if fourcc.eq_ignore_ascii_case(b"iv50") {
            Some(Self::Indeo5)
        } else {
            None
        }
    }
}

/// Stateful pure-Rust video frame decoder outputting tightly packed `RGBA8` frames.
pub trait VideoDecoder: Send {
    fn width(&self) -> u32;
    fn height(&self) -> u32;
    fn decode_frame(&mut self, packet: &[u8]) -> Result<&[u8], VideoError>;
    fn current_rgba(&self) -> &[u8];
}

/// Instantiates a decoder for the requested retail codec and frame dimensions.
pub fn create_decoder(
    codec: VideoCodec,
    width: u32,
    height: u32,
) -> Result<Box<dyn VideoDecoder>, VideoError> {
    match codec {
        VideoCodec::Cinepak => Ok(Box::new(cinepak::CinepakDecoder::new(width, height)?)),
        VideoCodec::Indeo5 => Ok(Box::new(indeo5::Indeo5Decoder::new(width, height)?)),
    }
}
