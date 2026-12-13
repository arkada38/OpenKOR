//! Pure-Rust Intel Indeo Video Interactive 5 (`IV50`) video decoder.

mod bitstream;
mod decode;
mod dsp;
mod huffman;
mod tables;

pub use decode::Indeo5Decoder;
