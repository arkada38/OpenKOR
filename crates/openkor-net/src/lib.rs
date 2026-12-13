#![forbid(unsafe_code)]
//! Pure-Rust, King of the Road: Enhanced wire-compatible networking crate.
//!
//! Deviation DEV-030: replaces legacy 32-bit DirectPlay 4A (`dplayx.dll`) with a
//! cross-platform `#![forbid(unsafe_code)]` ENet 1.3.18 UDP transport, star relay,
//! LAN discovery, retail `InetMessage` packet framing, typed wire records (`900..=999`),
//! and lobby session state machine.

pub mod enet;
pub mod inet_message;
pub mod records;
pub mod session;
pub mod transport;
