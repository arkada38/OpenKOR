//! Deterministic `.rec` input-event stream parser, formatter, and step-driven
//! [`ReplaySession`] state machine backing `src/engine/oracle.cpp`.

use std::fmt::Write as _;

use openkor_vfs::Vfs;

use crate::{OracleError, format_compact_f64, read_vfs_bounded};

/// Maximum `.rec` file size accepted by parser / VFS loader (`64 MiB`).
pub const MAX_REC_BYTES: usize = 64 * 1024 * 1024;

/// Single recorded input event matching C++ `InputEvent { short msg, x, y, key }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RecEvent {
    pub msg: i16,
    pub x: i16,
    pub y: i16,
    pub key: i16,
}

/// One recorded frame (`F <frame_index> <time_ms>`) and its injected events.
#[derive(Debug, Clone, PartialEq)]
pub struct RecFrame {
    pub frame_index: i64,
    pub time_ms: f64,
    pub events: Vec<RecEvent>,
}

/// Formats one `.rec` frame header line (`F <idx> <ms>\n`).
#[must_use]
pub fn format_rec_frame(frame_index: i64, time_ms: f64) -> String {
    let mut s = String::with_capacity(32);
    let _ = writeln!(s, "F {frame_index} {}", format_compact_f64(time_ms));
    s
}

/// Formats one `.rec` input event line (`E <msg> <x> <y> <key>\n`).
#[must_use]
pub fn format_rec_event(ev: RecEvent) -> String {
    let mut s = String::with_capacity(32);
    let _ = writeln!(s, "E {} {} {} {}", ev.msg, ev.x, ev.y, ev.key);
    s
}

/// Parses a `.rec` input recording into [`RecFrame`] records.
///
/// Blank lines and `#`-comment lines are ignored. Rejects non-finite timestamps,
/// events appearing before the first `F` line, and malformed lines.
pub fn parse_rec(text: &str) -> Result<Vec<RecFrame>, OracleError> {
    if text.len() > MAX_REC_BYTES {
        return Err(OracleError::TooLarge {
            actual: text.len(),
            limit: MAX_REC_BYTES,
        });
    }

    let mut frames: Vec<RecFrame> = Vec::new();
    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = u32::try_from(idx + 1).unwrap_or(u32::MAX);
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let Some(tag) = parts.next() else {
            continue;
        };
        match tag {
            "F" => {
                let (Some(fidx_s), Some(tms_s), None) = (parts.next(), parts.next(), parts.next())
                else {
                    return Err(OracleError::Parse {
                        line: line_no,
                        message: "malformed F line: expected 'F <frame> <time_ms>'".into(),
                    });
                };
                let frame_index = fidx_s.parse::<i64>().map_err(|_| OracleError::Parse {
                    line: line_no,
                    message: format!("invalid frame index '{fidx_s}'"),
                })?;
                let time_ms = tms_s.parse::<f64>().map_err(|_| OracleError::Parse {
                    line: line_no,
                    message: format!("invalid frame timestamp '{tms_s}'"),
                })?;
                if !time_ms.is_finite() {
                    return Err(OracleError::Parse {
                        line: line_no,
                        message: "non-finite frame timestamp in .rec".into(),
                    });
                }
                frames.push(RecFrame {
                    frame_index,
                    time_ms,
                    events: Vec::new(),
                });
            }
            "E" => {
                let Some(cur) = frames.last_mut() else {
                    return Err(OracleError::Parse {
                        line: line_no,
                        message: "event line 'E' before first frame 'F'".into(),
                    });
                };
                let (Some(m_s), Some(x_s), Some(y_s), Some(k_s), None) = (
                    parts.next(),
                    parts.next(),
                    parts.next(),
                    parts.next(),
                    parts.next(),
                ) else {
                    return Err(OracleError::Parse {
                        line: line_no,
                        message: "malformed E line: expected 'E <msg> <x> <y> <key>'".into(),
                    });
                };
                let parse_i16 = |tok: &str| -> Result<i16, OracleError> {
                    tok.parse::<i32>()
                        .map(|v| v as i16)
                        .map_err(|_| OracleError::Parse {
                            line: line_no,
                            message: format!("invalid event integer '{tok}'"),
                        })
                };
                cur.events.push(RecEvent {
                    msg: parse_i16(m_s)?,
                    x: parse_i16(x_s)?,
                    y: parse_i16(y_s)?,
                    key: parse_i16(k_s)?,
                });
            }
            other => {
                return Err(OracleError::Parse {
                    line: line_no,
                    message: format!("unknown .rec tag '{other}'"),
                });
            }
        }
    }
    Ok(frames)
}

/// Loads and parses a `.rec` recording from [`Vfs`] enforcing [`MAX_REC_BYTES`].
pub fn load_rec_from_vfs(vfs: &dyn Vfs, path: &str) -> Result<Vec<RecFrame>, OracleError> {
    let bytes = read_vfs_bounded(vfs, path, MAX_REC_BYTES)?;
    let text = String::from_utf8(bytes).map_err(|_| OracleError::Parse {
        line: 1,
        message: "rec file is not valid UTF-8".into(),
    })?;
    parse_rec(&text)
}

/// Step-driven deterministic replay cursor for `.rec` recordings.
#[derive(Debug, Clone)]
pub struct ReplaySession {
    frames: Vec<RecFrame>,
    cursor: usize,
    current_time_ms: f64,
    sub_ms: f64,
}

impl ReplaySession {
    #[must_use]
    pub fn from_frames(frames: Vec<RecFrame>) -> Self {
        Self {
            frames,
            cursor: 0,
            current_time_ms: 0.0,
            sub_ms: 0.0,
        }
    }

    pub fn from_rec_text(text: &str) -> Result<Self, OracleError> {
        Ok(Self::from_frames(parse_rec(text)?))
    }

    pub fn load_from_vfs(vfs: &dyn Vfs, path: &str) -> Result<Self, OracleError> {
        Ok(Self::from_frames(load_rec_from_vfs(vfs, path)?))
    }

    #[must_use]
    pub fn frames(&self) -> &[RecFrame] {
        &self.frames
    }

    #[must_use]
    pub fn cursor(&self) -> usize {
        self.cursor
    }

    /// Advances to the next recorded frame, resetting `sub_ms` to `0.0` and
    /// returning its recorded events (or `None` when EOF is reached).
    pub fn begin_frame(&mut self) -> Option<&[RecEvent]> {
        let idx = self.cursor;
        if idx >= self.frames.len() {
            return None;
        }
        self.cursor += 1;
        self.current_time_ms = self.frames[idx].time_ms;
        self.sub_ms = 0.0;
        Some(&self.frames[idx].events)
    }

    /// Returns the active frame's base timestamp in milliseconds without
    /// mutating the sub-millisecond tie-breaker.
    #[must_use]
    pub fn current_time_ms(&self) -> f64 {
        self.current_time_ms
    }

    /// Returns the deterministic virtual timestamp for the current frame,
    /// advancing the monotonic sub-millisecond tie-breaker by `+0.001` ms per query.
    pub fn override_time(&mut self) -> f64 {
        let t = self.current_time_ms + self.sub_ms;
        self.sub_ms += 0.001;
        t
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use openkor_vfs::MemoryVfs;

    #[test]
    fn synthetic_rec_fixtures_parse_and_step_cleanly() {
        let vfs = MemoryVfs::new();
        vfs.create_dir_all("oracle").unwrap();
        let mut rec = String::new();
        for f in 0..12i64 {
            rec.push_str(&format_rec_frame(f, 1000.0 + f as f64 * 16.6667));
            if f == 0 {
                rec.push_str(&format_rec_event(RecEvent {
                    msg: 512,
                    x: 320,
                    y: 240,
                    key: 0,
                }));
            }
        }
        vfs.write("oracle/synthetic.rec", rec.as_bytes()).unwrap();

        let mut session = ReplaySession::load_from_vfs(&vfs, "oracle/synthetic.rec").unwrap();
        assert_eq!(session.frames().len(), 12);
        let mut count = 0usize;
        while session.begin_frame().is_some() {
            let t0 = session.override_time();
            let t1 = session.override_time();
            assert!(t1 > t0 && (t1 - t0 - 0.001).abs() < 1e-9);
            count += 1;
        }
        assert_eq!(count, 12);
        assert!(session.begin_frame().is_none());
    }

    #[test]
    fn rec_roundtrip_and_malformed_rejection() {
        let mut buf = String::new();
        buf.push_str(&format_rec_frame(0, 100.5));
        buf.push_str(&format_rec_event(RecEvent {
            msg: 0x0100,
            x: 10,
            y: -20,
            key: 13,
        }));
        buf.push_str(&format_rec_frame(1, 116.75));
        let mut session = ReplaySession::from_rec_text(&buf).unwrap();
        let evs0 = session.begin_frame().unwrap();
        assert_eq!(evs0.len(), 1);
        assert_eq!(evs0[0].msg, 0x0100);
        assert_eq!(evs0[0].y, -20);
        assert_eq!(session.current_time_ms(), 100.5);
        assert_eq!(session.current_time_ms(), 100.5);
        assert_eq!(session.override_time(), 100.5);
        assert_eq!(session.current_time_ms(), 100.5);
        assert!((session.override_time() - 100.501).abs() < 1e-12);
        let evs1 = session.begin_frame().unwrap();
        assert!(evs1.is_empty());
        assert_eq!(session.override_time(), 116.75);
        assert!(session.begin_frame().is_none());

        // Malformed inputs rejected cleanly
        assert!(parse_rec("E 1 2 3 4\n").is_err());
        assert!(parse_rec("F 0 NaN\n").is_err());
        assert!(parse_rec("F 0 inf\n").is_err());
        assert!(parse_rec("F 0\n").is_err());
        assert!(parse_rec("X 1 2\n").is_err());
    }
}
