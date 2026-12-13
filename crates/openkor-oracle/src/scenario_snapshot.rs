//! Deterministic pure-Rust scenario telemetry snapshot codec and comparator.
//!
//! Emits `BTreeMap`-ordered canonical `SNAPSHOT <tag> ... END_SNAPSHOT` blocks
//! so scenario checkpoints can be diffed deterministically across architectures
//! (ARM64 vs x64, Windows vs Linux) and against reference snapshots.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};

use crate::{OracleError, format_compact_f32, format_compact_f64};

/// Scalar value stored in a canonical scenario telemetry snapshot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SnapshotValue {
    Int(i64),
    Float(f64),
}

impl fmt::Display for SnapshotValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Int(v) => write!(f, "{v}"),
            Self::Float(v) => write!(f, "{}", format_compact_f64(v)),
        }
    }
}

/// Named gameplay telemetry checkpoint captured by `snapshot <tag>`.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ScenarioSnapshot {
    pub tag: String,
    pub pos: [f32; 3],
    pub vel: [f32; 3],
    pub speed_kmh: f32,
    pub has_trailer: bool,
    pub trailer_dist: f32,
    pub fuel: f32,
    pub wear: f32,
    pub puncture_mask: u32,
    pub in_water: bool,
    pub water_depth: f32,
    pub money: f64,
    pub has_cargo: bool,
    pub hired_drivers: i32,
    pub wanted: bool,
    pub hour: f32,
    pub weather_level: f32,
    pub weather_zone: i32,
    pub camera_mode: i32,
    pub veh_count: i32,
    pub tracked_count: i32,
}

/// Tolerance thresholds used when comparing two [`ScenarioSnapshot`] sequences.
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotTolerances {
    pub pos: f64,
    pub vel: f64,
    pub speed_kmh: f64,
    pub trailer_dist: f64,
    pub fuel: f64,
    pub wear: f64,
    pub water_depth: f64,
    pub money: f64,
    pub hour: f64,
    pub weather_level: f64,
    pub veh_count: i64,
}

impl Default for SnapshotTolerances {
    fn default() -> Self {
        Self {
            pos: 2.0,
            vel: 1.5,
            speed_kmh: 3.0,
            trailer_dist: 1.0,
            fuel: 0.05,
            wear: 0.05,
            water_depth: 0.5,
            money: 1.0,
            hour: 0.1,
            weather_level: 1.0,
            veh_count: 0,
        }
    }
}

/// Single deterministic field or structure mismatch between two snapshot streams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotDiff {
    pub tag: String,
    pub field: String,
    pub expected: String,
    pub actual: String,
}

impl fmt::Display for SnapshotDiff {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "snapshot '{}' field '{}': expected {}, actual {}",
            self.tag, self.field, self.expected, self.actual
        )
    }
}

fn validate_tag(tag: &str) -> Result<(), OracleError> {
    if tag.is_empty()
        || tag
            .bytes()
            .any(|b| b.is_ascii_whitespace() || b.is_ascii_control())
    {
        return Err(OracleError::Parse {
            line: 0,
            message: format!("invalid snapshot tag '{tag}'"),
        });
    }
    Ok(())
}

impl ScenarioSnapshot {
    /// Validates that the tag is non-empty/whitespace-free and all numeric fields are finite.
    pub fn validate(&self) -> Result<(), OracleError> {
        validate_tag(&self.tag)?;
        let floats: &[(&str, f64)] = &[
            ("pos_x", f64::from(self.pos[0])),
            ("pos_y", f64::from(self.pos[1])),
            ("pos_z", f64::from(self.pos[2])),
            ("vel_x", f64::from(self.vel[0])),
            ("vel_y", f64::from(self.vel[1])),
            ("vel_z", f64::from(self.vel[2])),
            ("speed_kmh", f64::from(self.speed_kmh)),
            ("trailer_dist", f64::from(self.trailer_dist)),
            ("fuel", f64::from(self.fuel)),
            ("wear", f64::from(self.wear)),
            ("water_depth", f64::from(self.water_depth)),
            ("money", self.money),
            ("hour", f64::from(self.hour)),
            ("weather_level", f64::from(self.weather_level)),
        ];
        for &(name, val) in floats {
            if !val.is_finite() {
                return Err(OracleError::Parse {
                    line: 0,
                    message: format!("non-finite float in snapshot '{}' field '{name}'", self.tag),
                });
            }
        }
        Ok(())
    }

    /// Returns all telemetry fields in deterministic `BTreeMap` key order.
    #[must_use]
    pub fn to_fields(&self) -> BTreeMap<&'static str, SnapshotValue> {
        let mut m = BTreeMap::new();
        m.insert(
            "camera_mode",
            SnapshotValue::Int(i64::from(self.camera_mode)),
        );
        m.insert("fuel", SnapshotValue::Float(f64::from(self.fuel)));
        m.insert("has_cargo", SnapshotValue::Int(i64::from(self.has_cargo)));
        m.insert(
            "has_trailer",
            SnapshotValue::Int(i64::from(self.has_trailer)),
        );
        m.insert(
            "hired_drivers",
            SnapshotValue::Int(i64::from(self.hired_drivers)),
        );
        m.insert("hour", SnapshotValue::Float(f64::from(self.hour)));
        m.insert("in_water", SnapshotValue::Int(i64::from(self.in_water)));
        m.insert("money", SnapshotValue::Float(self.money));
        m.insert("pos_x", SnapshotValue::Float(f64::from(self.pos[0])));
        m.insert("pos_y", SnapshotValue::Float(f64::from(self.pos[1])));
        m.insert("pos_z", SnapshotValue::Float(f64::from(self.pos[2])));
        m.insert(
            "puncture_mask",
            SnapshotValue::Int(i64::from(self.puncture_mask)),
        );
        m.insert("speed_kmh", SnapshotValue::Float(f64::from(self.speed_kmh)));
        m.insert(
            "tracked_count",
            SnapshotValue::Int(i64::from(self.tracked_count)),
        );
        m.insert(
            "trailer_dist",
            SnapshotValue::Float(f64::from(self.trailer_dist)),
        );
        m.insert("veh_count", SnapshotValue::Int(i64::from(self.veh_count)));
        m.insert("vel_x", SnapshotValue::Float(f64::from(self.vel[0])));
        m.insert("vel_y", SnapshotValue::Float(f64::from(self.vel[1])));
        m.insert("vel_z", SnapshotValue::Float(f64::from(self.vel[2])));
        m.insert("wanted", SnapshotValue::Int(i64::from(self.wanted)));
        m.insert(
            "water_depth",
            SnapshotValue::Float(f64::from(self.water_depth)),
        );
        m.insert("wear", SnapshotValue::Float(f64::from(self.wear)));
        m.insert(
            "weather_level",
            SnapshotValue::Float(f64::from(self.weather_level)),
        );
        m.insert(
            "weather_zone",
            SnapshotValue::Int(i64::from(self.weather_zone)),
        );
        m
    }

    /// Formats this snapshot as one canonical `SNAPSHOT <tag> ... END_SNAPSHOT\n` block.
    pub fn format_text(&self) -> Result<String, OracleError> {
        self.validate()?;
        let mut out = String::with_capacity(512);
        let _ = writeln!(out, "SNAPSHOT {}", self.tag);
        for (key, val) in self.to_fields() {
            match val {
                SnapshotValue::Int(v) => {
                    let _ = writeln!(out, "i {key} {v}");
                }
                SnapshotValue::Float(v) => {
                    let formatted = if key == "money" {
                        format_compact_f64(v)
                    } else {
                        format_compact_f32(v as f32)
                    };
                    let _ = writeln!(out, "f {key} {formatted}");
                }
            }
        }
        out.push_str("END_SNAPSHOT\n");
        Ok(out)
    }
}

/// Formats a sequence of [`ScenarioSnapshot`] records into canonical text.
pub fn format_snapshots(snaps: &[ScenarioSnapshot]) -> Result<String, OracleError> {
    let mut out = String::new();
    for s in snaps {
        out.push_str(&s.format_text()?);
    }
    Ok(out)
}

fn parse_req_f32(
    fields: &BTreeMap<String, SnapshotValue>,
    key: &str,
    line: u32,
) -> Result<f32, OracleError> {
    match fields.get(key) {
        Some(SnapshotValue::Float(v)) if v.is_finite() => Ok(*v as f32),
        Some(_) => Err(OracleError::Parse {
            line,
            message: format!("field '{key}' is not a finite float"),
        }),
        None => Err(OracleError::Parse {
            line,
            message: format!("missing required snapshot field '{key}'"),
        }),
    }
}

fn parse_req_f64(
    fields: &BTreeMap<String, SnapshotValue>,
    key: &str,
    line: u32,
) -> Result<f64, OracleError> {
    match fields.get(key) {
        Some(SnapshotValue::Float(v)) if v.is_finite() => Ok(*v),
        Some(_) => Err(OracleError::Parse {
            line,
            message: format!("field '{key}' is not a finite float"),
        }),
        None => Err(OracleError::Parse {
            line,
            message: format!("missing required snapshot field '{key}'"),
        }),
    }
}

fn parse_req_i64(
    fields: &BTreeMap<String, SnapshotValue>,
    key: &str,
    line: u32,
) -> Result<i64, OracleError> {
    match fields.get(key) {
        Some(SnapshotValue::Int(v)) => Ok(*v),
        Some(_) => Err(OracleError::Parse {
            line,
            message: format!("field '{key}' is not an integer"),
        }),
        None => Err(OracleError::Parse {
            line,
            message: format!("missing required snapshot field '{key}'"),
        }),
    }
}

/// Parses one or more `SNAPSHOT <tag> ... END_SNAPSHOT` blocks.
pub fn parse_snapshots(text: &str) -> Result<Vec<ScenarioSnapshot>, OracleError> {
    let mut out = Vec::new();
    let mut cur_tag: Option<(String, u32)> = None;
    let mut cur_fields: BTreeMap<String, SnapshotValue> = BTreeMap::new();

    for (idx, raw_line) in text.lines().enumerate() {
        let line_num = u32::try_from(idx + 1).unwrap_or(u32::MAX);
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("SNAPSHOT ") {
            if cur_tag.is_some() {
                return Err(OracleError::Parse {
                    line: line_num,
                    message: "nested SNAPSHOT before END_SNAPSHOT".into(),
                });
            }
            let tag = rest.trim();
            validate_tag(tag).map_err(|e| match e {
                OracleError::Parse { message, .. } => OracleError::Parse {
                    line: line_num,
                    message,
                },
                other => other,
            })?;
            cur_tag = Some((tag.to_string(), line_num));
            cur_fields.clear();
            continue;
        }
        if line == "END_SNAPSHOT" {
            let Some((tag, start_line)) = cur_tag.take() else {
                return Err(OracleError::Parse {
                    line: line_num,
                    message: "END_SNAPSHOT without matching SNAPSHOT".into(),
                });
            };
            let snap = ScenarioSnapshot {
                tag,
                pos: [
                    parse_req_f32(&cur_fields, "pos_x", start_line)?,
                    parse_req_f32(&cur_fields, "pos_y", start_line)?,
                    parse_req_f32(&cur_fields, "pos_z", start_line)?,
                ],
                vel: [
                    parse_req_f32(&cur_fields, "vel_x", start_line)?,
                    parse_req_f32(&cur_fields, "vel_y", start_line)?,
                    parse_req_f32(&cur_fields, "vel_z", start_line)?,
                ],
                speed_kmh: parse_req_f32(&cur_fields, "speed_kmh", start_line)?,
                has_trailer: parse_req_i64(&cur_fields, "has_trailer", start_line)? != 0,
                trailer_dist: parse_req_f32(&cur_fields, "trailer_dist", start_line)?,
                fuel: parse_req_f32(&cur_fields, "fuel", start_line)?,
                wear: parse_req_f32(&cur_fields, "wear", start_line)?,
                puncture_mask: u32::try_from(parse_req_i64(
                    &cur_fields,
                    "puncture_mask",
                    start_line,
                )?)
                .map_err(|_| OracleError::Parse {
                    line: start_line,
                    message: "puncture_mask out of u32 range".into(),
                })?,
                in_water: parse_req_i64(&cur_fields, "in_water", start_line)? != 0,
                water_depth: parse_req_f32(&cur_fields, "water_depth", start_line)?,
                money: parse_req_f64(&cur_fields, "money", start_line)?,
                has_cargo: parse_req_i64(&cur_fields, "has_cargo", start_line)? != 0,
                hired_drivers: i32::try_from(parse_req_i64(
                    &cur_fields,
                    "hired_drivers",
                    start_line,
                )?)
                .map_err(|_| OracleError::Parse {
                    line: start_line,
                    message: "hired_drivers out of i32 range".into(),
                })?,
                wanted: parse_req_i64(&cur_fields, "wanted", start_line)? != 0,
                hour: parse_req_f32(&cur_fields, "hour", start_line)?,
                weather_level: parse_req_f32(&cur_fields, "weather_level", start_line)?,
                weather_zone: i32::try_from(parse_req_i64(
                    &cur_fields,
                    "weather_zone",
                    start_line,
                )?)
                .map_err(|_| OracleError::Parse {
                    line: start_line,
                    message: "weather_zone out of i32 range".into(),
                })?,
                camera_mode: i32::try_from(parse_req_i64(&cur_fields, "camera_mode", start_line)?)
                    .map_err(|_| OracleError::Parse {
                        line: start_line,
                        message: "camera_mode out of i32 range".into(),
                    })?,
                veh_count: i32::try_from(parse_req_i64(&cur_fields, "veh_count", start_line)?)
                    .map_err(|_| OracleError::Parse {
                        line: start_line,
                        message: "veh_count out of i32 range".into(),
                    })?,
                tracked_count: i32::try_from(parse_req_i64(
                    &cur_fields,
                    "tracked_count",
                    start_line,
                )?)
                .map_err(|_| OracleError::Parse {
                    line: start_line,
                    message: "tracked_count out of i32 range".into(),
                })?,
            };
            snap.validate()?;
            out.push(snap);
            cur_fields.clear();
            continue;
        }

        if cur_tag.is_none() {
            return Err(OracleError::Parse {
                line: line_num,
                message: format!("unexpected line outside SNAPSHOT block: '{line}'"),
            });
        }

        let mut parts = line.split_whitespace();
        let (Some(kind), Some(key), Some(val), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            return Err(OracleError::Parse {
                line: line_num,
                message: format!("malformed snapshot field line: '{line}'"),
            });
        };
        let parsed = match kind {
            "i" => {
                let v = val.parse::<i64>().map_err(|_| OracleError::Parse {
                    line: line_num,
                    message: format!("invalid integer value '{val}' for '{key}'"),
                })?;
                SnapshotValue::Int(v)
            }
            "f" => {
                let v = val.parse::<f64>().map_err(|_| OracleError::Parse {
                    line: line_num,
                    message: format!("invalid float value '{val}' for '{key}'"),
                })?;
                if !v.is_finite() {
                    return Err(OracleError::Parse {
                        line: line_num,
                        message: format!("non-finite float '{val}' for '{key}'"),
                    });
                }
                SnapshotValue::Float(v)
            }
            _ => {
                return Err(OracleError::Parse {
                    line: line_num,
                    message: format!("unknown snapshot field type '{kind}'"),
                });
            }
        };
        cur_fields.insert(key.to_string(), parsed);
    }

    if let Some((tag, start_line)) = cur_tag {
        return Err(OracleError::Parse {
            line: start_line,
            message: format!("unclosed SNAPSHOT '{tag}' (missing END_SNAPSHOT)"),
        });
    }
    Ok(out)
}

fn float_tol_for_field(field: &str, tol: &SnapshotTolerances) -> f64 {
    match field {
        "pos_x" | "pos_y" | "pos_z" => tol.pos,
        "vel_x" | "vel_y" | "vel_z" => tol.vel,
        "speed_kmh" => tol.speed_kmh,
        "trailer_dist" => tol.trailer_dist,
        "fuel" => tol.fuel,
        "wear" => tol.wear,
        "water_depth" => tol.water_depth,
        "money" => tol.money,
        "hour" => tol.hour,
        "weather_level" => tol.weather_level,
        _ => 0.0,
    }
}

/// Compares two [`ScenarioSnapshot`] sequences in deterministic sequence order,
/// matching `tools/run_oracle.py::compare_scenario_snapshots` (so repeated tags are never dropped).
#[must_use]
pub fn compare_snapshots(
    expected: &[ScenarioSnapshot],
    actual: &[ScenarioSnapshot],
    tol: &SnapshotTolerances,
) -> Vec<SnapshotDiff> {
    let mut diffs = Vec::new();
    let max_len = expected.len().max(actual.len());
    for idx in 0..max_len {
        let (Some(exp), Some(act)) = (expected.get(idx), actual.get(idx)) else {
            if let Some(exp) = expected.get(idx) {
                diffs.push(SnapshotDiff {
                    tag: exp.tag.clone(),
                    field: "<snapshot>".to_string(),
                    expected: "present".to_string(),
                    actual: "missing".to_string(),
                });
            } else if let Some(act) = actual.get(idx) {
                diffs.push(SnapshotDiff {
                    tag: act.tag.clone(),
                    field: "<snapshot>".to_string(),
                    expected: "absent".to_string(),
                    actual: "unexpected".to_string(),
                });
            }
            continue;
        };

        if exp.tag != act.tag {
            diffs.push(SnapshotDiff {
                tag: format!("#{idx}"),
                field: "<tag>".to_string(),
                expected: exp.tag.clone(),
                actual: act.tag.clone(),
            });
            continue;
        }

        let exp_fields = exp.to_fields();
        let act_fields = act.to_fields();
        for (key, exp_val) in exp_fields {
            let Some(&act_val) = act_fields.get(key) else {
                continue;
            };
            match (exp_val, act_val) {
                (SnapshotValue::Int(e), SnapshotValue::Int(a)) => {
                    let max_delta = if key == "veh_count" { tol.veh_count } else { 0 };
                    if (e - a).abs() > max_delta {
                        diffs.push(SnapshotDiff {
                            tag: exp.tag.clone(),
                            field: key.to_string(),
                            expected: e.to_string(),
                            actual: a.to_string(),
                        });
                    }
                }
                (SnapshotValue::Float(e), SnapshotValue::Float(a)) => {
                    let t = float_tol_for_field(key, tol);
                    if !e.is_finite() || !a.is_finite() || (e - a).abs() > t {
                        diffs.push(SnapshotDiff {
                            tag: exp.tag.clone(),
                            field: key.to_string(),
                            expected: format_compact_f64(e),
                            actual: format_compact_f64(a),
                        });
                    }
                }
                _ => {
                    diffs.push(SnapshotDiff {
                        tag: exp.tag.clone(),
                        field: key.to_string(),
                        expected: exp_val.to_string(),
                        actual: act_val.to_string(),
                    });
                }
            }
        }
    }

    diffs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_snapshot(tag: &str) -> ScenarioSnapshot {
        ScenarioSnapshot {
            tag: tag.to_string(),
            pos: [-2922.1, -3051.7, -1.5],
            vel: [12.5, -0.25, 0.1],
            speed_kmh: 45.0,
            has_trailer: true,
            trailer_dist: 8.75,
            fuel: 0.85,
            wear: 0.125,
            puncture_mask: 0b0101,
            in_water: true,
            water_depth: 0.65,
            money: 123456.5,
            has_cargo: true,
            hired_drivers: 2,
            wanted: false,
            hour: 19.5,
            weather_level: 85.0,
            weather_zone: 3,
            camera_mode: 1,
            veh_count: 14,
            tracked_count: 0,
        }
    }

    #[test]
    fn snapshot_round_trip_and_deterministic_ordering() {
        let s1 = sample_snapshot("ford_mid");
        let s2 = ScenarioSnapshot {
            tag: "post_cleanup".to_string(),
            has_trailer: false,
            in_water: false,
            puncture_mask: 0,
            ..sample_snapshot("post_cleanup")
        };

        let text = format_snapshots(&[s1.clone(), s2.clone()]).expect("format must succeed");
        // Verify deterministic alphabetical ordering inside block
        let cam_idx = text.find("i camera_mode").unwrap();
        let fuel_idx = text.find("f fuel").unwrap();
        let wz_idx = text.find("i weather_zone").unwrap();
        assert!(cam_idx < fuel_idx && fuel_idx < wz_idx);

        let parsed = parse_snapshots(&text).expect("parse must succeed");
        assert_eq!(parsed, vec![s1, s2]);
    }

    #[test]
    fn snapshot_comparison_tolerances_and_mismatch_diagnostics() {
        let base = vec![sample_snapshot("cp1")];
        let mut within_tol = base.clone();
        within_tol[0].pos[0] += 1.5; // <= 2.0
        within_tol[0].speed_kmh -= 2.5; // <= 3.0
        assert!(compare_snapshots(&base, &within_tol, &SnapshotTolerances::default()).is_empty());

        let mut broken = base.clone();
        broken[0].pos[1] += 5.0; // > 2.0
        broken[0].puncture_mask = 0; // exact mismatch
        broken[0].has_cargo = false; // exact mismatch
        let diffs = compare_snapshots(&base, &broken, &SnapshotTolerances::default());
        assert_eq!(diffs.len(), 3);
        assert_eq!(diffs[0].tag, "cp1");
        assert_eq!(diffs[0].field, "has_cargo");
        assert_eq!(diffs[1].field, "pos_y");
        assert_eq!(diffs[2].field, "puncture_mask");

        // Missing & extra tags reported deterministically
        let missing = compare_snapshots(&base, &[], &SnapshotTolerances::default());
        assert_eq!(missing.len(), 1);
        assert_eq!(missing[0].field, "<snapshot>");
        assert_eq!(missing[0].actual, "missing");

        // Repeated/duplicate tags are both compared (earlier checkpoint regressions are not hidden)
        let dup_exp = vec![sample_snapshot("dup"), sample_snapshot("dup")];
        let mut dup_act = dup_exp.clone();
        dup_act[0].pos[0] += 10.0;
        let dup_diffs = compare_snapshots(&dup_exp, &dup_act, &SnapshotTolerances::default());
        assert_eq!(dup_diffs.len(), 1);
        assert_eq!(dup_diffs[0].tag, "dup");
        assert_eq!(dup_diffs[0].field, "pos_x");
    }

    #[test]
    fn snapshot_rejects_nan_inf_and_malformed_text() {
        let mut nan_snap = sample_snapshot("bad_nan");
        nan_snap.pos[2] = f32::NAN;
        assert!(nan_snap.format_text().is_err());

        let mut inf_snap = sample_snapshot("bad_inf");
        inf_snap.money = f64::INFINITY;
        assert!(inf_snap.format_text().is_err());

        let mut bad_tag = sample_snapshot("has space");
        bad_tag.pos[0] = 0.0;
        assert!(bad_tag.format_text().is_err());

        let parsed_err = parse_snapshots("SNAPSHOT x\nf pos_x NaN\nEND_SNAPSHOT\n").unwrap_err();
        assert!(matches!(parsed_err, OracleError::Parse { line: 2, .. }));

        // Non-finite floats in direct compare_snapshots also fail
        let diffs = compare_snapshots(
            &[sample_snapshot("bad_nan")],
            &[nan_snap],
            &SnapshotTolerances::default(),
        );
        assert_eq!(diffs.len(), 1);
        assert_eq!(diffs[0].field, "pos_z");
    }
}
