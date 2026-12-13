//! Pure-Rust 3D positional audio spatializer (`#![forbid(unsafe_code)]`) matching retail
//! `Sound_PanShares` (`world.cpp:824-849`), `Sound_PlayAt` (`scene_audio.cpp:167-187`),
//! DirectSound `(left, right) -> (volume_mb, pan_mb)`, and velocity-based Doppler pitch shift.

use crate::world_audio::linear_to_millibels;

/// Listener camera pose and velocity in HT2 Z-up world coordinates (`right`, `forward`, `up`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioListener {
    pub pos: [f32; 3],
    pub right: [f32; 3],
    pub forward: [f32; 3],
    pub up: [f32; 3],
    pub vel: [f32; 3],
}

impl Default for AudioListener {
    fn default() -> Self {
        Self {
            pos: [0.0, 0.0, 0.0],
            right: [1.0, 0.0, 0.0],
            forward: [0.0, 1.0, 0.0],
            up: [0.0, 0.0, 1.0],
            vel: [0.0, 0.0, 0.0],
        }
    }
}

/// Spatialized DirectSound mixing parameters for a 3D world emitter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpatialMix {
    /// Peak linear gain in `[0.0, 1.0]` (`0.0` when below retail audibility cutoff `0.01`).
    pub gain: f32,
    /// DirectSound volume attenuation in millibels `[-10000, 0]`.
    pub volume_mb: i32,
    /// DirectSound stereo pan in millibels `[-10000, 10000]` (`< 0` left, `> 0` right).
    pub pan_mb: i32,
    /// Doppler-adjusted playback frequency ratio (`1000 = 1.0x`, clamped `[700, 1450]`).
    pub freq_ratio: i32,
}

impl SpatialMix {
    pub const SILENT: Self = Self {
        gain: 0.0,
        volume_mb: -10_000,
        pan_mb: 0,
        freq_ratio: 1000,
    };

    #[inline]
    #[must_use]
    pub fn is_audible(self) -> bool {
        self.gain > 0.01
    }
}

/// Converts stereo linear gains `(left, right)` in `[0.0, 1.0]` to DirectSound `(volume_mb, pan_mb)`
/// matching `src/sound/directsound.cpp:594-608`.
#[inline]
#[must_use]
pub fn stereo_gains_to_dsound(left: f32, right: f32) -> (i32, i32) {
    let a = linear_to_millibels(left);
    let b = linear_to_millibels(right);
    let volume_mb = a.max(b).max(-10_000);
    let pan_mb = (b - a).clamp(-10_000, 10_000);
    (volume_mb, pan_mb)
}

/// Computes retail `Sound_PanShares` (`world.cpp:824-849`) spatial mix for an emitter already
/// expressed in listener ear space (`+X = right`, `+Y = forward`, `+Z = up`).
#[must_use]
pub fn spatialize_ear_point(rel_ear: [f32; 3], range: f32, base_vol: f32) -> SpatialMix {
    let rx = rel_ear[0];
    let ry = rel_ear[1];
    let rz = rel_ear[2];
    if !rx.is_finite()
        || !ry.is_finite()
        || !rz.is_finite()
        || !range.is_finite()
        || !base_vol.is_finite()
        || base_vol <= 0.0
    {
        return SpatialMix::SILENT;
    }
    let range = range.max(0.5);
    let d2 = f64::from(rx) * f64::from(rx)
        + f64::from(ry) * f64::from(ry)
        + f64::from(rz) * f64::from(rz);
    let r2 = f64::from(range) * f64::from(range);
    let att = if d2 <= r2 || d2 <= 1e-9 {
        1.0
    } else {
        (r2 / d2).sqrt()
    };
    let vol = (f64::from(base_vol) * att).clamp(0.0, 1.0) as f32;
    if vol <= 0.01 {
        return SpatialMix::SILENT;
    }
    let ax = rx.abs();
    let ay = ry.abs();
    // Retail `Sound_PanShares`: `pan = 1.0` full left (`rx < 0`), `0.0` full right (`rx > 0`).
    let pan_left = if ax <= 1e-4 && ay <= 1e-4 {
        0.5
    } else if ay < ax {
        if rx > 0.0 { 0.0 } else { 1.0 }
    } else {
        (0.5 - 0.5 * (rx / ay)).clamp(0.0, 1.0)
    };
    // Soften extreme hard-panning slightly (`0.12..0.88`) so headphones keep natural stereo image.
    let p_l = 0.12 + 0.76 * pan_left;
    let p_r = 1.0 - p_l;
    let norm = p_l.max(p_r).max(1e-4);
    let left = (vol * (p_l / norm)).clamp(0.0, 1.0);
    let right = (vol * (p_r / norm)).clamp(0.0, 1.0);
    let peak = left.max(right);
    if peak <= 0.01 {
        return SpatialMix::SILENT;
    }
    let (volume_mb, pan_mb) = stereo_gains_to_dsound(left, right);
    SpatialMix {
        gain: peak,
        volume_mb,
        pan_mb,
        freq_ratio: 1000,
    }
}

/// Computes full 3D positional distance attenuation, stereo pan, and Doppler pitch shift for a
/// world-space emitter relative to `listener`.
#[must_use]
pub fn spatialize_point(
    listener: &AudioListener,
    emitter_pos: [f32; 3],
    emitter_vel: [f32; 3],
    range: f32,
    base_vol: f32,
) -> SpatialMix {
    let dx = emitter_pos[0] - listener.pos[0];
    let dy = emitter_pos[1] - listener.pos[1];
    let dz = emitter_pos[2] - listener.pos[2];
    if !dx.is_finite() || !dy.is_finite() || !dz.is_finite() {
        return SpatialMix::SILENT;
    }
    let rel_x = dx * listener.right[0] + dy * listener.right[1] + dz * listener.right[2];
    let rel_y = dx * listener.forward[0] + dy * listener.forward[1] + dz * listener.forward[2];
    let rel_z = dx * listener.up[0] + dy * listener.up[1] + dz * listener.up[2];
    let mut mix = spatialize_ear_point([rel_x, rel_y, rel_z], range, base_vol);
    if !mix.is_audible() {
        return SpatialMix::SILENT;
    }

    // Standard Doppler shift: `f' = f * (c - v_l_radial) / (c - v_s_radial)` along emitter -> listener.
    let dist = (f64::from(dx) * f64::from(dx)
        + f64::from(dy) * f64::from(dy)
        + f64::from(dz) * f64::from(dz))
    .sqrt();
    if dist > 0.5 {
        const SPEED_OF_SOUND: f64 = 343.0;
        let inv = 1.0 / dist;
        // Unit vector from listener toward emitter (`u`).
        let ux = f64::from(dx) * inv;
        let uy = f64::from(dy) * inv;
        let uz = f64::from(dz) * inv;
        let v_rel_closing = -(f64::from(emitter_vel[0] - listener.vel[0]) * ux
            + f64::from(emitter_vel[1] - listener.vel[1]) * uy
            + f64::from(emitter_vel[2] - listener.vel[2]) * uz);
        if v_rel_closing.is_finite() {
            let ratio = ((SPEED_OF_SOUND + v_rel_closing.clamp(-90.0, 90.0)) / SPEED_OF_SOUND)
                .clamp(0.70, 1.45);
            mix.freq_ratio = (ratio * 1000.0).round() as i32;
        }
    }
    mix
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatialize_pans_left_to_right_attenuates_with_distance_and_shifts_doppler() {
        let listener = AudioListener::default();
        let left = spatialize_point(&listener, [-12.0, 4.0, 0.0], [0.0; 3], 10.0, 1.0);
        let center = spatialize_point(&listener, [0.0, 12.0, 0.0], [0.0; 3], 10.0, 1.0);
        let right = spatialize_point(&listener, [12.0, 4.0, 0.0], [0.0; 3], 10.0, 1.0);
        let far = spatialize_point(&listener, [0.0, 80.0, 0.0], [0.0; 3], 10.0, 1.0);

        assert!(
            left.pan_mb < -500,
            "left emitter must pan negative: {left:?}"
        );
        assert_eq!(center.pan_mb, 0);
        assert!(
            right.pan_mb > 500,
            "right emitter must pan positive: {right:?}"
        );
        assert!(center.gain > far.gain && far.is_audible());

        // Approaching emitter pitches up; receding emitter pitches down.
        let approaching =
            spatialize_point(&listener, [0.0, 30.0, 0.0], [0.0, -35.0, 0.0], 15.0, 1.0);
        let receding = spatialize_point(&listener, [0.0, 30.0, 0.0], [0.0, 35.0, 0.0], 15.0, 1.0);
        assert!(approaching.freq_ratio > 1050);
        assert!(receding.freq_ratio < 950);

        // Very distant emitter drops below audibility cutoff.
        let silent = spatialize_point(&listener, [0.0, 5000.0, 0.0], [0.0; 3], 5.0, 1.0);
        assert!(!silent.is_audible());
    }
}
