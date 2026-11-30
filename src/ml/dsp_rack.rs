use serde::{Deserialize, Serialize};
use std::f32::consts::PI;

use crate::audio::io::StereoAudioBuffer;

/// Built-in Virtual Mastering DSP Rack presets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MasteringDspPreset {
    Bypass,
    StudioMaster,
    WarmVinyl,
    VocalClarity,
    ConcertHall,
    DeepBass,
}

impl MasteringDspPreset {
    pub fn all() -> &'static [Self] {
        &[
            Self::Bypass,
            Self::StudioMaster,
            Self::WarmVinyl,
            Self::VocalClarity,
            Self::ConcertHall,
            Self::DeepBass,
        ]
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Bypass => "Bypass (Off)",
            Self::StudioMaster => "Studio Master",
            Self::WarmVinyl => "Warm Vinyl",
            Self::VocalClarity => "Vocal Clarity",
            Self::ConcertHall => "Concert Hall",
            Self::DeepBass => "Deep Bass Boost",
        }
    }

    pub fn default_params(&self) -> (bool, f32, f32, f32, f32, f32) {
        // (enabled, tube_warmth, sub_bass_harmonics, multiband_punch, room_ambience, air_brilliance)
        match self {
            Self::Bypass => (false, 0.0, 0.0, 0.0, 0.0, 0.0),
            Self::StudioMaster => (true, 0.25, 0.20, 0.45, 0.15, 0.30),
            Self::WarmVinyl => (true, 0.60, 0.35, 0.25, 0.20, 0.15),
            Self::VocalClarity => (true, 0.18, 0.10, 0.50, 0.12, 0.45),
            Self::ConcertHall => (true, 0.22, 0.25, 0.30, 0.55, 0.28),
            Self::DeepBass => (true, 0.30, 0.70, 0.45, 0.12, 0.22),
        }
    }
}

/// Configuration for the built-in Virtual Mastering DSP Rack.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MasteringDspConfig {
    pub enabled: bool,
    pub preset: MasteringDspPreset,
    /// Asymmetric even/odd tube harmonic warmth (0.0 .. 1.0).
    pub tube_warmth: f32,
    /// Psychoacoustic sub-bass harmonic synthesis (0.0 .. 1.0).
    pub sub_bass_harmonics: f32,
    /// 3-band dynamic compressor & punch (0.0 .. 1.0).
    pub multiband_punch: f32,
    /// Virtual acoustic room early reflections & crossfeed (0.0 .. 1.0).
    pub room_ambience: f32,
    /// High-frequency air/brilliance exciter > 8.5 kHz (0.0 .. 1.0).
    pub air_brilliance: f32,
}

impl Default for MasteringDspConfig {
    fn default() -> Self {
        let (enabled, tube, bass, punch, room, air) =
            MasteringDspPreset::StudioMaster.default_params();
        Self {
            enabled,
            preset: MasteringDspPreset::StudioMaster,
            tube_warmth: tube,
            sub_bass_harmonics: bass,
            multiband_punch: punch,
            room_ambience: room,
            air_brilliance: air,
        }
    }
}

impl MasteringDspConfig {
    pub fn apply_preset(&mut self, preset: MasteringDspPreset) {
        self.preset = preset;
        let (enabled, tube, bass, punch, room, air) = preset.default_params();
        self.enabled = enabled;
        self.tube_warmth = tube;
        self.sub_bass_harmonics = bass;
        self.multiband_punch = punch;
        self.room_ambience = room;
        self.air_brilliance = air;
    }

    pub fn is_active(&self) -> bool {
        self.enabled
            && (self.tube_warmth > 0.01
                || self.sub_bass_harmonics > 0.01
                || self.multiband_punch > 0.01
                || self.room_ambience > 0.01
                || self.air_brilliance > 0.01)
    }
}

/// Applies the full Virtual Mastering DSP Rack in-place on `audio`.
pub fn apply_mastering_dsp_rack(audio: &mut StereoAudioBuffer, cfg: &MasteringDspConfig) {
    if !cfg.is_active() || audio.is_empty() {
        return;
    }
    let sr = audio.sample_rate as f32;

    if cfg.sub_bass_harmonics > 0.01 {
        apply_sub_bass_harmonics(&mut audio.left, sr, cfg.sub_bass_harmonics);
        apply_sub_bass_harmonics(&mut audio.right, sr, cfg.sub_bass_harmonics);
    }

    if cfg.multiband_punch > 0.01 {
        apply_3band_compressor(&mut audio.left, &mut audio.right, sr, cfg.multiband_punch);
    }

    if cfg.tube_warmth > 0.01 {
        apply_tube_warmth(&mut audio.left, cfg.tube_warmth);
        apply_tube_warmth(&mut audio.right, cfg.tube_warmth);
    }

    if cfg.air_brilliance > 0.01 {
        apply_air_exciter(&mut audio.left, sr, cfg.air_brilliance);
        apply_air_exciter(&mut audio.right, sr, cfg.air_brilliance);
    }

    if cfg.room_ambience > 0.01 {
        apply_virtual_room(&mut audio.left, &mut audio.right, sr, cfg.room_ambience);
    }
}

fn one_pole_alpha(cutoff_hz: f32, sr: f32) -> f32 {
    let dt = 1.0 / sr.max(8000.0);
    let rc = 1.0 / (2.0 * PI * cutoff_hz.max(10.0));
    dt / (rc + dt)
}

/// Psychoacoustic sub-bass enhancer: isolates <130 Hz, generates 2nd-order harmonics,
/// and blends them back with a DC-blocking high-pass.
fn apply_sub_bass_harmonics(samples: &mut [f32], sr: f32, amount: f32) {
    let alpha_lp = one_pole_alpha(130.0, sr);
    let alpha_dc = 0.995_f32;
    let mut lp = 0.0_f32;
    let mut prev_h = 0.0_f32;
    let mut dc_out = 0.0_f32;
    let drive = 1.0 + amount * 2.5;
    let mix = amount * 0.38;

    for s in samples.iter_mut() {
        lp += alpha_lp * (*s - lp);
        // Full-wave + asymmetric squared harmonic creates 2nd/3rd harmonics
        let excited = (lp * drive).tanh() + 0.35 * (lp * drive) * (lp * drive);
        dc_out = alpha_dc * (dc_out + excited - prev_h);
        prev_h = excited;
        *s = (*s + dc_out * mix).clamp(-1.0, 1.0);
    }
}

/// 3-band stereo-linked dynamic compressor (Low < 220 Hz, Mid 220..3500 Hz, High > 3500 Hz).
fn apply_3band_compressor(left: &mut [f32], right: &mut [f32], sr: f32, amount: f32) {
    let a_low = one_pole_alpha(220.0, sr);
    let a_high = one_pole_alpha(3500.0, sr);
    let atk = (-1.0 / (0.008 * sr)).exp();
    let rel = (-1.0 / (0.120 * sr)).exp();

    let mut lp_l = 0.0_f32;
    let mut lp_r = 0.0_f32;
    let mut hp_lp_l = 0.0_f32;
    let mut hp_lp_r = 0.0_f32;

    let mut env = [0.0_f32; 3];
    let thresholds = [0.22_f32, 0.25_f32, 0.18_f32];
    let ratio = 1.0 + amount * 2.5; // up to 3.5:1
    let makeup = 1.0 + amount * 0.22;

    for i in 0..left.len() {
        let xl = left[i];
        let xr = right[i];

        lp_l += a_low * (xl - lp_l);
        lp_r += a_low * (xr - lp_r);

        hp_lp_l += a_high * (xl - hp_lp_l);
        hp_lp_r += a_high * (xr - hp_lp_r);

        let low_l = lp_l;
        let low_r = lp_r;
        let high_l = xl - hp_lp_l;
        let high_r = xr - hp_lp_r;
        let mid_l = hp_lp_l - lp_l;
        let mid_r = hp_lp_r - lp_r;

        let peaks = [
            low_l.abs().max(low_r.abs()),
            mid_l.abs().max(mid_r.abs()),
            high_l.abs().max(high_r.abs()),
        ];

        let mut gains = [1.0_f32; 3];
        for b in 0..3 {
            let coeff = if peaks[b] > env[b] { atk } else { rel };
            env[b] = coeff * env[b] + (1.0 - coeff) * peaks[b];
            if env[b] > thresholds[b] {
                let over = env[b] / thresholds[b];
                let compressed = over.powf(1.0 / ratio);
                gains[b] = (compressed / over) * makeup;
            } else {
                gains[b] = makeup;
            }
        }

        let out_l = low_l * gains[0] + mid_l * gains[1] + high_l * gains[2];
        let out_r = low_r * gains[0] + mid_r * gains[1] + high_r * gains[2];
        left[i] = (xl * (1.0 - amount) + out_l * amount).tanh();
        right[i] = (xr * (1.0 - amount) + out_r * amount).tanh();
    }
}

/// Asymmetric vacuum-tube soft saturation with DC removal.
fn apply_tube_warmth(samples: &mut [f32], amount: f32) {
    let drive = 1.0 + amount * 2.2;
    let norm = 1.0 / drive.tanh();
    let mix = amount * 0.55;
    let mut prev_in = 0.0_f32;
    let mut dc = 0.0_f32;

    for s in samples.iter_mut() {
        let x = *s;
        let biased = x * drive + 0.10 * x * x;
        let sat = biased.tanh() * norm;
        dc = 0.996 * (dc + sat - prev_in);
        prev_in = sat;
        *s = (x * (1.0 - mix) + dc * mix).clamp(-1.0, 1.0);
    }
}

/// High-frequency air & brilliance exciter (> 8.5 kHz).
fn apply_air_exciter(samples: &mut [f32], sr: f32, amount: f32) {
    let alpha = one_pole_alpha(8500.0, sr);
    let mut lp = 0.0_f32;
    let mix = amount * 0.42;

    for s in samples.iter_mut() {
        let x = *s;
        lp += alpha * (x - lp);
        let hf = x - lp;
        let excited = (hf * (1.5 + amount * 2.0)).tanh();
        *s = (x + excited * mix).clamp(-1.0, 1.0);
    }
}

/// Virtual studio room early reflections + subtle stereo crossfeed.
fn apply_virtual_room(left: &mut [f32], right: &mut [f32], sr: f32, amount: f32) {
    let tap_ms = [11.3_f32, 19.7, 29.1, 41.3];
    let tap_gains = [0.24_f32, -0.18, 0.14, -0.10];
    let taps: Vec<usize> = tap_ms
        .iter()
        .map(|&ms| ((ms * 0.001 * sr).round() as usize).max(1))
        .collect();
    let max_delay = *taps.iter().max().unwrap_or(&1) + 2;

    let mut ring_l = vec![0.0_f32; max_delay];
    let mut ring_r = vec![0.0_f32; max_delay];
    let mut idx = 0_usize;
    let wet = amount * 0.28;
    let mut damp_l = 0.0_f32;
    let mut damp_r = 0.0_f32;

    for i in 0..left.len() {
        let xl = left[i];
        let xr = right[i];
        ring_l[idx] = xl;
        ring_r[idx] = xr;

        let mut refl_l = 0.0_f32;
        let mut refl_r = 0.0_f32;
        for (t_idx, &d) in taps.iter().enumerate() {
            let pos = (idx + max_delay - d) % max_delay;
            let g = tap_gains[t_idx];
            if t_idx % 2 == 0 {
                refl_l += ring_l[pos] * g;
                refl_r += ring_r[pos] * g;
            } else {
                // Cross-reflection between L and R for natural room width
                refl_l += ring_r[pos] * g;
                refl_r += ring_l[pos] * g;
            }
        }

        // Gentle high-frequency damping on room reflections
        damp_l = 0.6 * damp_l + 0.4 * refl_l;
        damp_r = 0.6 * damp_r + 0.4 * refl_r;

        left[i] = (xl + damp_l * wet).clamp(-1.0, 1.0);
        right[i] = (xr + damp_r * wet).clamp(-1.0, 1.0);
        idx = (idx + 1) % max_delay;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dsp_rack_processes_without_nan_or_clipping() {
        let sr = 44_100;
        let n = 4410;
        let mut left = Vec::with_capacity(n);
        let mut right = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / sr as f32;
            let s = 0.4 * (2.0 * PI * 90.0 * t).sin() + 0.2 * (2.0 * PI * 2500.0 * t).sin();
            left.push(s);
            right.push(s * 0.8);
        }
        let mut buf = StereoAudioBuffer {
            left,
            right,
            sample_rate: sr,
            original_channels: 2,
            original_sample_rate: sr,
        };
        let cfg = MasteringDspConfig::default();
        apply_mastering_dsp_rack(&mut buf, &cfg);

        assert!(buf.left.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        assert!(buf.right.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
    }
}
