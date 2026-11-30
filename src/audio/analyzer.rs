use ebur128::{EbuR128, Mode};
use realfft::RealFftPlanner;

use super::io::StereoAudioBuffer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IssueSeverity {
    Low,
    Medium,
    High,
}

#[derive(Debug, Clone)]
pub struct DetectedIssue {
    pub title: String,
    pub detail: String,
    pub severity: IssueSeverity,
}

#[derive(Debug, Clone)]
pub struct AudioAnalysis {
    pub duration_secs: f32,
    pub sample_rate: u32,
    pub original_channels: usize,
    pub noise_floor_db: f32,
    pub effective_bandwidth_hz: f32,
    pub stereo_correlation: f32, // 1.0 = mono/identical, 0.0 = wide stereo
    pub left_rms_db: f32,
    pub right_rms_db: f32,
    pub side_energy_pct: f32,    // % of energy in L-R difference (0% = mono, >5% = true stereo)
    pub quality_score: f32,      // 0..10
    pub lufs_integrated: f32,    // Integrated loudness in LUFS
    pub true_peak_db: f32,       // Sample peak in dBFS
    pub waveform_peaks: Vec<f32>,
    pub spectrogram: Vec<Vec<f32>>, // [time][freq_bin] normalized 0..1
    pub spectrum_bands: Vec<f32>,   // 32 log-spaced bands (20 Hz .. 20 kHz), 0..1
    pub vectorscope_frames: Vec<Vec<(f32, f32)>>, // [time_slice][(L, R)]
    pub issues: Vec<DetectedIssue>,
}

impl AudioAnalysis {
    pub fn is_true_stereo(&self) -> bool {
        self.stereo_correlation < 0.98 && self.side_energy_pct > 1.0
    }
}

/// Performs real DSP/FFT spectral analysis on the decoded stereo buffer.
pub fn analyze_audio(buf: &StereoAudioBuffer) -> AudioAnalysis {
    let len = buf.len();
    let sr = buf.sample_rate as f32;

    // 1. Waveform peaks (downsampled to ~320 bars for crisp UI rendering)
    let target_bars = 320.min(len.max(1));
    let step = (len / target_bars).max(1);
    let mut waveform_peaks = Vec::with_capacity(target_bars);
    for chunk_idx in 0..target_bars {
        let start = chunk_idx * step;
        let end = (start + step).min(len);
        let mut peak = 0.0_f32;
        for i in start..end {
            let v = (buf.left[i].abs() + buf.right[i].abs()) * 0.5;
            if v > peak {
                peak = v;
            }
        }
        waveform_peaks.push(peak.min(1.0));
    }

    // 2. Stereo correlation, L/R RMS, and Side-channel energy %
    let mut mid_sq = 0.0_f64;
    let mut side_sq = 0.0_f64;
    let mut left_sq = 0.0_f64;
    let mut right_sq = 0.0_f64;
    let mut count = 0usize;
    let stride = (len / 50_000).max(1);
    for i in (0..len).step_by(stride) {
        let l = buf.left[i] as f64;
        let r = buf.right[i] as f64;
        let m = 0.5 * (l + r);
        let s = 0.5 * (l - r);
        mid_sq += m * m;
        side_sq += s * s;
        left_sq += l * l;
        right_sq += r * r;
        count += 1;
    }
    let count_f = count.max(1) as f64;
    let left_rms_db = 20.0 * ((left_sq / count_f).sqrt().max(1e-6)).log10() as f32;
    let right_rms_db = 20.0 * ((right_sq / count_f).sqrt().max(1e-6)).log10() as f32;
    let total_ms = mid_sq + side_sq;
    let side_energy_pct = if total_ms > 1e-12 {
        ((side_sq / total_ms) * 100.0).clamp(0.0, 100.0) as f32
    } else {
        0.0
    };
    let stereo_correlation = if total_ms > 1e-12 {
        ((mid_sq - side_sq) / total_ms).clamp(-1.0, 1.0) as f32
    } else {
        1.0
    };

    // 3. Noise floor estimation using lowest-RMS 50ms windows
    let win_samples = ((sr * 0.05) as usize).max(256).min(len.max(1));
    let mut frame_rms = Vec::new();
    for start in (0..len).step_by(win_samples) {
        let end = (start + win_samples).min(len);
        if end - start < 64 {
            continue;
        }
        let mut sum = 0.0_f64;
        for i in start..end {
            let s = 0.5 * (buf.left[i] + buf.right[i]) as f64;
            sum += s * s;
        }
        let rms = (sum / (end - start) as f64).sqrt() as f32;
        if rms > 1e-7 {
            frame_rms.push(rms);
        }
    }
    frame_rms.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let quiet_rms = if frame_rms.is_empty() {
        1e-4
    } else {
        frame_rms[(frame_rms.len() / 20).min(frame_rms.len() - 1)]
    };
    let noise_floor_db = 20.0 * quiet_rms.max(1e-6).log10();

    // 4. Real-valued FFT Spectrogram + Effective Bandwidth Roll-off detection
    let fft_size = 2048;
    let mut planner = RealFftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(fft_size);
    let nyquist_bins = fft_size / 2 + 1;

    let num_slices = 96.min((len / fft_size).max(1));
    let slice_stride = ((len.saturating_sub(fft_size)) / num_slices.max(1)).max(1);
    let display_bins = 48;

    let mut avg_spectrum = vec![0.0_f64; nyquist_bins];
    let mut spectrogram = Vec::with_capacity(num_slices);
    let mut in_buf = fft.make_input_vec();
    let mut out_buf = fft.make_output_vec();

    for s in 0..num_slices {
        let start = (s * slice_stride).min(len.saturating_sub(fft_size));
        for k in 0..fft_size {
            let idx = start + k;
            let sample = if idx < len {
                0.5 * (buf.left[idx] + buf.right[idx])
            } else {
                0.0
            };
            let w = 0.5
                * (1.0 - (2.0 * std::f32::consts::PI * k as f32 / (fft_size as f32 - 1.0)).cos());
            in_buf[k] = sample * w;
        }

        let _ = fft.process(&mut in_buf, &mut out_buf);

        let mut mags = vec![0.0_f32; nyquist_bins];
        for b in 0..nyquist_bins {
            let mag = out_buf[b].norm() / (fft_size as f32 * 0.5);
            mags[b] = mag;
            avg_spectrum[b] += mag as f64;
        }

        // Downsample bins to `display_bins` in log-dB scale for UI spectrogram
        let bins_per_group = (nyquist_bins / display_bins).max(1);
        let mut row = Vec::with_capacity(display_bins);
        for g in 0..display_bins {
            let b_start = g * bins_per_group;
            let b_end = (b_start + bins_per_group).min(nyquist_bins);
            let max_mag = mags[b_start..b_end]
                .iter()
                .copied()
                .fold(1e-7_f32, f32::max);
            let db = 20.0 * max_mag.log10();
            let norm = ((db + 80.0) / 80.0).clamp(0.0, 1.0);
            row.push(norm);
        }
        spectrogram.push(row);
    }

    // Estimate effective bandwidth (highest bin with energy within 45 dB of peak)
    let peak_spec = avg_spectrum
        .iter()
        .copied()
        .fold(1e-12_f64, f64::max);
    let threshold = peak_spec * 10.0_f64.powf(-45.0 / 20.0);
    let mut max_active_bin = 0usize;
    for (b, &val) in avg_spectrum.iter().enumerate() {
        if val > threshold {
            max_active_bin = b;
        }
    }
    let effective_bandwidth_hz =
        ((max_active_bin as f32 / nyquist_bins as f32) * (sr * 0.5)).clamp(2000.0, sr * 0.5);

    // 5. Issue classification
    let mut issues = Vec::new();
    if noise_floor_db > -45.0 {
        issues.push(DetectedIssue {
            title: "Elevated Tape Hiss / Noise Floor".to_string(),
            detail: format!("Measured noise floor at {:.1} dB", noise_floor_db),
            severity: if noise_floor_db > -32.0 {
                IssueSeverity::High
            } else {
                IssueSeverity::Medium
            },
        });
    }

    if effective_bandwidth_hz < 15500.0 {
        issues.push(DetectedIssue {
            title: "Band-Limited High Frequencies".to_string(),
            detail: format!(
                "Audio rolls off around {:.1} kHz (typical of old MP3/tape)",
                effective_bandwidth_hz / 1000.0
            ),
            severity: if effective_bandwidth_hz < 11500.0 {
                IssueSeverity::High
            } else {
                IssueSeverity::Medium
            },
        });
    }

    if buf.original_channels == 1 || stereo_correlation > 0.92 {
        issues.push(DetectedIssue {
            title: "Narrow / Mono Soundstage".to_string(),
            detail: format!(
                "Stereo correlation {:.2} — prime candidate for stereo reconstruction",
                stereo_correlation
            ),
            severity: IssueSeverity::Medium,
        });
    }

    if issues.is_empty() {
        issues.push(DetectedIssue {
            title: "Clean Baseline Recording".to_string(),
            detail: "Ready for Apollo mastering & subtle spatial widening".to_string(),
            severity: IssueSeverity::Low,
        });
    }

    let bw_score = (effective_bandwidth_hz / 20000.0).clamp(0.0, 1.0) * 4.0;
    let noise_score = ((-noise_floor_db - 20.0) / 45.0).clamp(0.0, 1.0) * 4.0;
    let stereo_score = (1.0 - stereo_correlation.abs()).clamp(0.0, 1.0) * 2.0;
    let quality_score = (bw_score + noise_score + stereo_score).clamp(1.0, 9.8);

    // 6. Integrated LUFS (EBU R128) & True Peak dBFS
    let mut true_peak = 1e-9_f32;
    for i in 0..len {
        let p = buf.left[i].abs().max(buf.right[i].abs());
        if p > true_peak {
            true_peak = p;
        }
    }
    let true_peak_db = (20.0 * true_peak.log10()).clamp(-90.0, 0.0);

    let lufs_integrated = if len > 0 {
        if let Ok(mut ebu) = EbuR128::new(2, buf.sample_rate.max(8000), Mode::I) {
            let chunk_size = 4096;
            let mut interleaved = Vec::with_capacity(chunk_size * 2);
            for start in (0..len).step_by(chunk_size) {
                let end = (start + chunk_size).min(len);
                interleaved.clear();
                for i in start..end {
                    interleaved.push(buf.left[i]);
                    interleaved.push(buf.right[i]);
                }
                let _ = ebu.add_frames_f32(&interleaved);
            }
            ebu.loudness_global()
                .map(|v| if v.is_finite() { (v as f32).clamp(-70.0, 0.0) } else { -24.0 })
                .unwrap_or(-24.0)
        } else {
            -24.0
        }
    } else {
        -70.0
    };

    // 7. 32 logarithmic frequency bands (20 Hz .. 20 kHz) from avg_spectrum
    let num_bands = 32_usize;
    let mut spectrum_bands = vec![0.0_f32; num_bands];
    let nyquist = (sr * 0.5).max(1000.0);
    let f_min = 20.0_f32;
    let f_max = 20_000.0_f32.min(nyquist);
    for b in 0..num_bands {
        let t0 = b as f32 / num_bands as f32;
        let t1 = (b + 1) as f32 / num_bands as f32;
        let hz0 = f_min * (f_max / f_min).powf(t0);
        let hz1 = f_min * (f_max / f_min).powf(t1);
        let bin0 = ((hz0 / nyquist) * nyquist_bins as f32).floor() as usize;
        let bin1 = ((hz1 / nyquist) * nyquist_bins as f32).ceil() as usize;
        let b_start = bin0.min(nyquist_bins.saturating_sub(1));
        let b_end = bin1.max(b_start + 1).min(nyquist_bins);
        let mut mag_sum = 0.0_f64;
        for bin in b_start..b_end {
            mag_sum += avg_spectrum[bin];
        }
        let avg_mag = (mag_sum / (b_end - b_start) as f64).max(1e-12);
        let db = 20.0 * (avg_mag as f32).log10();
        spectrum_bands[b] = ((db + 80.0) / 80.0).clamp(0.02, 1.0);
    }

    // 8. Vectorscope frames (80 time slices x 32 (L, R) samples)
    let v_slices = 80_usize;
    let v_pts = 32_usize;
    let mut vectorscope_frames = Vec::with_capacity(v_slices);
    if len > 0 {
        for s_idx in 0..v_slices {
            let center = (s_idx * len) / v_slices;
            let win = (len / v_slices).max(v_pts);
            let start = center.saturating_sub(win / 2);
            let end = (start + win).min(len);
            let stride = ((end - start) / v_pts).max(1);
            let mut pts = Vec::with_capacity(v_pts);
            for i in (start..end).step_by(stride).take(v_pts) {
                pts.push((buf.left[i].clamp(-1.0, 1.0), buf.right[i].clamp(-1.0, 1.0)));
            }
            vectorscope_frames.push(pts);
        }
    }

    AudioAnalysis {
        duration_secs: buf.duration_secs(),
        sample_rate: buf.sample_rate,
        original_channels: buf.original_channels,
        noise_floor_db,
        effective_bandwidth_hz,
        stereo_correlation,
        left_rms_db,
        right_rms_db,
        side_energy_pct,
        quality_score,
        lufs_integrated,
        true_peak_db,
        waveform_peaks,
        spectrogram,
        spectrum_bands,
        vectorscope_frames,
        issues,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn analyzes_mono_noisy_tone() {
        let sr = 44_100;
        let n = sr * 2;
        let mut left = Vec::with_capacity(n);
        let mut right = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / sr as f32;
            let s = (2.0 * std::f32::consts::PI * 440.0 * t).sin() * 0.4 + 0.02;
            left.push(s);
            right.push(s);
        }
        let buf = StereoAudioBuffer {
            left,
            right,
            sample_rate: sr as u32,
            original_channels: 1,
            original_sample_rate: sr as u32,
        };
        let res = analyze_audio(&buf);
        assert!(res.stereo_correlation > 0.99);
        assert!(!res.waveform_peaks.is_empty());
        assert!(!res.spectrogram.is_empty());
        assert!(res.issues.iter().any(|i| i.title.contains("Mono")));
    }
}
