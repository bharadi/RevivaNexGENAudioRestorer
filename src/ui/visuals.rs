use egui::{Color32, Pos2, Rect, Rounding, Stroke, Vec2};

pub const BG_DARK: Color32 = Color32::from_rgb(10, 10, 15);
pub const PANEL_BG: Color32 = Color32::from_rgb(20, 20, 34);
pub const CARD_BG: Color32 = Color32::from_rgb(26, 26, 46);
pub const BORDER_COLOR: Color32 = Color32::from_rgb(46, 46, 72);
pub const NEON_PURPLE: Color32 = Color32::from_rgb(139, 92, 246);
pub const NEON_CYAN: Color32 = Color32::from_rgb(6, 182, 212);
pub const SUCCESS_GREEN: Color32 = Color32::from_rgb(34, 197, 94);
pub const WARN_AMBER: Color32 = Color32::from_rgb(245, 158, 11);
pub const ERROR_RED: Color32 = Color32::from_rgb(239, 68, 68);
pub const TEXT_MUTED: Color32 = Color32::from_rgb(156, 163, 175);

pub fn apply_nexgen_theme(ctx: &egui::Context) {
    let mut style = (*ctx.style()).clone();
    style.spacing.slider_rail_height = 8.0;
    style.spacing.slider_width = 140.0;

    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = BG_DARK;
    visuals.panel_fill = PANEL_BG;
    visuals.extreme_bg_color = Color32::from_rgb(48, 52, 84);
    visuals.faint_bg_color = CARD_BG;
    visuals.slider_trailing_fill = true;

    let rail_border = Color32::from_rgb(110, 118, 175);
    visuals.widgets.noninteractive.bg_fill = CARD_BG;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, BORDER_COLOR);
    // Distinct slate-blue rail fill so slider bars stand out clearly against dark panels
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(66, 72, 114);
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.2_f32, rail_border);
    visuals.widgets.inactive.fg_stroke = Stroke::new(2.0_f32, Color32::WHITE);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(84, 92, 144);
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.5_f32, NEON_CYAN);
    visuals.widgets.hovered.fg_stroke = Stroke::new(2.0_f32, NEON_CYAN);
    visuals.widgets.active.bg_fill = NEON_PURPLE;
    visuals.widgets.active.bg_stroke = Stroke::new(1.5_f32, Color32::WHITE);
    visuals.widgets.active.fg_stroke = Stroke::new(2.0_f32, Color32::WHITE);
    visuals.selection.bg_fill = NEON_CYAN;
    visuals.selection.stroke = Stroke::new(1.5_f32, Color32::WHITE);

    style.visuals = visuals;
    ctx.set_style(style);
}

/// Draws an interactive waveform bar graph and returns `Some(normalized_seek)` if clicked.
pub fn draw_waveform(
    ui: &mut egui::Ui,
    peaks: &[f32],
    progress: f32,
    accent: Color32,
    height: f32,
    loop_range: Option<(f32, f32)>,
) -> Option<f32> {
    let desired_size = Vec2::new(ui.available_width(), height);
    let (rect, response) = ui.allocate_exact_size(desired_size, egui::Sense::click());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, Rounding::same(10.0), BG_DARK);
    painter.rect_stroke(
        rect,
        Rounding::same(10.0),
        Stroke::new(1.0, BORDER_COLOR),
    );

    if peaks.is_empty() {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "No waveform loaded",
            egui::FontId::proportional(13.0),
            TEXT_MUTED,
        );
        return None;
    }

    let inner = rect.shrink2(Vec2::new(10.0, 8.0));
    let n = peaks.len();
    let step = inner.width() / n as f32;
    let bar_w = (step * 0.65).max(1.5);
    let mid_y = inner.center().y;
    let max_half_h = inner.height() * 0.46;

    for (i, &p) in peaks.iter().enumerate() {
        let frac = i as f32 / n as f32;
        let x = inner.left() + i as f32 * step + step * 0.5;
        let h = (p.clamp(0.02, 1.0) * max_half_h).max(2.0);
        let color = if frac <= progress {
            accent
        } else {
            accent.linear_multiply(0.35)
        };
        let bar_rect = Rect::from_center_size(Pos2::new(x, mid_y), Vec2::new(bar_w, h * 2.0));
        painter.rect_filled(bar_rect, Rounding::same(1.0), color);
    }

    // Loop region markers (A-B)
    if let Some((a, b)) = loop_range {
        let ax = inner.left() + a.clamp(0.0, 1.0) * inner.width();
        let bx = inner.left() + b.clamp(0.0, 1.0) * inner.width();
        let loop_rect = Rect::from_min_max(
            Pos2::new(ax.min(bx), inner.top()),
            Pos2::new(ax.max(bx), inner.bottom()),
        );
        painter.rect_filled(loop_rect, Rounding::ZERO, SUCCESS_GREEN.linear_multiply(0.12));
        painter.line_segment(
            [Pos2::new(ax, inner.top()), Pos2::new(ax, inner.bottom())],
            Stroke::new(1.5_f32, SUCCESS_GREEN),
        );
        painter.line_segment(
            [Pos2::new(bx, inner.top()), Pos2::new(bx, inner.bottom())],
            Stroke::new(1.5_f32, WARN_AMBER),
        );
    }

    // Playhead line
    let px = inner.left() + progress.clamp(0.0, 1.0) * inner.width();
    painter.line_segment(
        [Pos2::new(px, inner.top()), Pos2::new(px, inner.bottom())],
        Stroke::new(1.5, Color32::WHITE),
    );

    if response.clicked() {
        if let Some(pos) = response.interact_pointer_pos() {
            let norm = ((pos.x - inner.left()) / inner.width()).clamp(0.0, 1.0);
            return Some(norm);
        }
    }
    None
}

/// Draws a time×frequency spectrogram heatmap.
pub fn draw_spectrogram(ui: &mut egui::Ui, spec: &[Vec<f32>], height: f32) {
    let desired_size = Vec2::new(ui.available_width(), height);
    let (rect, _) = ui.allocate_exact_size(desired_size, egui::Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, Rounding::same(10.0), BG_DARK);
    painter.rect_stroke(
        rect,
        Rounding::same(10.0),
        Stroke::new(1.0, BORDER_COLOR),
    );

    if spec.is_empty() || spec[0].is_empty() {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "Spectrogram appears after audio analysis",
            egui::FontId::proportional(13.0),
            TEXT_MUTED,
        );
        return;
    }

    let inner = rect.shrink(6.0);
    let t_steps = spec.len();
    let f_bins = spec[0].len();
    let cell_w = inner.width() / t_steps as f32;
    let cell_h = inner.height() / f_bins as f32;

    for (t, col) in spec.iter().enumerate() {
        for (f, &e) in col.iter().enumerate() {
            let color = energy_to_color(e);
            let x = inner.left() + t as f32 * cell_w;
            let y = inner.bottom() - (f + 1) as f32 * cell_h;
            let cell = Rect::from_min_size(Pos2::new(x, y), Vec2::new(cell_w + 0.5, cell_h + 0.5));
            painter.rect_filled(cell, Rounding::ZERO, color);
        }
    }
}

fn energy_to_color(e: f32) -> Color32 {
    let e = e.clamp(0.0, 1.0);
    if e < 0.25 {
        let t = e / 0.25;
        lerp_color(Color32::from_rgb(10, 10, 15), Color32::from_rgb(65, 30, 130), t)
    } else if e < 0.55 {
        let t = (e - 0.25) / 0.30;
        lerp_color(Color32::from_rgb(65, 30, 130), NEON_CYAN, t)
    } else if e < 0.82 {
        let t = (e - 0.55) / 0.27;
        lerp_color(NEON_CYAN, Color32::from_rgb(251, 191, 36), t)
    } else {
        let t = (e - 0.82) / 0.18;
        lerp_color(Color32::from_rgb(251, 191, 36), Color32::WHITE, t)
    }
}

fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    Color32::from_rgb(
        (a.r() as f32 + (b.r() as f32 - a.r() as f32) * t) as u8,
        (a.g() as f32 + (b.g() as f32 - a.g() as f32) * t) as u8,
        (a.b() as f32 + (b.b() as f32 - a.b() as f32) * t) as u8,
    )
}

/// Draws a 32-band logarithmic spectrum analyzer (20 Hz - 20 kHz) with Before/After overlay,
/// live playhead animation from `spec`, kHz axis labels, and bandwidth cutoff markers.
pub fn draw_spectrum_and_bandwidth(
    ui: &mut egui::Ui,
    active_bands: &[f32],
    orig_bands: Option<&[f32]>,
    spec: &[Vec<f32>],
    progress: f32,
    active_bw_hz: f32,
    orig_bw_hz: Option<f32>,
    accent: Color32,
    height: f32,
) {
    let desired_size = Vec2::new(ui.available_width(), height);
    let (rect, _) = ui.allocate_exact_size(desired_size, egui::Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, Rounding::same(10.0), BG_DARK);
    painter.rect_stroke(rect, Rounding::same(10.0), Stroke::new(1.0_f32, BORDER_COLOR));

    if active_bands.is_empty() {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "Spectrum & Bandwidth bars appear after analysis",
            egui::FontId::proportional(13.0),
            TEXT_MUTED,
        );
        return;
    }

    let inner = Rect::from_min_max(
        Pos2::new(rect.left() + 10.0, rect.top() + 18.0),
        Pos2::new(rect.right() - 10.0, rect.bottom() - 18.0),
    );
    let n = active_bands.len();
    let step = inner.width() / n as f32;
    let bar_w = (step * 0.70).max(2.0);

    // Sample live spectrogram slice at playhead for dynamic bar movement
    let live_slice: Option<&[f32]> = if !spec.is_empty() {
        let t_idx = ((progress.clamp(0.0, 0.999) * spec.len() as f32) as usize)
            .min(spec.len().saturating_sub(1));
        Some(&spec[t_idx])
    } else {
        None
    };

    // Header legend
    let header_text = if let Some(obw) = orig_bw_hz {
        format!(
            "SPECTRUM & BANDWIDTH  •  Orig: {:.1} kHz  ->  Restored: {:.1} kHz",
            obw / 1000.0,
            active_bw_hz / 1000.0
        )
    } else {
        format!(
            "SPECTRUM & BANDWIDTH  •  Effective Ceiling: {:.1} kHz",
            active_bw_hz / 1000.0
        )
    };
    painter.text(
        Pos2::new(rect.left() + 10.0, rect.top() + 4.0),
        egui::Align2::LEFT_TOP,
        header_text,
        egui::FontId::proportional(10.5),
        TEXT_MUTED,
    );

    let f_min = 20.0_f32;
    let f_max = 20_000.0_f32;
    let hz_to_x = |hz: f32| -> f32 {
        let norm = (hz.clamp(f_min, f_max) / f_min).ln() / (f_max / f_min).ln();
        inner.left() + norm * inner.width()
    };

    for i in 0..n {
        let x = inner.left() + i as f32 * step + (step - bar_w) * 0.5;

        // Optional Original ghost bar (Before vs After comparison)
        if let Some(orig) = orig_bands {
            if let Some(&ov) = orig.get(i) {
                let oh = (ov.clamp(0.02, 1.0) * inner.height()).max(2.0);
                let o_rect = Rect::from_min_max(
                    Pos2::new(x, inner.bottom() - oh),
                    Pos2::new(x + bar_w, inner.bottom()),
                );
                painter.rect_filled(o_rect, Rounding::same(1.5), NEON_CYAN.linear_multiply(0.22));
                painter.rect_stroke(
                    o_rect,
                    Rounding::same(1.5),
                    Stroke::new(0.8_f32, NEON_CYAN.linear_multiply(0.45)),
                );
            }
        }

        // Active bar (blended with live spectrogram bin if available)
        let base = active_bands[i];
        let val = if let Some(sl) = live_slice {
            if !sl.is_empty() {
                let s_idx = (i * sl.len() / n).min(sl.len() - 1);
                (base * 0.45 + sl[s_idx] * 0.55).clamp(0.03, 1.0)
            } else {
                base
            }
        } else {
            base
        };

        let h = (val * inner.height()).max(2.0);
        let bar_rect = Rect::from_min_max(
            Pos2::new(x, inner.bottom() - h),
            Pos2::new(x + bar_w, inner.bottom()),
        );
        let bar_color = if i as f32 / n as f32 > 0.72 && orig_bw_hz.is_some() {
            SUCCESS_GREEN
        } else {
            accent
        };
        painter.rect_filled(bar_rect, Rounding::same(2.0), bar_color.linear_multiply(0.85));

        // Peak cap
        let cap_rect = Rect::from_min_max(
            Pos2::new(x, (inner.bottom() - h - 2.0).max(inner.top())),
            Pos2::new(x + bar_w, inner.bottom() - h),
        );
        painter.rect_filled(cap_rect, Rounding::ZERO, Color32::WHITE.linear_multiply(0.8));
    }

    // Draw Original vs Active Bandwidth cutoff lines
    if let Some(obw) = orig_bw_hz {
        let ox = hz_to_x(obw);
        painter.line_segment(
            [Pos2::new(ox, inner.top()), Pos2::new(ox, inner.bottom())],
            Stroke::new(1.2_f32, WARN_AMBER),
        );
    }
    let ax = hz_to_x(active_bw_hz);
    painter.line_segment(
        [Pos2::new(ax, inner.top()), Pos2::new(ax, inner.bottom())],
        Stroke::new(1.5_f32, SUCCESS_GREEN),
    );

    // kHz axis labels
    for (hz, label) in [
        (100.0, "100Hz"),
        (1000.0, "1k"),
        (5000.0, "5k"),
        (10000.0, "10k"),
        (16000.0, "16k"),
        (20000.0, "20k"),
    ] {
        let lx = hz_to_x(hz);
        painter.text(
            Pos2::new(lx, rect.bottom() - 3.0),
            egui::Align2::CENTER_BOTTOM,
            label,
            egui::FontId::proportional(9.5),
            TEXT_MUTED,
        );
    }
}

/// Choice 4: Draws a Stereo Vectorscope (Goniometer) + Integrated LUFS & True Peak Meter.
pub fn draw_vectorscope_and_lufs(
    ui: &mut egui::Ui,
    vectorscope_frames: &[Vec<(f32, f32)>],
    progress: f32,
    lufs_integrated: f32,
    true_peak_db: f32,
    stereo_correlation: f32,
    accent: Color32,
    height: f32,
) {
    let desired_size = Vec2::new(ui.available_width(), height);
    let (rect, _) = ui.allocate_exact_size(desired_size, egui::Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, Rounding::same(10.0), BG_DARK);
    painter.rect_stroke(rect, Rounding::same(10.0), Stroke::new(1.0_f32, BORDER_COLOR));

    // Split into Vectorscope (left ~64%) and LUFS Meter (right ~36%)
    let split_x = rect.left() + rect.width() * 0.64;
    let scope_rect = Rect::from_min_max(
        Pos2::new(rect.left() + 6.0, rect.top() + 18.0),
        Pos2::new(split_x - 4.0, rect.bottom() - 16.0),
    );
    let meter_rect = Rect::from_min_max(
        Pos2::new(split_x + 4.0, rect.top() + 18.0),
        Pos2::new(rect.right() - 8.0, rect.bottom() - 16.0),
    );

    painter.text(
        Pos2::new(rect.left() + 8.0, rect.top() + 4.0),
        egui::Align2::LEFT_TOP,
        "STEREO SCOPE",
        egui::FontId::proportional(9.5),
        TEXT_MUTED,
    );
    painter.text(
        Pos2::new(split_x + 4.0, rect.top() + 4.0),
        egui::Align2::LEFT_TOP,
        "LUFS",
        egui::FontId::proportional(9.5),
        TEXT_MUTED,
    );

    // ---- 1. Stereo Vectorscope (45-degree rotated M/S Goniometer) ----
    let center = scope_rect.center();
    let radius = (scope_rect.width().min(scope_rect.height()) * 0.46).max(10.0);
    let diamond = [
        Pos2::new(center.x, center.y - radius), // +M
        Pos2::new(center.x + radius, center.y), // +S (R-L)
        Pos2::new(center.x, center.y + radius), // -M
        Pos2::new(center.x - radius, center.y), // -S (L-R)
    ];
    for i in 0..4 {
        painter.line_segment(
            [diamond[i], diamond[(i + 1) % 4]],
            Stroke::new(1.0_f32, BORDER_COLOR),
        );
    }
    painter.line_segment(
        [diamond[0], diamond[2]],
        Stroke::new(0.8_f32, BORDER_COLOR.linear_multiply(0.7)),
    );
    painter.line_segment(
        [diamond[3], diamond[1]],
        Stroke::new(0.8_f32, BORDER_COLOR.linear_multiply(0.7)),
    );
    painter.text(
        Pos2::new(center.x - radius * 0.65, center.y - radius * 0.65),
        egui::Align2::CENTER_CENTER,
        "L",
        egui::FontId::proportional(9.0),
        TEXT_MUTED,
    );
    painter.text(
        Pos2::new(center.x + radius * 0.65, center.y - radius * 0.65),
        egui::Align2::CENTER_CENTER,
        "R",
        egui::FontId::proportional(9.0),
        TEXT_MUTED,
    );

    if !vectorscope_frames.is_empty() {
        let f_idx = ((progress.clamp(0.0, 0.999) * vectorscope_frames.len() as f32) as usize)
            .min(vectorscope_frames.len() - 1);
        for &(l, r) in &vectorscope_frames[f_idx] {
            let mid = (l + r) * 0.5;
            let side = (r - l) * 0.5;
            let px = center.x + side * radius * 1.4;
            let py = center.y - mid * radius * 1.4;
            painter.circle_filled(Pos2::new(px, py), 1.8, accent.linear_multiply(0.85));
        }
    }

    painter.text(
        Pos2::new(scope_rect.center().x, rect.bottom() - 3.0),
        egui::Align2::CENTER_BOTTOM,
        format!("Corr: {:.2}", stereo_correlation),
        egui::FontId::proportional(9.5),
        TEXT_MUTED,
    );

    // ---- 2. LUFS + True Peak Bar ----
    let bar_w = (meter_rect.width() * 0.42).clamp(8.0, 16.0);
    let bar_x = meter_rect.center().x - bar_w * 0.5;
    let bar_bg = Rect::from_min_max(
        Pos2::new(bar_x, meter_rect.top()),
        Pos2::new(bar_x + bar_w, meter_rect.bottom()),
    );
    painter.rect_filled(bar_bg, Rounding::same(3.0), CARD_BG);

    // Map -48 LUFS .. 0 LUFS -> 0.0 .. 1.0
    let norm_lufs = ((lufs_integrated + 48.0) / 48.0).clamp(0.02, 1.0);
    let fill_h = norm_lufs * bar_bg.height();
    let lufs_color = if lufs_integrated > -9.0 {
        WARN_AMBER
    } else if lufs_integrated >= -16.0 {
        SUCCESS_GREEN
    } else {
        NEON_CYAN
    };
    let fill_rect = Rect::from_min_max(
        Pos2::new(bar_x, bar_bg.bottom() - fill_h),
        Pos2::new(bar_x + bar_w, bar_bg.bottom()),
    );
    painter.rect_filled(fill_rect, Rounding::same(3.0), lufs_color);

    // -14 LUFS broadcast target tick
    let target_norm = (-14.0 + 48.0) / 48.0;
    let target_y = bar_bg.bottom() - target_norm * bar_bg.height();
    painter.line_segment(
        [
            Pos2::new(bar_x - 4.0, target_y),
            Pos2::new(bar_x + bar_w + 4.0, target_y),
        ],
        Stroke::new(1.5_f32, Color32::WHITE),
    );

    painter.text(
        Pos2::new(meter_rect.center().x, rect.bottom() - 3.0),
        egui::Align2::CENTER_BOTTOM,
        format!("{:.1} | {:.1}dB", lufs_integrated, true_peak_db),
        egui::FontId::proportional(9.0),
        TEXT_MUTED,
    );
}
