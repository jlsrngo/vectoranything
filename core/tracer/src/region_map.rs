//! Pure-math spatial Region Map analyzer (16×16 tiles).
//!
//! Classifies raster tiles into semantic streetwear/illustration regions:
//! - [`RegionKind::BgPaper`]: white/near-white paper background including subtle creases/grain
//! - [`RegionKind::FlatFill`]: clean solid flat color fill
//! - [`RegionKind::InkOutline`]: thick dark-neutral ink strokes / solid black fills
//! - [`RegionKind::Halftone`]: isotropic periodic dot grid (screen-print / manga halftone)
//! - [`RegionKind::Hatching`]: anisotropic directional parallel ink lines (comic hatching)
//! - [`RegionKind::DetailText`]: dense multi-directional fine structure / small text / facial detail
//!
//! Every tile retains its raw numerical [`TileStats`] so they can later feed a tiny
//! Colab-trained patch classifier if pure heuristics struggle on ambiguous boundaries.

/// Default tile side length in pixels.
pub const TILE_SIZE: u32 = 16;

/// Semantic region label assigned to each 16×16 tile.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RegionKind {
    BgPaper = 0,
    FlatFill = 1,
    InkOutline = 2,
    Halftone = 3,
    Hatching = 4,
    DetailText = 5,
}

impl RegionKind {
    pub const ALL: [RegionKind; 6] = [
        RegionKind::BgPaper,
        RegionKind::FlatFill,
        RegionKind::InkOutline,
        RegionKind::Halftone,
        RegionKind::Hatching,
        RegionKind::DetailText,
    ];

    pub fn label(self) -> &'static str {
        match self {
            RegionKind::BgPaper => "BgPaper",
            RegionKind::FlatFill => "FlatFill",
            RegionKind::InkOutline => "InkOutline",
            RegionKind::Halftone => "Halftone",
            RegionKind::Hatching => "Hatching",
            RegionKind::DetailText => "DetailText",
        }
    }

    pub fn overlay_rgb(self) -> [u8; 3] {
        match self {
            RegionKind::BgPaper => [210, 210, 210],
            RegionKind::FlatFill => [40, 200, 140],
            RegionKind::InkOutline => [40, 80, 220],
            RegionKind::Halftone => [240, 40, 200],
            RegionKind::Hatching => [250, 140, 20],
            RegionKind::DetailText => [250, 225, 30],
        }
    }
}

/// Extracted signal statistics and classification for a single tile.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TileStats {
    pub mean_luma: f32,
    pub std_luma: f32,
    pub mean_chroma: f32,
    pub dark_ratio: f32,
    pub near_white_ratio: f32,
    pub edge_density: f32,
    pub coherency: f32,
    pub hf_transitions_x: f32,
    pub hf_transitions_y: f32,
    pub dot_isotropy: f32,
    pub kind: RegionKind,
}

/// Aggregate region statistics across an image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegionSummary {
    pub total_tiles: usize,
    pub counts: [usize; 6],
    pub pct: [f32; 6],
    pub has_paper_texture: bool,
    pub has_halftone: bool,
    pub has_hatching: bool,
}

/// Grid of analyzed tile regions covering an RGBA8 image.
#[derive(Debug, Clone, PartialEq)]
pub struct RegionMap {
    pub width: u32,
    pub height: u32,
    pub tile_size: u32,
    pub cols: usize,
    pub rows: usize,
    pub tiles: Vec<TileStats>,
    /// Optional per-pixel semantic class map (`0..=5`, length `width * height`) supplied
    /// by an ONNX `RegionSeg` perception model. `None` for pure-math tile-only maps.
    pub pixel_classes: Option<Vec<u8>>,
}

#[inline]
fn luma_rgb(r: u8, g: u8, b: u8) -> f32 {
    0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32
}

#[inline]
fn chroma_rgb(r: u8, g: u8, b: u8) -> f32 {
    (r.max(g).max(b) - r.min(g).min(b)) as f32
}

fn classify_tile(s: &TileStats) -> RegionKind {
    // 1. White/near-white paper background (tolerates subtle grain and folds).
    if s.near_white_ratio >= 0.85 && s.edge_density < 0.08 && s.dark_ratio < 0.02 {
        return RegionKind::BgPaper;
    }
    // 2. Smooth flat solid fill.
    if s.edge_density < 0.10 && s.std_luma < 14.0 && s.dark_ratio < 0.60 {
        return RegionKind::FlatFill;
    }
    // 3. Isotropic 2D periodic dot grid (screen-print / manga halftone).
    if s.hf_transitions_x >= 0.16
        && s.hf_transitions_y >= 0.16
        && s.dot_isotropy >= 0.50
        && s.coherency < 0.45
        && s.edge_density >= 0.22
    {
        return RegionKind::Halftone;
    }
    // 4. Anisotropic directional parallel ink lines (comic hatching).
    if s.edge_density >= 0.20
        && s.coherency >= 0.52
        && s.hf_transitions_x.max(s.hf_transitions_y) >= 0.14
        && s.dark_ratio >= 0.08
        && s.dark_ratio <= 0.72
    {
        return RegionKind::Hatching;
    }
    // 5. Thick dark ink strokes / solid black fills.
    if (s.dark_ratio >= 0.20 && s.coherency >= 0.35 && s.edge_density < 0.45) || s.dark_ratio >= 0.65
    {
        return RegionKind::InkOutline;
    }
    // 6. Dense multi-directional fine structure / small typography / intricate facial detail.
    if s.edge_density >= 0.22 {
        return RegionKind::DetailText;
    }
    if s.dark_ratio >= 0.45 {
        RegionKind::InkOutline
    } else {
        RegionKind::FlatFill
    }
}

/// Analyzes an RGBA8 buffer on a `16×16` tile grid and returns a [`RegionMap`].
pub fn analyze_regions(rgba: &[u8], width: u32, height: u32) -> RegionMap {
    let ts = TILE_SIZE as usize;
    let w = width as usize;
    let h = height as usize;
    if w == 0 || h == 0 || rgba.len() != w * h * 4 {
        return RegionMap {
            width,
            height,
            tile_size: TILE_SIZE,
            cols: 0,
            rows: 0,
            tiles: Vec::new(),
            pixel_classes: None,
        };
    }

    let cols = w.div_ceil(ts);
    let rows = h.div_ceil(ts);

    // Precompute luma and chroma once for cache-friendly gradients and tile stats.
    let mut luma = vec![0.0f32; w * h];
    let mut chroma = vec![0.0f32; w * h];
    for i in 0..(w * h) {
        let p = i * 4;
        let a = rgba[p + 3];
        if a < 16 {
            luma[i] = 255.0;
            chroma[i] = 0.0;
        } else {
            luma[i] = luma_rgb(rgba[p], rgba[p + 1], rgba[p + 2]);
            chroma[i] = chroma_rgb(rgba[p], rgba[p + 1], rgba[p + 2]);
        }
    }

    let mut tiles = Vec::with_capacity(cols * rows);
    for tr in 0..rows {
        let y0 = tr * ts;
        let y1 = (y0 + ts).min(h);
        for tc in 0..cols {
            let x0 = tc * ts;
            let x1 = (x0 + ts).min(w);
            let tw = x1 - x0;
            let th = y1 - y0;
            let count = (tw * th).max(1) as f32;

            let mut sum_l = 0.0f32;
            let mut sum_l2 = 0.0f32;
            let mut sum_c = 0.0f32;
            let mut dark_cnt = 0u32;
            let mut white_cnt = 0u32;

            // Gradient & structure tensor accumulators.
            let mut edge_cnt = 0u32;
            let mut jxx = 0.0f32;
            let mut jyy = 0.0f32;
            let mut jxy = 0.0f32;

            for y in y0..y1 {
                let row = y * w;
                let ym = y.saturating_sub(1) * w;
                let yp = (y + 1).min(h - 1) * w;
                for x in x0..x1 {
                    let idx = row + x;
                    let lv = luma[idx];
                    let cv = chroma[idx];
                    sum_l += lv;
                    sum_l2 += lv * lv;
                    sum_c += cv;
                    if lv < 75.0 && cv <= 36.0 {
                        dark_cnt += 1;
                    }
                    if lv >= 215.0 && cv <= 22.0 {
                        white_cnt += 1;
                    }

                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(w - 1);
                    let gx = 0.5 * (luma[row + xp] - luma[row + xm]);
                    let gy = 0.5 * (luma[yp + x] - luma[ym + x]);
                    let mag = gx.hypot(gy);
                    if mag >= 35.0 {
                        edge_cnt += 1;
                    }
                    jxx += gx * gx;
                    jyy += gy * gy;
                    jxy += gx * gy;
                }
            }

            let mean_luma = sum_l / count;
            let var_luma = (sum_l2 / count - mean_luma * mean_luma).max(0.0);
            let std_luma = var_luma.sqrt();
            let mean_chroma = sum_c / count;
            let dark_ratio = dark_cnt as f32 / count;
            let near_white_ratio = white_cnt as f32 / count;
            let edge_density = edge_cnt as f32 / count;

            let trace = jxx + jyy;
            let disc = ((jxx - jyy) * (jxx - jyy) + 4.0 * jxy * jxy).sqrt();
            let l1 = 0.5 * (trace + disc);
            let l2 = (0.5 * (trace - disc)).max(0.0);
            let coherency = if l1 + l2 > 1e-3 {
                ((l1 - l2) / (l1 + l2)).clamp(0.0, 1.0)
            } else {
                0.0
            };

            // Sign crossings of (luma - mean_luma) along X and Y, with a small dead-band
            // so subtle JPEG/paper noise never inflates transition rates.
            let deadband = 8.0f32;
            let mut cross_x = 0u32;
            let mut pairs_x = 0u32;
            if tw >= 2 {
                for y in y0..y1 {
                    let row = y * w;
                    let mut prev_sign: i8 = 0;
                    for x in x0..x1 {
                        let d = luma[row + x] - mean_luma;
                        let s: i8 = if d > deadband {
                            1
                        } else if d < -deadband {
                            -1
                        } else {
                            0
                        };
                        if s != 0 {
                            if prev_sign != 0 && s != prev_sign {
                                cross_x += 1;
                            }
                            prev_sign = s;
                        }
                    }
                    pairs_x += (tw - 1) as u32;
                }
            }

            let mut cross_y = 0u32;
            let mut pairs_y = 0u32;
            if th >= 2 {
                for x in x0..x1 {
                    let mut prev_sign: i8 = 0;
                    for y in y0..y1 {
                        let d = luma[y * w + x] - mean_luma;
                        let s: i8 = if d > deadband {
                            1
                        } else if d < -deadband {
                            -1
                        } else {
                            0
                        };
                        if s != 0 {
                            if prev_sign != 0 && s != prev_sign {
                                cross_y += 1;
                            }
                            prev_sign = s;
                        }
                    }
                    pairs_y += (th - 1) as u32;
                }
            }

            let hf_transitions_x = if pairs_x > 0 { cross_x as f32 / pairs_x as f32 } else { 0.0 };
            let hf_transitions_y = if pairs_y > 0 { cross_y as f32 / pairs_y as f32 } else { 0.0 };
            let hi_hf = hf_transitions_x.max(hf_transitions_y);
            let lo_hf = hf_transitions_x.min(hf_transitions_y);
            let dot_isotropy = if hi_hf > 1e-4 { lo_hf / hi_hf } else { 0.0 };

            let mut stats = TileStats {
                mean_luma,
                std_luma,
                mean_chroma,
                dark_ratio,
                near_white_ratio,
                edge_density,
                coherency,
                hf_transitions_x,
                hf_transitions_y,
                dot_isotropy,
                kind: RegionKind::FlatFill,
            };
            stats.kind = classify_tile(&stats);
            tiles.push(stats);
        }
    }

    // Light 1-pass isolated-speck cleanup for Halftone tiles only so real dot patches
    // read cleanly without erasing small text or thin outlines.
    if cols >= 3 && rows >= 3 {
        let orig: Vec<RegionKind> = tiles.iter().map(|t| t.kind).collect();
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                if orig[idx] != RegionKind::Halftone {
                    continue;
                }
                let mut ht_neighbors = 0u32;
                let r0 = r.saturating_sub(1);
                let r1 = (r + 1).min(rows - 1);
                let c0 = c.saturating_sub(1);
                let c1 = (c + 1).min(cols - 1);
                for nr in r0..=r1 {
                    for nc in c0..=c1 {
                        if (nr != r || nc != c) && orig[nr * cols + nc] == RegionKind::Halftone {
                            ht_neighbors += 1;
                        }
                    }
                }
                if ht_neighbors == 0 {
                    tiles[idx].kind = RegionKind::DetailText;
                }
            }
        }
    }

    RegionMap {
        width,
        height,
        tile_size: TILE_SIZE,
        cols,
        rows,
        tiles,
        pixel_classes: None,
    }
}

impl RegionMap {
    /// Builds a [`RegionMap`] from a per-pixel 6-class segmentation map (`0=BgPaper..5=DetailText`),
    /// aggregating each `16×16` tile via majority vote while keeping exact pixel labels.
    pub fn from_pixel_classes(classes: &[u8], width: u32, height: u32) -> RegionMap {
        let ts = TILE_SIZE as usize;
        let w = width as usize;
        let h = height as usize;
        if w == 0 || h == 0 || classes.len() != w * h {
            return RegionMap {
                width,
                height,
                tile_size: TILE_SIZE,
                cols: 0,
                rows: 0,
                tiles: Vec::new(),
                pixel_classes: None,
            };
        }
        let cols = w.div_ceil(ts);
        let rows = h.div_ceil(ts);
        let mut tiles = Vec::with_capacity(cols * rows);
        for tr in 0..rows {
            let y0 = tr * ts;
            let y1 = (y0 + ts).min(h);
            for tc in 0..cols {
                let x0 = tc * ts;
                let x1 = (x0 + ts).min(w);
                let mut hist = [0u32; 6];
                for y in y0..y1 {
                    let row = y * w;
                    for x in x0..x1 {
                        let c = (classes[row + x] as usize).min(5);
                        hist[c] += 1;
                    }
                }
                let best = hist
                    .iter()
                    .enumerate()
                    .max_by_key(|&(_, &cnt)| cnt)
                    .map_or(0, |(idx, _)| idx);
                let kind = RegionKind::ALL[best];
                let count = ((x1 - x0) * (y1 - y0)).max(1) as f32;
                tiles.push(TileStats {
                    mean_luma: if kind == RegionKind::BgPaper { 245.0 } else { 128.0 },
                    std_luma: 0.0,
                    mean_chroma: 0.0,
                    dark_ratio: hist[RegionKind::InkOutline as usize] as f32 / count,
                    near_white_ratio: hist[RegionKind::BgPaper as usize] as f32 / count,
                    edge_density: 0.0,
                    coherency: 0.0,
                    hf_transitions_x: 0.0,
                    hf_transitions_y: 0.0,
                    dot_isotropy: 0.0,
                    kind,
                });
            }
        }
        RegionMap {
            width,
            height,
            tile_size: TILE_SIZE,
            cols,
            rows,
            tiles,
            pixel_classes: Some(classes.to_vec()),
        }
    }

    /// Returns the tile classification at pixel coordinates `(x, y)`.
    pub fn kind_at(&self, x: u32, y: u32) -> Option<RegionKind> {
        if self.cols == 0 || self.rows == 0 {
            return None;
        }
        let tc = (x / self.tile_size) as usize;
        let tr = (y / self.tile_size) as usize;
        self.tiles.get(tr * self.cols + tc).map(|t| t.kind)
    }

    /// Computes tile counts, percentages, and high-level region flags.
    pub fn summary(&self) -> RegionSummary {
        let total = self.tiles.len();
        let mut counts = [0usize; 6];
        let mut bg_with_variance = 0usize;
        for t in &self.tiles {
            counts[t.kind as usize] += 1;
            if t.kind == RegionKind::BgPaper && t.std_luma >= 2.0 {
                bg_with_variance += 1;
            }
        }
        let denom = total.max(1) as f32;
        let mut pct = [0.0f32; 6];
        for i in 0..6 {
            pct[i] = counts[i] as f32 * 100.0 / denom;
        }
        let bg_total = counts[RegionKind::BgPaper as usize];
        let has_paper_texture = bg_total >= 10 && (bg_with_variance as f32 / bg_total.max(1) as f32) >= 0.25;
        let has_halftone = counts[RegionKind::Halftone as usize] >= 4;
        let has_hatching = counts[RegionKind::Hatching as usize] >= 4;

        RegionSummary {
            total_tiles: total,
            counts,
            pct,
            has_paper_texture,
            has_halftone,
            has_hatching,
        }
    }

    /// Renders a color-coded translucent region overlay over `src_rgba` for visual inspection.
    pub fn render_overlay_rgba(&self, src_rgba: &[u8], alpha: f32) -> Vec<u8> {
        let w = self.width as usize;
        let h = self.height as usize;
        if w == 0 || h == 0 || src_rgba.len() != w * h * 4 || self.tiles.is_empty() {
            return src_rgba.to_vec();
        }
        let a = alpha.clamp(0.0, 1.0);
        let ts = self.tile_size as usize;
        let mut out = src_rgba.to_vec();

        for y in 0..h {
            let tr = (y / ts).min(self.rows - 1);
            let row = y * w;
            for x in 0..w {
                let tc = (x / ts).min(self.cols - 1);
                let kind = self.tiles[tr * self.cols + tc].kind;
                let tint = kind.overlay_rgb();
                // Keep BgPaper subtle so creases remain visible underneath.
                let eff_a = if kind == RegionKind::BgPaper { a * 0.45 } else { a };
                let inv = 1.0 - eff_a;
                let p = (row + x) * 4;
                out[p] = (src_rgba[p] as f32 * inv + tint[0] as f32 * eff_a).round().clamp(0.0, 255.0) as u8;
                out[p + 1] = (src_rgba[p + 1] as f32 * inv + tint[1] as f32 * eff_a).round().clamp(0.0, 255.0) as u8;
                out[p + 2] = (src_rgba[p + 2] as f32 * inv + tint[2] as f32 * eff_a).round().clamp(0.0, 255.0) as u8;
                out[p + 3] = 255;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_rgba(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 3]) -> Vec<u8> {
        let mut buf = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                let [r, g, b] = f(x, y);
                buf.extend_from_slice(&[r, g, b, 255]);
            }
        }
        buf
    }

    #[test]
    fn crumpled_white_paper_is_bg_paper() {
        let (w, h) = (128, 128);
        let rgba = make_rgba(w, h, |x, y| {
            let wave = ((x as f32 * 0.08).sin() * 6.0 + (y as f32 * 0.05).cos() * 5.0).round();
            let v = (242.0 + wave).clamp(228.0, 255.0) as u8;
            [v, v, v.saturating_sub(2)]
        });
        let map = analyze_regions(&rgba, w, h);
        let s = map.summary();
        assert!(s.pct[RegionKind::BgPaper as usize] >= 90.0, "got pct={:?}", s.pct);
        assert!(s.has_paper_texture);
    }

    #[test]
    fn flat_color_square_is_flat_fill() {
        let (w, h) = (96, 96);
        let rgba = make_rgba(w, h, |_x, _y| [45, 165, 220]);
        let map = analyze_regions(&rgba, w, h);
        let s = map.summary();
        assert_eq!(s.counts[RegionKind::FlatFill as usize], s.total_tiles);
    }

    #[test]
    fn rotated_halftone_dot_grid_is_halftone() {
        let (w, h) = (128, 128);
        let spacing = 5.0f32;
        let inv_s2 = std::f32::consts::FRAC_1_SQRT_2;
        let rgba = make_rgba(w, h, |x, y| {
            let xf = x as f32 + 0.5;
            let yf = y as f32 + 0.5;
            let u = (xf * inv_s2 - yf * inv_s2) / spacing;
            let v = (xf * inv_s2 + yf * inv_s2) / spacing;
            let du = u - u.round();
            let dv = v - v.round();
            let d = du.hypot(dv) * spacing;
            if d < 1.35 { [18, 18, 18] } else { [248, 248, 248] }
        });
        let map = analyze_regions(&rgba, w, h);
        let s = map.summary();
        assert!(s.pct[RegionKind::Halftone as usize] >= 80.0, "got pct={:?}", s.pct);
        assert!(s.has_halftone);
    }

    #[test]
    fn diagonal_hatching_lines_is_hatching() {
        let (w, h) = (128, 128);
        let rgba = make_rgba(w, h, |x, y| {
            let phase = ((x + y) % 4) as i32;
            if phase == 0 { [20, 20, 20] } else { [245, 245, 245] }
        });
        let map = analyze_regions(&rgba, w, h);
        let s = map.summary();
        assert!(s.pct[RegionKind::Hatching as usize] >= 80.0, "got pct={:?}", s.pct);
        assert!(s.has_hatching);
    }
}
