//! Overlap-blended RGB tiling so super-resolution / denoise models avoid visible seams.

/// Configuration for tile processing.
#[derive(Debug, Clone, Copy)]
pub struct TileConfig {
    pub tile_size: u32,
    pub overlap: u32,
    pub scale: u32,
}

impl Default for TileConfig {
    fn default() -> Self {
        Self {
            tile_size: 192,
            overlap: 16,
            scale: 4,
        }
    }
}

/// Runs `process_tile(tile_rgb, tile_w, tile_h) -> out_rgb` (size `tile_w * scale × tile_h * scale`)
/// across an RGB8 image and blends overlapping margins with linear feather weights.
pub fn process_tiled_rgb<F>(
    src_rgb: &[u8],
    w: u32,
    h: u32,
    cfg: TileConfig,
    mut process_tile: F,
) -> Result<(Vec<u8>, u32, u32), String>
where
    F: FnMut(&[u8], u32, u32) -> Result<Vec<u8>, String>,
{
    let scale = cfg.scale.max(1);
    let tile_size = cfg.tile_size.max(8);
    let overlap = cfg.overlap.min(tile_size / 4);
    let step = tile_size - overlap * 2;
    if w == 0 || h == 0 || src_rgb.len() != (w as usize) * (h as usize) * 3 {
        return Err("Data RGB tidak lengkap untuk tiling.".to_string());
    }

    let out_w = w.checked_mul(scale).ok_or_else(|| "Ukuran output overflow.".to_string())?;
    let out_h = h.checked_mul(scale).ok_or_else(|| "Ukuran output overflow.".to_string())?;
    let out_len = (out_w as usize) * (out_h as usize);
    let mut acc = vec![0.0f32; out_len * 3];
    let mut weight = vec![0.0f32; out_len];

    let x_starts = tile_starts(w, tile_size, step);
    let y_starts = tile_starts(h, tile_size, step);
    let feather = (overlap * scale).max(1) as f32;

    for &ty in &y_starts {
        let th = (h - ty).min(tile_size);
        for &tx in &x_starts {
            let tw = (w - tx).min(tile_size);
            let mut tile = Vec::with_capacity((tw as usize) * (th as usize) * 3);
            for y in ty..ty + th {
                let row_start = ((y * w + tx) as usize) * 3;
                let row_end = row_start + (tw as usize) * 3;
                tile.extend_from_slice(&src_rgb[row_start..row_end]);
            }

            let out_tw = tw * scale;
            let out_th = th * scale;
            let processed = process_tile(&tile, tw, th)?;
            if processed.len() != (out_tw as usize) * (out_th as usize) * 3 {
                return Err("Ukuran tile hasil inferensi tidak sesuai.".to_string());
            }

            let has_left = tx > 0;
            let has_right = tx + tw < w;
            let has_top = ty > 0;
            let has_bottom = ty + th < h;

            for ly in 0..out_th {
                let wy = edge_weight(ly, out_th, feather, has_top, has_bottom);
                let oy = (ty * scale + ly) as usize;
                for lx in 0..out_tw {
                    let wx = edge_weight(lx, out_tw, feather, has_left, has_right);
                    let ww = wx * wy;
                    let ox = (tx * scale + lx) as usize;
                    let dst = oy * (out_w as usize) + ox;
                    let src = ((ly * out_tw + lx) as usize) * 3;
                    acc[dst * 3] += processed[src] as f32 * ww;
                    acc[dst * 3 + 1] += processed[src + 1] as f32 * ww;
                    acc[dst * 3 + 2] += processed[src + 2] as f32 * ww;
                    weight[dst] += ww;
                }
            }
        }
    }

    let mut out = vec![0u8; out_len * 3];
    for i in 0..out_len {
        let inv = if weight[i] > 1e-6 { 1.0 / weight[i] } else { 1.0 };
        out[i * 3] = (acc[i * 3] * inv).round().clamp(0.0, 255.0) as u8;
        out[i * 3 + 1] = (acc[i * 3 + 1] * inv).round().clamp(0.0, 255.0) as u8;
        out[i * 3 + 2] = (acc[i * 3 + 2] * inv).round().clamp(0.0, 255.0) as u8;
    }

    Ok((out, out_w, out_h))
}

fn tile_starts(len: u32, tile: u32, step: u32) -> Vec<u32> {
    if len <= tile {
        return vec![0];
    }
    let mut starts = Vec::new();
    let mut pos = 0u32;
    while pos + tile < len {
        starts.push(pos);
        pos = pos.saturating_add(step.max(1));
    }
    starts.push(len - tile);
    starts
}

fn edge_weight(pos: u32, len: u32, feather: f32, fade_start: bool, fade_end: bool) -> f32 {
    let mut w = 1.0f32;
    if fade_start && (pos as f32) < feather {
        w = w.min((pos as f32 + 0.5) / feather);
    }
    if fade_end {
        let dist = len.saturating_sub(1).saturating_sub(pos) as f32;
        if dist < feather {
            w = w.min((dist + 0.5) / feather);
        }
    }
    w.max(0.01)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_tiling_preserves_pixels() {
        let (w, h) = (64u32, 48u32);
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                rgb.push(((x * 4) % 255) as u8);
                rgb.push(((y * 5) % 255) as u8);
                rgb.push(((x + y) * 2 % 255) as u8);
            }
        }
        let cfg = TileConfig { tile_size: 24, overlap: 4, scale: 1 };
        let (out, ow, oh) = process_tiled_rgb(&rgb, w, h, cfg, |tile, _, _| Ok(tile.to_vec())).unwrap();
        assert_eq!((ow, oh), (w, h));
        assert_eq!(out, rgb);
    }

    #[test]
    fn upscale_2x_tiling_matches_nearest() {
        let (w, h) = (16u32, 16u32);
        let rgb = vec![120u8; (w * h * 3) as usize];
        let cfg = TileConfig { tile_size: 10, overlap: 2, scale: 2 };
        let (out, ow, oh) = process_tiled_rgb(&rgb, w, h, cfg, |tile, tw, th| {
            let mut dst = Vec::with_capacity((tw * 2 * th * 2 * 3) as usize);
            for y in 0..th * 2 {
                for x in 0..tw * 2 {
                    let s = (((y / 2) * tw + (x / 2)) as usize) * 3;
                    dst.extend_from_slice(&tile[s..s + 3]);
                }
            }
            Ok(dst)
        })
        .unwrap();
        assert_eq!((ow, oh), (32, 32));
        assert!(out.iter().all(|&v| v == 120));
    }
}
