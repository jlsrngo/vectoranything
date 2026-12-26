/// Errors decoding or tracing a raster.
#[derive(Debug, thiserror::Error)]
pub enum TraceError {
    #[error("could not decode image: {0}")]
    Decode(String),
    #[error("image is empty")]
    Empty,
    #[error("the image is {width} × {height} pixels, more than Image Trace takes ({max} megapixels)")]
    TooLarge { width: u32, height: u32, max: u64 },
    #[error("this isn't a flat-colour logo ({:.0}% of its solid areas match a few flat colours), so Flat Logo mode would turn its gradients into patches: use Color mode instead", (.fraction * 100.0).floor())]
    NotFlat { fraction: f64 },
    #[error("\"{0}\" is not a colour: write it as #rrggbb")]
    BadPalette(String),
    #[error(
        "this trace would make more than {max} anchor points, more than the document can show smoothly: raise Noise, lower Paths or Colors, or pick a lower-fidelity preset"
    )]
    TooComplex { max: usize },
    /// The caller of [`crate::trace_watched`] stopped the trace.
    #[error("the trace was cancelled")]
    Cancelled,
}

/// The most pixels an image to trace may have (64 megapixels: 256 MB decoded).
pub const MAX_PIXELS: u64 = 64 << 20;

/// The most pixels an image may have for [`Raster::decode_to_fit`] to decode it and scale it down.
pub const MAX_SOURCE_PIXELS: u64 = 192 << 20;

/// The largest size with `w : h`'s aspect of at most `max` pixels (each side at least 1).
pub fn fit_size(w: u32, h: u32, max: u64) -> (u32, u32) {
    let pixels = u64::from(w) * u64::from(h);
    if pixels <= max || pixels == 0 {
        return (w, h);
    }
    let k = (max as f64 / pixels as f64).sqrt();
    let side = |v: u32| ((f64::from(v) * k).floor() as u32).clamp(1, v);
    let (mut nw, mut nh) = (side(w), side(h));
    if u64::from(nw) * u64::from(nh) > max {
        if nw >= nh {
            nw = u32::try_from(max / u64::from(nh)).unwrap_or(nw).clamp(1, nw);
        } else {
            nh = u32::try_from(max / u64::from(nw)).unwrap_or(nh).clamp(1, nh);
        }
    }
    (nw, nh)
}

/// Reduces RGBA8 `rgba` from `w × h` to `nw × nh` via alpha-weighted box filtering.
pub(crate) fn box_reduced(rgba: &[u8], w: u32, h: u32, nw: u32, nh: u32) -> Vec<u8> {
    let span = |i: u32, n: u32, of: u32| {
        let at = |i: u32| usize::try_from(u64::from(i) * u64::from(of) / u64::from(n.max(1))).unwrap_or(usize::MAX);
        let start = at(i);
        start..at(i + 1).max(start + 1)
    };
    let mut out = Vec::with_capacity(nw as usize * nh as usize * 4);
    const COLUMNS: usize = 1024;
    let mut sums = vec![[0u64; 7]; (nw as usize).min(COLUMNS)];
    let row_len = w as usize * 4;
    for ty in 0..nh {
        let rows = span(ty, nh, h);
        for start in (0..nw as usize).step_by(COLUMNS) {
            let len = sums.len().min(nw as usize - start);
            let sums = &mut sums[..len];
            sums.fill([0; 7]);
            for y in rows.clone() {
                let Some(row) = rgba.get(y * row_len..(y + 1) * row_len) else { break };
                for (dx, s) in sums.iter_mut().enumerate() {
                    let c = span((start + dx) as u32, nw, w);
                    let px = row.get(c.start * 4..c.end * 4).unwrap_or_default();
                    for &[r, g, b, a] in px.as_chunks::<4>().0 {
                        let a64 = u64::from(a);
                        s[0] += u64::from(r) * a64;
                        s[1] += u64::from(g) * a64;
                        s[2] += u64::from(b) * a64;
                        s[3] += a64;
                        s[4] += u64::from(r);
                        s[5] += u64::from(g);
                        s[6] += u64::from(b);
                    }
                }
            }
            for (dx, s) in sums.iter().enumerate() {
                let c = span((start + dx) as u32, nw, w);
                let count = (rows.len() * c.len()).max(1) as u64;
                let mean = |v: u64, n: u64| u8::try_from((v + n / 2) / n).unwrap_or(u8::MAX);
                if s[3] == 0 {
                    out.extend_from_slice(&[mean(s[4], count), mean(s[5], count), mean(s[6], count), 0]);
                } else {
                    out.extend_from_slice(&[mean(s[0], s[3]), mean(s[1], s[3]), mean(s[2], s[3]), mean(s[3], count)]);
                }
            }
        }
    }
    out
}

/// An RGBA8 raster (row-major, top row first).
#[derive(Clone, Debug, PartialEq)]
pub struct Raster {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Raster {
    pub fn new(width: u32, height: u32, rgba: Vec<u8>) -> Result<Self, TraceError> {
        let want = (width as usize).checked_mul(height as usize).and_then(|n| n.checked_mul(4));
        if want != Some(rgba.len()) {
            return Err(TraceError::Decode(format!(
                "{} bytes of RGBA data for a {width} × {height} image",
                rgba.len()
            )));
        }
        Ok(Self { width, height, rgba })
    }

    pub fn from_fn(width: u32, height: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> Self {
        let mut rgba = Vec::with_capacity(width as usize * height as usize * 4);
        for y in 0..height {
            for x in 0..width {
                rgba.extend_from_slice(&f(x, y));
            }
        }
        Self { width, height, rgba }
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, TraceError> {
        let img = image::load_from_memory(bytes).map_err(|e| TraceError::Decode(e.to_string()))?;
        let (w, h) = (img.width(), img.height());
        if w == 0 || h == 0 {
            return Err(TraceError::Empty);
        }
        if u64::from(w) * u64::from(h) > MAX_PIXELS {
            return Err(TraceError::TooLarge { width: w, height: h, max: MAX_PIXELS >> 20 });
        }
        Ok(Self { width: w, height: h, rgba: img.into_rgba8().into_raw() })
    }

    pub fn decode_to_fit(bytes: &[u8]) -> Result<Self, TraceError> {
        let img = image::load_from_memory(bytes).map_err(|e| TraceError::Decode(e.to_string()))?;
        let (w, h) = (img.width(), img.height());
        if w == 0 || h == 0 {
            return Err(TraceError::Empty);
        }
        if u64::from(w) * u64::from(h) > MAX_SOURCE_PIXELS {
            return Err(TraceError::TooLarge { width: w, height: h, max: MAX_SOURCE_PIXELS >> 20 });
        }
        let r = Self { width: w, height: h, rgba: img.into_rgba8().into_raw() };
        if u64::from(w) * u64::from(h) <= MAX_PIXELS {
            Ok(r)
        } else {
            Ok(Self::fitted(&r, MAX_PIXELS))
        }
    }

    pub fn fitted(img: &Self, max: u64) -> Self {
        let (nw, nh) = fit_size(img.width, img.height, max);
        Self { width: nw, height: nh, rgba: box_reduced(&img.rgba, img.width, img.height, nw, nh) }
    }

    pub fn pixel(&self, x: u32, y: u32) -> [u8; 4] {
        if x >= self.width || y >= self.height {
            return [0; 4];
        }
        let i = (y as usize * self.width as usize + x as usize) * 4;
        match self.rgba.get(i..i + 4) {
            Some(&[r, g, b, a]) => [r, g, b, a],
            _ => [0; 4],
        }
    }
}
