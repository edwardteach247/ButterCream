// Ported from the author's own panel (crates/darner-gpu/src/host/blend.rs, their Darner branch).
//! Our F3 panel as the user drew it: two translucent bars over the picture, Windows'
//! own fonts (Segoe UI, and a narrow Bahnschrift where asked for, smoothed), drawn into a premultiplied RGBA picture on the processor and
//! blended over the swap chain's buffer by a small pixel program (the panel of `hud.rs` used to
//! be copied over the picture, which cannot be translucent).

use std::cell::RefCell;

/// How much larger the figures (Bahnschrift) are drawn than the size asked.
pub(crate) const FIGURES: f32 = 1.18;

/// A premultiplied RGBA picture (bytes R, G, B, A).
pub(crate) struct Canvas {
    pub w: u32,
    pub h: u32,
    pub px: Vec<u8>,
    /// The face of the texts from here on.
    pub face: Face,
    /// The layout's scale (pixels a reference unit): figures up to 21 units are drawn larger.
    pub k: f32,
}

/// A text's face: Segoe UI, or Windows' own Bahnschrift, semibold and a little narrow (Segoe UI
/// where Windows has not got it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum Face {
    #[default]
    Plain,
    Names,
}

impl Face {
    /// The name Windows knows it by, and gives back.
    fn name(self) -> &'static str {
        match self {
            Face::Plain => "Verdana",
            Face::Names => "Bahnschrift SemiBold Condensed",
        }
    }
}

/// Horizontal placement of a text.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Align {
    Left,
}

impl Canvas {
    pub fn new(w: u32, h: u32) -> Canvas {
        Canvas {
            w,
            h,
            px: vec![0; (w * h * 4) as usize],
            face: Face::Plain,
            k: 1.0,
        }
    }

    /// `color` at `alpha` over what is there, at one pixel.
    fn put(&mut self, x: i32, y: i32, [r, g, b]: [u8; 3], alpha: f32) {
        if x < 0 || y < 0 || x >= self.w as i32 || y >= self.h as i32 || alpha <= 0.0 {
            return;
        }
        let a = alpha.min(1.0);
        let i = ((y as u32 * self.w + x as u32) * 4) as usize;
        let keep = 1.0 - a;
        let p = &mut self.px[i..i + 4];
        p[0] = (f32::from(r) * a + f32::from(p[0]) * keep).round() as u8;
        p[1] = (f32::from(g) * a + f32::from(p[1]) * keep).round() as u8;
        p[2] = (f32::from(b) * a + f32::from(p[2]) * keep).round() as u8;
        p[3] = (255.0 * a + f32::from(p[3]) * keep).round() as u8;
    }

    /// Fills an axis-aligned rectangle `[x, x + w) × [y, y + h)` in `color` at `alpha`.
    pub fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: [u8; 3], alpha: f32) {
        if w <= 0 || h <= 0 || alpha <= 0.0 {
            return;
        }
        let x0 = x.max(0);
        let y0 = y.max(0);
        let x1 = (x + w).min(self.w as i32);
        let y1 = (y + h).min(self.h as i32);
        for py in y0..y1 {
            for px in x0..x1 {
                self.put(px, py, color, alpha);
            }
        }
    }

    /// Blends a square straight-alpha RGBA sprite (`size x size`) onto the premultiplied canvas.
    pub fn blend_rgba_sprite(&mut self, x0: i32, y0: i32, size: u32, sprite: &[[u8; 4]]) {
        if size == 0 || sprite.len() < (size * size) as usize {
            return;
        }
        for sy in 0..size {
            for sx in 0..size {
                let [r, g, b, a] = sprite[(sy * size + sx) as usize];
                if a > 0 {
                    self.put(x0 + sx as i32, y0 + sy as i32, [r, g, b], f32::from(a) / 255.0);
                }
            }
        }
    }

    /// Anti-aliased filled rounded rectangle using a signed-distance field.
    #[allow(clippy::too_many_arguments)]
    pub fn fill_rounded_rect(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        color: [u8; 3],
        alpha: f32,
    ) {
        if w <= 0.0 || h <= 0.0 || alpha <= 0.0 {
            return;
        }
        let r = radius.max(0.0).min(w * 0.5).min(h * 0.5);
        let hw = w * 0.5;
        let hh = h * 0.5;
        let cx = x + hw;
        let cy = y + hh;
        let x0 = (x.floor() as i32 - 1).max(0);
        let y0 = (y.floor() as i32 - 1).max(0);
        let x1 = ((x + w).ceil() as i32 + 1).min(self.w as i32);
        let y1 = ((y + h).ceil() as i32 + 1).min(self.h as i32);
        for py in y0..y1 {
            let dy = (py as f32 + 0.5 - cy).abs() - (hh - r);
            for px in x0..x1 {
                let dx = (px as f32 + 0.5 - cx).abs() - (hw - r);
                let out = (dx.max(0.0).powi(2) + dy.max(0.0).powi(2)).sqrt();
                let inside = dx.max(dy).min(0.0);
                let d = out + inside - r;
                let cov = (0.5 - d).clamp(0.0, 1.0);
                if cov > 0.0 {
                    self.put(px, py, color, alpha * cov);
                }
            }
        }
    }

    /// Anti-aliased rounded rectangle hairline outline.
    #[allow(clippy::too_many_arguments)]
    pub fn stroke_rounded_rect(
        &mut self,
        x: f32,
        y: f32,
        w: f32,
        h: f32,
        radius: f32,
        thickness: f32,
        color: [u8; 3],
        alpha: f32,
    ) {
        if w <= 0.0 || h <= 0.0 || thickness <= 0.0 || alpha <= 0.0 {
            return;
        }
        let r = radius.max(0.0).min(w * 0.5).min(h * 0.5);
        let half_t = thickness * 0.5;
        let hw = w * 0.5;
        let hh = h * 0.5;
        let cx = x + hw;
        let cy = y + hh;
        let x0 = (x.floor() as i32 - 1).max(0);
        let y0 = (y.floor() as i32 - 1).max(0);
        let x1 = ((x + w).ceil() as i32 + 1).min(self.w as i32);
        let y1 = ((y + h).ceil() as i32 + 1).min(self.h as i32);
        for py in y0..y1 {
            let dy = (py as f32 + 0.5 - cy).abs() - (hh - r);
            for px in x0..x1 {
                let dx = (px as f32 + 0.5 - cx).abs() - (hw - r);
                let out = (dx.max(0.0).powi(2) + dy.max(0.0).powi(2)).sqrt();
                let inside = dx.max(dy).min(0.0);
                let d = (out + inside - r).abs() - half_t;
                let cov = (0.5 - d).clamp(0.0, 1.0);
                if cov > 0.0 {
                    self.put(px, py, color, alpha * cov);
                }
            }
        }
    }

    /// Anti-aliased filled circle (for compact legend dots & spike indicators).
    pub fn fill_circle(&mut self, cx: f32, cy: f32, r: f32, color: [u8; 3], alpha: f32) {
        if r <= 0.0 || alpha <= 0.0 {
            return;
        }
        let x0 = ((cx - r).floor() as i32 - 1).max(0);
        let y0 = ((cy - r).floor() as i32 - 1).max(0);
        let x1 = ((cx + r).ceil() as i32 + 1).min(self.w as i32);
        let y1 = ((cy + r).ceil() as i32 + 1).min(self.h as i32);
        for py in y0..y1 {
            let dy = py as f32 + 0.5 - cy;
            for px in x0..x1 {
                let dx = px as f32 + 0.5 - cx;
                let d = (dx * dx + dy * dy).sqrt() - r;
                let cov = (0.5 - d).clamp(0.0, 1.0);
                if cov > 0.0 {
                    self.put(px, py, color, alpha * cov);
                }
            }
        }
    }

    /// Horizontal dashed guide line inside `[x0, x1)` at row `y`.
    #[allow(clippy::too_many_arguments)]
    pub fn fill_hline_dashed(
        &mut self,
        x0: i32,
        x1: i32,
        y: i32,
        thick: i32,
        dash: i32,
        gap: i32,
        color: [u8; 3],
        alpha: f32,
    ) {
        if x1 <= x0 || thick <= 0 || alpha <= 0.0 {
            return;
        }
        let period = (dash + gap).max(1);
        let mut x = x0;
        while x < x1 {
            let end = (x + dash.max(1)).min(x1);
            self.fill_rect(x, y, end - x, thick, color, alpha);
            x += period;
        }
    }

    /// Measures the drawn advance width of `text` without modifying pixels.
    pub fn measure(&self, size: f32, weight: i32, text: &str) -> f32 {
        let size = if weight >= 600 && size <= 18.0 * self.k {
            size * FIGURES
        } else {
            size
        };
        GDI.with(|g| {
            let mut g = g.borrow_mut();
            let g = g.get_or_insert_with(Gdi::new);
            g.choose(if weight >= 600 { Face::Names } else { self.face });
            g.cached(size, weight, text).map_or(0.0, |found| found.0 as f32)
        })
    }

    /// Draws `text` right-aligned so its right edge lands at `right_x`; returns its width.
    #[allow(clippy::too_many_arguments)]
    pub fn text_right(
        &mut self,
        right_x: f32,
        y: f32,
        size: f32,
        weight: i32,
        color: [u8; 3],
        alpha: f32,
        text: &str,
    ) -> f32 {
        let w = self.measure(size, weight, text);
        self.text(right_x - w, y, size, weight, color, alpha, Align::Left, text)
    }

    /// Blends the cached `src` canvas over `self` at `(0, 0)` (used for background tint composition).
    pub fn composite_over(&mut self, src: &Canvas) {
        let rows = self.h.min(src.h);
        let cols = self.w.min(src.w);
        for y in 0..rows {
            let dst_off = (y * self.w * 4) as usize;
            let src_off = (y * src.w * 4) as usize;
            let len = (cols * 4) as usize;
            for (d, s) in self.px[dst_off..dst_off + len]
                .chunks_exact_mut(4)
                .zip(src.px[src_off..src_off + len].chunks_exact(4))
            {
                let a = f32::from(s[3]) / 255.0;
                if a > 0.0 {
                    let keep = 1.0 - a;
                    d[0] = (f32::from(s[0]) + f32::from(d[0]) * keep).round().min(255.0) as u8;
                    d[1] = (f32::from(s[1]) + f32::from(d[1]) * keep).round().min(255.0) as u8;
                    d[2] = (f32::from(s[2]) + f32::from(d[2]) * keep).round().min(255.0) as u8;
                    d[3] = (f32::from(s[3]) + f32::from(d[3]) * keep).round().min(255.0) as u8;
                }
            }
        }
    }

    /// `text` in Segoe UI of `size` pixels and `weight` (400 normal, 600 semibold, 700 bold),
    /// its cell's top at `y`; returns its width.
    #[allow(clippy::too_many_arguments)]
    pub fn text(
        &mut self,
        x: f32,
        y: f32,
        size: f32,
        weight: i32,
        color: [u8; 3],
        alpha: f32,
        align: Align,
        text: &str,
    ) -> f32 {
        // (Bahnschrift's condensed figures look smaller than Verdana's labels at one size.)
        let size = if weight >= 600 && size <= 18.0 * self.k {
            size * FIGURES
        } else {
            size
        };
        let Some(found) = GDI.with(|g| {
            let mut g = g.borrow_mut();
            let g = g.get_or_insert_with(Gdi::new);
            // (As the settings menu: figures and headings in Bahnschrift, the rest in Verdana.)
            g.choose(if weight >= 600 {
                Face::Names
            } else {
                self.face
            });
            g.cached(size, weight, text)
        }) else {
            return 0.0;
        };
        let (w, h, mask) = (found.0, found.1, &found.2);
        let x0 = match align {
            Align::Left => x,
        }
        .round() as i32;
        // (Bahnschrift's letters sit higher in their cell: the same middle as Segoe UI's.)
        let lower = if narrow_here(if weight >= 600 {
            Face::Names
        } else {
            self.face
        }) {
            size * 0.08
        } else {
            0.0
        };
        let y0 = (y + lower).round() as i32;
        // A dark halo first (below and to the right, and a lighter one on the other sides), so that
        // small text reads over a bright picture and over a grey one (no backdrop).
        let off = (size / 14.0).round().max(1.0) as i32;
        for (dx, dy, c, a) in [
            (off, off, [0u8, 0, 0], 0.80 * alpha),
            (off, 0, [0u8, 0, 0], 0.55 * alpha),
            (0, off, [0u8, 0, 0], 0.55 * alpha),
            (-off, 0, [0u8, 0, 0], 0.30 * alpha),
            (0, -off, [0u8, 0, 0], 0.30 * alpha),
            (0, 0, color, alpha),
        ] {
            for yy in 0..h {
                for xx in 0..w {
                    let m = mask[(yy * w + xx) as usize];
                    if m > 0 {
                        self.put(
                            x0 + xx as i32 + dx,
                            y0 + yy as i32 + dy,
                            c,
                            a * f32::from(m) / 255.0,
                        );
                    }
                }
            }
        }
        w as f32
    }
}

/// Whether this thread's GDI draws `face` in one of Bahnschrift's.
fn narrow_here(face: Face) -> bool {
    face != Face::Plain
        && GDI.with(|g| {
            g.borrow()
                .as_ref()
                .is_some_and(|g| g.found.get(&face) == Some(&true))
        })
}

fn is_digit(unit: u16) -> bool {
    (u16::from(b'0')..=u16::from(b'9')).contains(&unit)
}

/// Whether a text is laid out digit by digit: Segoe UI's semibold digits differ in width (its
/// regular and bold ones do not). (Not with a surrogate pair, which must not be split.)
fn tabular(weight: i32, wide: &[u16]) -> bool {
    weight == 600
        && wide.iter().any(|&u| is_digit(u))
        && !wide.iter().any(|u| (0xD800..0xE000).contains(u))
}

thread_local! {
    static GDI: RefCell<Option<Gdi>> = const { RefCell::new(None) };
}

const MAX_CACHE_ENTRIES: usize = 2000;

/// Evicts the oldest half of a tick-stamped cache when full (`51-larp-battlemage b1db1aa`).
fn evict_oldest_half<K: Eq + std::hash::Hash + Clone, V>(
    cache: &mut std::collections::HashMap<K, (u64, V)>,
    max_entries: usize,
) {
    let keep = max_entries / 2;
    if cache.len() <= keep {
        return;
    }
    let mut stamps: Vec<u64> = cache.values().map(|(tick, _)| *tick).collect();
    let drop_count = stamps.len() - keep;
    let (_, &mut cutoff, _) = stamps.select_nth_unstable(drop_count);
    cache.retain(|_, (tick, _)| *tick >= cutoff);
    if cache.len() > keep {
        let extra = cache.len() - keep;
        let tied: Vec<K> = cache
            .iter()
            .filter_map(|(k, (tick, _))| (*tick == cutoff).then(|| k.clone()))
            .take(extra)
            .collect();
        for k in tied {
            cache.remove(&k);
        }
    }
}

/// A memory device context with a 32-bit picture to draw text into, and the fonts made so far.
struct Gdi {
    dc: windows_sys::Win32::Graphics::Gdi::HDC,
    bits: *mut u8,
    bitmap: windows_sys::Win32::Graphics::Gdi::HBITMAP,
    orig_bitmap: windows_sys::Win32::Graphics::Gdi::HGDIOBJ,
    orig_font: windows_sys::Win32::Graphics::Gdi::HGDIOBJ,
    bw: u32,
    bh: u32,
    fonts: Vec<((Face, u32, i32), windows_sys::Win32::Graphics::Gdi::HFONT)>,
    /// The face of the texts now, and which of the narrow ones Windows has (each asked once).
    face: Face,
    found: std::collections::HashMap<Face, bool>,
    cache_clock: u64,
    /// Bounded cache of `(last_used_tick, mask)` (capped at [`MAX_CACHE_ENTRIES`]).
    cache: std::collections::HashMap<(Face, u32, i32, String), (u64, std::rc::Rc<(u32, u32, Vec<u8>)>)>,
}

impl Drop for Gdi {
    /// Deselects our bitmap and font before deleting GDI objects, then deletes the DC last.
    fn drop(&mut self) {
        use windows_sys::Win32::Graphics::Gdi::{DeleteDC, DeleteObject, SelectObject};
        // SAFETY: stock objects are restored prior to deleting our GDI bitmap/fonts and memory DC.
        unsafe {
            if !self.dc.is_null() {
                if !self.orig_bitmap.is_null() {
                    SelectObject(self.dc, self.orig_bitmap);
                }
                if !self.orig_font.is_null() {
                    SelectObject(self.dc, self.orig_font);
                }
            }
            if !self.bitmap.is_null() {
                DeleteObject(self.bitmap);
            }
            for &(_, font) in &self.fonts {
                if !font.is_null() {
                    DeleteObject(font);
                }
            }
            if !self.dc.is_null() {
                DeleteDC(self.dc);
            }
        }
    }
}

impl Gdi {
    fn new() -> Gdi {
        use windows_sys::Win32::Graphics::Gdi::*;
        let (bw, bh) = (4096u32, 512u32);
        // SAFETY: a memory DC and a DIB section of our own, selected into it for the run.
        unsafe {
            let dc = CreateCompatibleDC(std::ptr::null_mut());
            let mut bi: BITMAPINFO = std::mem::zeroed();
            bi.bmiHeader.biSize = size_of::<BITMAPINFOHEADER>() as u32;
            bi.bmiHeader.biWidth = bw as i32;
            bi.bmiHeader.biHeight = -(bh as i32);
            bi.bmiHeader.biPlanes = 1;
            bi.bmiHeader.biBitCount = 32;
            bi.bmiHeader.biCompression = BI_RGB;
            let mut bits = std::ptr::null_mut();
            let bmp = CreateDIBSection(dc, &bi, DIB_RGB_COLORS, &mut bits, std::ptr::null_mut(), 0);
            let orig_bitmap = if !dc.is_null() && !bmp.is_null() {
                SelectObject(dc, bmp)
            } else {
                std::ptr::null_mut()
            };
            SetBkMode(dc, TRANSPARENT as i32);
            SetTextColor(dc, 0x00FF_FFFF);
            Gdi {
                dc,
                bits: bits.cast(),
                bitmap: bmp,
                orig_bitmap,
                orig_font: std::ptr::null_mut(),
                bw,
                bh,
                fonts: Vec::new(),
                face: Face::Plain,
                found: std::collections::HashMap::new(),
                cache_clock: 0,
                cache: std::collections::HashMap::new(),
            }
        }
    }

    /// The face for the texts from here on: `face` if Windows gives it (it gives another for a
    /// name it has not got, which is asked back), else Segoe UI.
    fn choose(&mut self, face: Face) {
        use windows_sys::Win32::Graphics::Gdi::GetTextFaceW;
        if face != Face::Plain && !self.found.contains_key(&face) {
            self.face = face;
            self.font(20.0, 400);
            let mut name = [0u16; 64];
            // SAFETY: our DC, with the font just selected; the buffer and its length.
            let n = unsafe { GetTextFaceW(self.dc, name.len() as i32, name.as_mut_ptr()) };
            let got = String::from_utf16_lossy(&name[..(n.max(0) as usize).min(name.len())]);
            self.found
                .insert(face, got.trim_end_matches('\0') == face.name());
        }
        let here = self.found.get(&face) == Some(&true);
        self.face = if here { face } else { Face::Plain };
    }

    fn font(&mut self, size: f32, weight: i32) {
        use windows_sys::Win32::Graphics::Gdi::*;
        let key = (self.face, size.round() as u32, weight);
        let font = match self.fonts.iter().find(|f| f.0 == key) {
            Some(f) => f.1,
            None => {
                let face: Vec<u16> = self.face.name().encode_utf16().chain([0]).collect();
                // SAFETY: a plain font creation; kept for the run.
                let f = unsafe {
                    CreateFontW(
                        -(key.1 as i32),
                        0,
                        0,
                        0,
                        weight,
                        0,
                        0,
                        0,
                        u32::from(DEFAULT_CHARSET),
                        u32::from(OUT_TT_PRECIS),
                        u32::from(CLIP_DEFAULT_PRECIS),
                        u32::from(ANTIALIASED_QUALITY),
                        u32::from(VARIABLE_PITCH | FF_SWISS),
                        face.as_ptr(),
                    )
                };
                self.fonts.push((key, f));
                f
            }
        };
        if self.dc.is_null() || font.is_null() {
            return;
        }
        // SAFETY: our DC and font; preserve the initial stock font for `Drop`.
        let prev = unsafe { SelectObject(self.dc, font) };
        if self.orig_font.is_null() {
            self.orig_font = prev;
        }
    }

    /// How many times as large a text of `size` is drawn before it is brought down: GDI fits
    /// small letters to the pixels, which opened holes in words ("Tem p"); drawn large and
    /// averaged down they keep their shapes. Less for a text too tall for the picture.
    fn times(&self, size: f32) -> u32 {
        (self.bh / (size.round().max(1.0) as u32 * 2)).clamp(1, 4)
    }

    /// Where each character of `wide` goes in the font selected when every digit takes the same
    /// room (a narrower one in its middle), and the whole width: a live figure
    /// keeps its size and place as it changes.
    fn places(&self, wide: &[u16]) -> (Vec<i32>, u32) {
        use windows_sys::Win32::Graphics::Gdi::GetTextExtentPoint32W;
        let width = |unit: u16| {
            let mut sz = windows_sys::Win32::Foundation::SIZE::default();
            // SAFETY: our DC; one character.
            unsafe { GetTextExtentPoint32W(self.dc, &unit, 1, &mut sz) };
            sz.cx.max(0)
        };
        let cell = (u16::from(b'0')..=u16::from(b'9'))
            .map(width)
            .max()
            .unwrap_or(0);
        let mut x = 0;
        let places = wide
            .iter()
            .map(|&unit| {
                let own = width(unit);
                let room = if is_digit(unit) { cell } else { own };
                let at = x + (room - own) / 2;
                x += room;
                at
            })
            .collect();
        (places, x.max(0) as u32)
    }

    /// [`Gdi::draw`], kept: a text drawn before is not drawn again.
    fn cached(
        &mut self,
        size: f32,
        weight: i32,
        text: &str,
    ) -> Option<std::rc::Rc<(u32, u32, Vec<u8>)>> {
        let key = (
            self.face,
            (size * 4.0).round() as u32,
            weight,
            text.to_owned(),
        );
        self.cache_clock = self.cache_clock.wrapping_add(1);
        let tick = self.cache_clock;
        if let Some((used_at, found)) = self.cache.get_mut(&key) {
            *used_at = tick;
            return Some(found.clone());
        }
        if self.cache.len() >= MAX_CACHE_ENTRIES {
            evict_oldest_half(&mut self.cache, MAX_CACHE_ENTRIES);
        }
        let made = std::rc::Rc::new(self.draw(size, weight, text)?);
        self.cache.insert(key, (tick, made.clone()));
        Some(made)
    }

    /// The text's coverage, one byte a pixel: (width, height, mask).
    fn draw(&mut self, size: f32, weight: i32, text: &str) -> Option<(u32, u32, Vec<u8>)> {
        use windows_sys::Win32::Graphics::Gdi::*;
        if self.dc.is_null() || self.bits.is_null() || text.is_empty() {
            return None;
        }
        let times = self.times(size);
        self.font(size.round() * times as f32, weight);
        let wide: Vec<u16> = text.encode_utf16().collect();
        let mut sz = windows_sys::Win32::Foundation::SIZE::default();
        // SAFETY: our DC, its DIB's memory (bw x bh x 4 bytes), the string and its length.
        unsafe {
            GetTextExtentPoint32W(self.dc, wide.as_ptr(), wide.len() as i32, &mut sz);
            let places =
                (self.face == Face::Plain && tabular(weight, &wide)).then(|| self.places(&wide));
            if let Some((_, total)) = &places {
                sz.cx = *total as i32;
            }
            // The picture's size once brought down (a little room right and under for what
            // reaches past the text's own), and the large one that gives it.
            let (w, h) = (
                ((sz.cx.max(1) as u32).div_ceil(times) + 4).min(self.bw / times),
                ((sz.cy.max(1) as u32).div_ceil(times) + 2).min(self.bh / times),
            );
            let (lw, lh) = (w * times, h * times);
            for row in 0..lh {
                std::ptr::write_bytes(
                    self.bits.add((row * self.bw * 4) as usize),
                    0,
                    (lw * 4) as usize,
                );
            }
            if let Some((places, _)) = &places {
                for (unit, &at) in wide.iter().zip(places) {
                    TextOutW(self.dc, at, 0, unit, 1);
                }
            } else {
                TextOutW(self.dc, 0, 0, wide.as_ptr(), wide.len() as i32);
            }
            GdiFlush();
            let mut sum = vec![0u32; (w * h) as usize];
            for row in 0..lh {
                for col in 0..lw {
                    let p = self.bits.add(((row * self.bw + col) * 4) as usize);
                    let cover = (*p).max(*p.add(1)).max(*p.add(2));
                    sum[((row / times) * w + col / times) as usize] += u32::from(cover);
                }
            }
            // (Thin strokes averaged down look faint: lifted a little.)
            let whole = (times * times * 255) as f32;
            let mask = sum
                .iter()
                .map(|&v| ((v as f32 / whole).powf(0.8) * 255.0).round() as u8)
                .collect();
            Some((w, h, mask))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glyph_cache_half_aging_evicts_oldest_half_and_retains_recent() {
        let mut cache = std::collections::HashMap::new();
        for i in 0..MAX_CACHE_ENTRIES {
            cache.insert(i, (i as u64 + 1, i));
        }
        // Refresh the oldest entry so it survives eviction.
        cache.get_mut(&0).unwrap().0 = MAX_CACHE_ENTRIES as u64 + 10;
        evict_oldest_half(&mut cache, MAX_CACHE_ENTRIES);
        assert_eq!(cache.len(), MAX_CACHE_ENTRIES / 2);
        assert!(cache.contains_key(&0), "refreshed entry must survive");
        assert!(!cache.contains_key(&1), "oldest untouched entry must be evicted");
        assert!(cache.contains_key(&(MAX_CACHE_ENTRIES - 1)), "newest entry must survive");
    }
}
