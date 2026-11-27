//! Software rendering: rasterize the current sim state to an RGBA buffer and encode PNG.
//!
//! Used for headless screenshots (M3), video frames, and as the drawing primitive for the
//! live viewer. Layered bottom-to-top so structure reads clearly:
//!   0. sense "shadow"  - off-black/grey dots under everything; depth scales with perception
//!      so the collective sense footprint reads as a dark shadow shaped by the senses.
//!   1. matter          - colored by an HSL palette over type.
//!   2. motor neurons   - clearly distinct from matter: a bright near-white core with a halo
//!      ring in the target hue; radius PULSES with firing (modulation). No orientation.
//!   3. brains          - a distinct shape (gold hexagon) on the top layer, alive only.

use crate::particle::Category;
use crate::sim::Sim;
use image::{Rgba, RgbaImage};

/// HSL (h in [0,1), s,l in [0,1]) -> RGB bytes.
pub fn hsl_to_rgb(h: f32, s: f32, l: f32) -> [u8; 3] {
    let hue = (h % 1.0 + 1.0) % 1.0 * 6.0;
    let c = (1.0 - (2.0 * l - 1.0).abs()) * s;
    let x = c * (1.0 - (hue % 2.0 - 1.0).abs());
    let m = l - c / 2.0;
    let (r, g, b) = match hue as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    [
        ((r + m) * 255.0).round().clamp(0.0, 255.0) as u8,
        ((g + m) * 255.0).round().clamp(0.0, 255.0) as u8,
        ((b + m) * 255.0).round().clamp(0.0, 255.0) as u8,
    ]
}

/// Matter color for a type index (evenly spaced hues around the wheel).
#[inline]
pub fn matter_color(t: u32, num_types: u32) -> [u8; 3] {
    hsl_to_rgb(t as f32 / num_types.max(1) as f32, 0.75, 0.55)
}

/// Alpha-over blend of color `c` at alpha `a` onto pixel (x,y).
fn blend(img: &mut RgbaImage, x: u32, y: u32, c: [u8; 3], a: u8) {
    let p = img.get_pixel(x, y);
    let ia = a as f32 / 255.0;
    let na = 1.0 - ia;
    let nr = (c[0] as f32 * ia + p[0] as f32 * na) as u8;
    let ng = (c[1] as f32 * ia + p[1] as f32 * na) as u8;
    let nb = (c[2] as f32 * ia + p[2] as f32 * na) as u8;
    img.put_pixel(x, y, Rgba([nr, ng, nb, 255]));
}

/// Alpha-over a single filled circle of radius `r` centered at (cx,cy).
fn fill_dot(img: &mut RgbaImage, w: u32, h: u32, cx: i32, cy: i32, r: i32, c: [u8; 3], a: u8) {
    if r <= 0 {
        return;
    }
    let r2 = r * r;
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy > r2 {
                continue;
            }
            let x = cx + dx;
            let y = cy + dy;
            if (0..w as i32).contains(&x) && (0..h as i32).contains(&y) {
                blend(img, x as u32, y as u32, c, a);
            }
        }
    }
}

/// Alpha-over an annulus (ring outline): pixels whose distance from center lies in [r-t, r+t].
fn ring(img: &mut RgbaImage, w: u32, h: u32, cx: i32, cy: i32, r: i32, t: i32, c: [u8; 3], a: u8) {
    let lo = (r - t).max(0);
    let hi = r + t;
    for dy in -hi..=hi {
        for dx in -hi..=hi {
            let d2 = dx * dx + dy * dy;
            if d2 < lo * lo || d2 > hi * hi {
                continue;
            }
            let x = cx + dx;
            let y = cy + dy;
            if (0..w as i32).contains(&x) && (0..h as i32).contains(&y) {
                blend(img, x as u32, y as u32, c, a);
            }
        }
    }
}

/// Alpha-over a filled flat-top regular hexagon of radius `r` centered at (cx,cy).
fn hexagon(img: &mut RgbaImage, w: u32, h: u32, cx: i32, cy: i32, r: i32, c: [u8; 3], a: u8) {
    let verts: [(i32, i32); 6] = [
        (cx + r, cy),
        (cx + r / 2, cy - r),
        (cx - r / 2, cy - r),
        (cx - r, cy),
        (cx - r / 2, cy + r),
        (cx + r / 2, cy + r),
    ];
    for dy in -r..=r {
        for dx in -r..=r {
            let x = cx + dx;
            let y = cy + dy;
            if !(0..w as i32).contains(&x) || !(0..h as i32).contains(&y) {
                continue;
            }
            if point_in_convex(x, y, &verts) {
                blend(img, x as u32, y as u32, c, a);
            }
        }
    }
}

/// Ray-casting parity test: true if (x,y) is inside the convex hexagon `v`.
fn point_in_convex(x: i32, y: i32, v: &[(i32, i32); 6]) -> bool {
    let mut sign = 0;
    for i in 0..6 {
        let (x1, y1) = v[i];
        let (x2, y2) = v[(i + 1) % 6];
        let cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1);
        if cross > 0 {
            sign |= 1;
        } else if cross < 0 {
            sign |= 2;
        }
    }
    sign != 3 // both signs seen -> outside
}

impl Sim {
    /// Pixels per sim-unit for rendered output (1 = one pixel per unit).
    pub fn render_scale(&self) -> f32 {
        1.0
    }

    /// Render the current state to an RGBA buffer. Returns (bytes, width, height).
    pub fn render_rgba(&self) -> (Vec<u8>, u32, u32) {
        self.render_rgba_scaled(self.render_scale())
    }

    /// Render at an explicit pixels-per-sim-unit scale. The headless pipeline uses
    /// `render_scale()`; the viewer passes a smaller value to keep per-frame PNG
    /// encoding cheap.
    pub fn render_rgba_scaled(&self, scale: f32) -> (Vec<u8>, u32, u32) {
        // Round up to even so the buffer is always valid for libx264 yuv420p video.
        let w = (((self.cfg.sim_width * scale).round().max(1.0) as u32) + 1) & !1;
        let h = (((self.cfg.sim_height * scale).round().max(1.0) as u32) + 1) & !1;
        let mut img = RgbaImage::new(w, h);

        // sim coords -> screen pixels (y is flipped: sim y points up).
        let px = |x: f32| (x * scale).round().clamp(0.0, w as f32 - 1.0) as i32;
        let py = |y: f32| (h as f32 - 1.0 - y * scale).round().clamp(0.0, h as f32 - 1.0) as i32;

        // Precompute screen coords per particle so each layer is one cheap sweep.
        let n = self.particles.len();
        let mut sx = vec![0i32; n];
        let mut sy = vec![0i32; n];
        for (i, p) in self.particles.iter().enumerate() {
            sx[i] = px(p.x);
            sy[i] = py(p.y);
        }

        // ---- Layer 0 (bottom): sense "shadow" ----------------------------------
        // Off-black/grey dots under everything. Depth + size scale with perception so the
        // collective sense footprint reads as a dark shadow shaped by the senses.
        for i in 0..n {
            let p = &self.particles[i];
            if self.bands.cat(p.type_u32()) != Category::Sense {
                continue;
            }
            let sig = p.signal.clamp(0.0, 1.0);
            let r = (1 + (sig * 2.0 * scale).round() as i32).max(1);
            let g = (14.0 + 30.0 * sig) as u8;
            fill_dot(&mut img, w, h, sx[i], sy[i], r, [g, g, (g + 6).min(255)], 70);
        }

        // ---- Layer 1: matter ----------------------------------------------------
        let matter_r = (self.cfg.particle_size * scale / 2.0).round().max(1.0) as i32;
        for i in 0..n {
            let p = &self.particles[i];
            if self.bands.cat(p.type_u32()) != Category::Matter {
                continue;
            }
            fill_dot(&mut img, w, h, sx[i], sy[i], matter_r, matter_color(p.type_u32(), self.cfg.num_types), 255);
        }

        // ---- Layer 2: motor neurons (above matter, below brains) ----------------
        // Clearly distinct from matter: a bright near-white core with a halo ring in the
        // target hue; radius PULSES with firing (modulation). No orientation.
        let m_base = self.bands.motor_base();
        for i in 0..n {
            let p = &self.particles[i];
            if self.bands.cat(p.type_u32()) != Category::Neuron {
                continue;
            }
            let local = (p.type_u32() - m_base) as usize;
            let target = (local % self.cfg.num_types.max(1) as usize) as u32;
            let sig = p.signal.clamp(0.0, 1.0);
            // core radius pulses with modulation
            let core_r = ((3.0 + 4.0 * sig) * scale).round().max(1.0) as i32;
            fill_dot(&mut img, w, h, sx[i], sy[i], core_r, [245, 245, 255], 235);
            // colored halo ring just outside the core (which matter color this motor drives)
            let halo_a = (120.0 + 120.0 * sig) as u8;
            ring(&mut img, w, h, sx[i], sy[i], core_r + 1, 1, matter_color(target, self.cfg.num_types), halo_a);
        }

        // ---- Layer 3 (top): brains — a distinct shape ---------------------------
        // Gold filled hexagon for each alive brain; sits above everything.
        let b_r = (5.0 * scale).round().max(2.0) as i32;
        for b in 0..self.brain.num_slots {
            if !self.brain.alive[b] {
                continue;
            }
            let bt = self.cfg.num_types + b as u32;
            let Some(i) = (0..n).find(|&i| self.particles[i].type_u32() == bt) else { continue };
            // dark rim for definition, then gold fill
            hexagon(&mut img, w, h, sx[i], sy[i], b_r + 1, [40, 32, 10], 255);
            hexagon(&mut img, w, h, sx[i], sy[i], b_r, [255, 205, 90], 255);
        }

        (img.into_raw(), w, h)
    }

    /// Write the current state as a PNG to `path`. Returns Ok(()) on success.
    pub fn screenshot_png(&self, path: &std::path::Path) -> std::io::Result<()> {
        let (rgba, w, h) = self.render_rgba();
        let img = RgbaImage::from_raw(w, h, rgba).expect("render buffer size mismatch");
        img.save(path).map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e.to_string()))?;
        Ok(())
    }

    /// Render the current state at `scale` and encode it as PNG bytes in memory.
    /// Returns (png_bytes, width, height). Used by the live viewer (M4).
    pub fn render_png_bytes(&self, scale: f32) -> (Vec<u8>, u32, u32) {
        let (rgba, w, h) = self.render_rgba_scaled(scale);
        let img = RgbaImage::from_raw(w, h, rgba).expect("render buffer size mismatch");
        let mut buf = Vec::new();
        {
            use std::io::Write;
            let mut cursor = std::io::Cursor::new(&mut buf);
            img.write_to(&mut cursor, image::ImageFormat::Png)
                .expect("PNG encode failed");
            let _ = cursor.flush();
        }
        (buf, w, h)
    }
}
