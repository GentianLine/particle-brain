//! Software rendering: rasterize the current sim state to an RGBA buffer and encode PNG.
//!
//! Used for headless screenshots (M3) and as the drawing primitive for the TGUI viewer (M4).
//! 1 pixel per `scale` sim-units; matter is colored by an HSL palette over type, brains are
//! white-ringed markers, motor neurons are tinted by their target color with firing intensity,
//! sense neurons use a cyan ramp by perception magnitude.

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

        let px = |x: f32| (x * scale).round().clamp(0.0, w as f32 - 1.0) as i32;
        let py = |y: f32| (h as f32 - 1.0 - y * scale).round().clamp(0.0, h as f32 - 1.0) as i32;

        // Draw order: matter first, then sense, motor, brains on top.
        let dot = |img: &mut RgbaImage, cx: i32, cy: i32, r: i32, c: [u8; 3], a: u8| {
            for dy in -r..=r {
                for dx in -r..=r {
                    if dx * dx + dy * dy > r * r {
                        continue;
                    }
                    let x = cx + dx;
                    let y = cy + dy;
                    if (0..w as i32).contains(&x) && (0..h as i32).contains(&y) {
                        let pxl = img.get_pixel(x as u32, y as u32);
                        // simple alpha-over onto the existing pixel
                        let ia = (a as f32) / 255.0;
                        let na = 1.0 - ia;
                        let nr = (c[0] as f32 * ia + pxl[0] as f32 * na) as u8;
                        let ng = (c[1] as f32 * ia + pxl[1] as f32 * na) as u8;
                        let nb = (c[2] as f32 * ia + pxl[2] as f32 * na) as u8;
                        img.put_pixel(x as u32, y as u32, Rgba([nr, ng, nb, 255]));
                    }
                }
            }
        };

        let matter_r = (self.cfg.particle_size * scale / 2.0).round().max(1.0) as i32;
        for p in &self.particles {
            let t = p.type_u32();
            match self.bands.cat(t) {
                Category::Matter => {
                    dot(&mut img, px(p.x), py(p.y), matter_r, matter_color(t, self.cfg.num_types), 255);
                }
                _ => {}
            }
        }
        // Sense neurons: cyan ramp by signal.
        for p in &self.particles {
            let t = p.type_u32();
            if self.bands.cat(t) == Category::Sense {
                let c = hsl_to_rgb(0.5, 0.6 + 0.4 * p.signal.clamp(0.0, 1.0), 0.35 + 0.45 * p.signal.clamp(0.0, 1.0));
                dot(&mut img, px(p.x), py(p.y), 2, c, 255);
            }
        }
        // Motor neurons: tinted by target color, size/alpha by firing (signal ~ |drive|).
        for p in &self.particles {
            let t = p.type_u32();
            if self.bands.cat(t) == Category::Neuron {
                let local = t - self.bands.motor_base();
                let target = local % self.cfg.num_types;
                let c = matter_color(target, self.cfg.num_types);
                let firing = p.signal.clamp(0.0, 1.0);
                let a = (90.0 + 165.0 * firing) as u8;
                dot(&mut img, px(p.x), py(p.y), 2 + (firing > 0.5) as i32, c, a);
            }
        }
        // Brains: white ring marker (alive only).
        for b in 0..self.brain.num_slots {
            if !self.brain.alive[b] {
                continue;
            }
            let bt = self.cfg.num_types + b as u32;
            if let Some(p) = self.particles.iter().find(|p| p.type_u32() == bt) {
                // ring: draw a circle outline of radius 5 in white.
                let cx = px(p.x);
                let cy = py(p.y);
                let rr = 5;
                for dy in -rr..=rr {
                    for dx in -rr..=rr {
                        let d = (dx * dx + dy * dy) as f32;
                        if (d - ((rr - 1) * (rr - 1)) as f32).abs() < rr as f32 {
                            let x = cx + dx;
                            let y = cy + dy;
                            if (0..w as i32).contains(&x) && (0..h as i32).contains(&y) {
                                img.put_pixel(x as u32, y as u32, Rgba([255, 255, 255, 255]));
                            }
                        }
                    }
                }
            }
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
