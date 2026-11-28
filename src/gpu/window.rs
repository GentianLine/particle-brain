//! Live real-time window (feature `live`): a minimal winit + wgpu **separate** window that
//! presents the GPU render surface directly. No TGUI, no PNG encode — just the layered particle
//! view at ~60 fps (wall-clock paced = real time). The sim runs on the GPU (`GpuRun`); each
//! frame we step it, render to the swapchain surface with the current camera, and present.
//!
//! Continuous pacing: `about_to_wait` schedules the next wake via `ControlFlow::WaitUntil`, so
//! the view advances steadily in real time instead of only when an OS event happens.
//!
//! Interaction: mouse wheel = zoom about the cursor; left-drag (any drag) = pan. This is
//! intentionally chrome-free: speed over UI. It opens as its own top-level window and never
//! blocks simulation start.

use std::sync::Arc;
use std::time::{Duration, Instant};

use winit_core::application::ApplicationHandler;
use winit_core::event_loop::{ActiveEventLoop, ControlFlow};
use winit_core::event::{ElementState, MouseScrollDelta, WindowEvent};
use winit_core::window::{Window, WindowAttributes, WindowId};

use crate::config::Config;
use crate::sim::Sim;

use super::render::GpuRender;
use super::GpuRun;

/// Target sim rate (frames per second) for the live view = real time (matches dt = 1/60).
const SIM_FPS: f64 = 60.0;
/// Max catch-up steps per wake; beyond that we drop time instead of spiralling.
const MAX_CATCHUP: u32 = 3;

// ---------------------------------------------------------------------------
// Event-loop wrapper (X11 + Wayland on Linux), mirroring the proven tgui pattern so the
// window works under both common backends.
// ---------------------------------------------------------------------------
#[cfg(all(target_os = "linux", not(target_env = "ohos")))]
enum El {
    Wayland(winit_wayland::EventLoop),
    X11(winit_x11::EventLoop),
}

#[cfg(all(target_os = "linux", not(target_env = "ohos")))]
impl El {
    fn new() -> Result<Self, String> {
        match winit_wayland::EventLoop::new() {
            Ok(el) => Ok(Self::Wayland(el)),
            Err(_) => winit_x11::EventLoop::new()
                .map(Self::X11)
                .map_err(|e| format!("no display available (tried Wayland then X11): {e:?}")),
        }
    }

    fn create_window(&self, attrs: WindowAttributes) -> Result<Arc<dyn Window>, String> {
        let w = match self {
            Self::Wayland(el) => el.window_target().create_window(attrs),
            Self::X11(el) => el.window_target().create_window(attrs),
        };
        Ok(Arc::from(w.map_err(|e| format!("window creation failed: {e:?}"))?))
    }

    fn run_app<A: ApplicationHandler>(&mut self, app: A) -> Result<(), String> {
        match self {
            Self::Wayland(el) => el.run_app_on_demand(app).map_err(|e| format!("event loop: {e:?}")),
            Self::X11(el) => el.run_app_on_demand(app).map_err(|e| format!("event loop: {e:?}")),
        }
    }
}

// ---------------------------------------------------------------------------
// Per-frame state shared with the event-loop handler.
// ---------------------------------------------------------------------------
struct Live {
    sim: Sim,
    run: GpuRun,
    render: GpuRender,
    surface: wgpu::Surface<'static>,
    window: Arc<dyn Window>,
    config: wgpu::SurfaceConfiguration,
    last_step: Instant,
    // Camera: zoom (pixels-per-sim-unit multiplier) + screen-pixel pan offset.
    zoom: f32,
    off_x: f32,
    off_y: f32,
    // Input state.
    dragging: bool,
    drag_last: (f32, f32),
    last_cursor: (f32, f32),
}

impl Live {
    /// Base pixels-per-sim-unit that fits the whole world in the window (letterboxed).
    fn base_scale(&self) -> f32 {
        let w = self.config.width as f32;
        let h = self.config.height as f32;
        let sw = self.sim.cfg.sim_width.max(1.0);
        let sh = self.sim.cfg.sim_height.max(1.0);
        (w / sw).min(h / sh)
    }

    /// Advance the sim to the current wall-clock time, bounded by `MAX_CATCHUP`.
    fn step_to_now(&mut self) {
        let step = Duration::from_secs_f64(1.0 / SIM_FPS);
        let now = Instant::now();
        let mut steps = 0u32;
        while self.last_step + step <= now && steps < MAX_CATCHUP {
            if let Err(e) = self.run.step_frame(&mut self.sim) {
                eprintln!("live: frame {} error: {}", self.sim.frame, e);
                break;
            }
            self.last_step += step;
            steps += 1;
        }
        // Fell behind (slow frame): drop the backlog instead of catching up.
        if self.last_step + step <= now {
            self.last_step = now - step;
        }
    }

    /// Render + present one frame with the current camera.
    fn present(&mut self, scale: f32) {
        let device = &self.run.ctx.device;
        let queue = &self.run.ctx.queue;

        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => {
                let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: None,
                });
                self.render.draw(
                    &mut enc,
                    queue,
                    &self.sim.cfg,
                    &view,
                    self.config.width,
                    self.config.height,
                    scale,
                    self.off_x,
                    self.off_y,
                );
                queue.submit([enc.finish()]);
                self.window.pre_present_notify();
                frame.present();
            }
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                // Surface lost/outdated: reconfigure to the current window size (keep camera).
                let sz = self.window.surface_size();
                let caps = self.surface.get_capabilities(&self.run.ctx.adapter);
                let format = caps
                    .formats
                    .iter()
                    .copied()
                    .find(|f| matches!(*f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm))
                    .unwrap_or(wgpu::TextureFormat::Bgra8Unorm);
                self.config = wgpu::SurfaceConfiguration {
                    usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                    format,
                    width: sz.width.max(1),
                    height: sz.height.max(1),
                    present_mode: wgpu::PresentMode::AutoVsync,
                    alpha_mode: wgpu::CompositeAlphaMode::Auto,
                    view_formats: vec![],
                    desired_maximum_frame_latency: 2,
                };
                self.surface.configure(&self.run.ctx.device, &self.config);
            }
            _ => {}
        }
    }

    fn frame(&mut self) {
        self.step_to_now();
        let scale = self.base_scale() * self.zoom;
        self.present(scale);
    }

    /// Zoom by `factor` about the screen point (cx, cy).
    fn zoom_about(&mut self, factor: f32, cx: f32, cy: f32) {
        let w = self.config.width as f32;
        let h = self.config.height as f32;
        // Keep the point under the cursor fixed while scaling.
        self.off_x += (1.0 - factor) * (cx - w * 0.5 - self.off_x);
        self.off_y += (1.0 - factor) * (cy - h * 0.5 - self.off_y);
        self.zoom = (self.zoom * factor).clamp(0.2, 40.0);
    }

    /// Pan by a screen-pixel delta (dragging the view with the cursor).
    fn pan_by(&mut self, dx: f32, dy: f32) {
        self.off_x += dx;
        self.off_y += dy;
    }
}

struct App {
    live: Option<Live>,
}

impl ApplicationHandler for App {
    // Required by the trait (no-op in this build).
    fn can_create_surfaces(&mut self, _event_loop: &dyn ActiveEventLoop) {}

    // Window input: wheel = zoom about cursor; drag = pan.
    fn window_event(
        &mut self,
        _event_loop: &dyn ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(live) = self.live.as_mut() else { return };
        match event {
            WindowEvent::MouseWheel { delta, .. } => {
                let dy = match delta {
                    MouseScrollDelta::LineDelta(_, y) => y as f32 * 40.0,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32,
                };
                if dy != 0.0 {
                    let factor = if dy > 0.0 { 1.1 } else { 1.0 / 1.1 };
                    live.zoom_about(factor, live.last_cursor.0, live.last_cursor.1);
                }
            }
            WindowEvent::PointerButton { state, position, .. } => match state {
                ElementState::Pressed => {
                    live.dragging = true;
                    live.drag_last = (position.x as f32, position.y as f32);
                }
                ElementState::Released => {
                    live.dragging = false;
                }
            },
            WindowEvent::PointerMoved { position, .. } => {
                let px = position.x as f32;
                let py = position.y as f32;
                live.last_cursor = (px, py);
                if live.dragging {
                    live.pan_by(px - live.drag_last.0, py - live.drag_last.1);
                    live.drag_last = (px, py);
                }
            }
            _ => {}
        }
    }

    // Driven every event-loop iteration before it blocks: step + render the sim, then schedule
    // the next wake ~1/60s out so the view advances steadily in real time (not event-driven).
    fn about_to_wait(&mut self, event_loop: &dyn ActiveEventLoop) {
        if let Some(live) = self.live.as_mut() {
            live.frame();
            let next = Instant::now() + Duration::from_secs_f64(1.0 / SIM_FPS);
            event_loop.set_control_flow(ControlFlow::WaitUntil(next));
        }
    }
}

/// Open a separate live window for `cfg` and block until it is closed.
///
/// The sim is built on the GPU up front (data files are still written at the sampling cadence);
/// the window then renders each frame in real time. Returns an error if there is no display or
/// the GPU/surface cannot be created.
pub fn run_live(cfg: Config) -> Result<(), String> {
    let sim = Sim::new(cfg.clone());
    let run = GpuRun::new(&sim).map_err(|e| format!("gpu init: {e}"))?;
    let ctx = &run.ctx;

    // Window + event loop (separate top-level window; never blocks sim start above).
    #[cfg(all(target_os = "linux", not(target_env = "ohos")))]
    {
        let mut el = El::new()?;
        let attrs = WindowAttributes::default().with_title("particle-brain (live)");
        let window: Arc<dyn Window> = el.create_window(attrs)?;

        // wgpu surface on that window.
        let surface = ctx
            .instance
            .create_surface(window.clone())
            .map_err(|e| format!("surface creation failed: {e:?}"))?;
        let caps = surface.get_capabilities(&ctx.adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| matches!(*f, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Rgba8Unorm))
            .unwrap_or(wgpu::TextureFormat::Bgra8Unorm);
        let sz = window.surface_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: sz.width.max(1),
            height: sz.height.max(1),
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: wgpu::CompositeAlphaMode::Auto,
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&ctx.device, &config);

        // Render engine bound to the surface's color format + the GPU particle buffer.
        let render = GpuRender::new(
            &ctx.device,
            &ctx.queue,
            run.g().particles_buffer(),
            &cfg,
            format,
        )
        .map_err(|e| format!("render pipeline: {e}"))?;

        let live = Live {
            sim,
            run,
            render,
            surface,
            window,
            config,
            last_step: Instant::now(),
            zoom: 1.0,
            off_x: 0.0,
            off_y: 0.0,
            dragging: false,
            drag_last: (0.0, 0.0),
            last_cursor: (0.0, 0.0),
        };

        eprintln!(
            "particle-brain: live window ready ({}x{}) — real time; wheel=zoom, drag=pan, close to stop",
            sz.width, sz.height
        );

        let app = App { live: Some(live) };
        el.run_app(app)?;
        Ok(())
    }

    #[cfg(not(all(target_os = "linux", not(target_env = "ohos"))))]
    {
        Err("live window is only supported on Linux (X11/Wayland) in this build".to_string())
    }
}
