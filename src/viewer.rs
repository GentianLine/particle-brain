//! Live TGUI viewer (M4). Behind the `viewer` feature; headless builds never link it.
//!
//! Architecture: a forever-repeating animation ticks at the display refresh rate and
//! invalidates the canvas every frame. The canvas item list is a signal derived from
//! that ticker; its mapper steps the simulation by wall-clock time (deterministic per
//! step — same seed always produces the same trajectory) and re-encodes a PNG only
//! when the sim advanced. Play/Pause, Step, and Reset are plain commands on shared
//! `Arc<Mutex<Sim>>` state.

use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use tgui::prelude::*;

use crate::config::Config;
use crate::sim::Sim;

/// Target sim rate (frames per second) for the live view.
const SIM_FPS: f64 = 60.0;
/// Max catch-up steps per UI frame; beyond that we drop time instead of spiraling.
const MAX_CATCHUP: u32 = 2;
/// Pixels per sim-unit for the live render (headless uses 1.0). Keeps per-frame PNG
/// encoding cheap at a 1000x1000 default world.
const RENDER_SCALE: f32 = 0.5;

static CONFIG: OnceLock<Config> = OnceLock::new();

fn config() -> Config {
    CONFIG.get().expect("viewer config not set (call run_viewer)").clone()
}

/// Simulation + pacing + cached frame, shared between the ticker and the commands.
struct TickState {
    sim: Sim,
    seed: u64,
    last_step: Instant,
    frame_count: u64,
    png: Vec<u8>,
    width: u32,
    height: u32,
    dirty: bool,
}

impl TickState {
    fn new(cfg: Config) -> Self {
        let sim = Sim::new(cfg.clone());
        let seed = sim.seed;
        let mut t = Self {
            sim,
            seed,
            last_step: Instant::now(),
            frame_count: 0,
            png: Vec::new(),
            width: 0,
            height: 0,
            dirty: true,
        };
        t.refresh_png_if_dirty();
        t
    }

    /// Advance the sim to the current wall-clock time, bounded by `MAX_CATCHUP`.
    fn step_to_now(&mut self) {
        let step = Duration::from_secs_f64(1.0 / SIM_FPS);
        let now = Instant::now();
        let mut steps = 0u32;
        while self.last_step + step <= now && steps < MAX_CATCHUP {
            self.sim.step();
            self.frame_count += 1;
            self.last_step += step;
            steps += 1;
            self.dirty = true;
        }
        // Fell behind (slow frame): drop the backlog instead of catching up.
        if self.last_step + step <= now {
            self.last_step = now - step;
        }
    }

    /// Advance exactly one frame (manual Step button).
    fn step_one(&mut self) {
        self.sim.step();
        self.frame_count += 1;
        self.last_step = Instant::now(); // re-sync pacing so resume doesn't burst
        self.dirty = true;
    }

    /// Deterministic restart: rebuild the sim from the stored config + seed.
    fn reset(&mut self) {
        let mut cfg = config();
        cfg.seed = Some(self.seed);
        self.sim = Sim::new(cfg);
        self.frame_count = 0;
        self.last_step = Instant::now();
        self.dirty = true;
    }

    fn refresh_png_if_dirty(&mut self) {
        if !self.dirty {
            return;
        }
        let (png, w, h) = self.sim.render_png_bytes(RENDER_SCALE);
        self.png = png;
        self.width = w;
        self.height = h;
        self.dirty = false;
    }
}

struct ViewerVm {
    /// Ticker: 0 -> 1 over 60 s, repeating forever. Changes every UI frame, which is
    /// what keeps the canvas signal (and HUD) re-resolving.
    progress: AnimatedValue<f32>,
    running: State<bool>,
    handle: AnimationControllerHandle,
    tick: Arc<Mutex<TickState>>,
}

impl ViewerVm {
    fn new(ctx: &ViewModelContext) -> Self {
        let tick = Arc::new(Mutex::new(TickState::new(config())));

        let progress = ctx.animated_value(0.0f32);
        let running = ctx.state(true);

        // The ticker: one long cycle repeated forever. We never read its value for
        // anything meaningful — it exists purely to invalidate the scene each frame.
        let handle = ctx
            .timeline()
            .track(
                progress.clone(),
                Keyframes::timed(Duration::from_secs(60))
                    .at(Duration::ZERO, 0.0)
                    .at(Duration::from_secs(60), 1.0)
                    .into_spec(),
            )
            .playback(Playback::new().repeat_forever())
            .build();

        Self {
            progress,
            running,
            handle,
            tick,
        }
    }

    // -- commands (run on the UI thread with &mut self) -------------------------

    fn start(&mut self) {
        self.handle.play();
    }

    fn toggle(&mut self) {
        self.running.update(|r| *r = !*r);
    }

    fn step_one_cmd(&mut self) {
        self.running.set(false);
        self.tick.lock().expect("tick lock poisoned").step_one();
    }

    fn reset_cmd(&mut self) {
        self.reset_inner();
    }

    fn reset_inner(&self) {
        self.tick.lock().expect("tick lock poisoned").reset();
    }

    // -- view -------------------------------------------------------------------

    fn view(&self) -> Element<Self> {
        // Canvas frame: re-resolves every UI frame (depends on the ticker). Steps the
        // sim by wall-clock time when running, then exposes the cached PNG.
        let items = {
            let tick = self.tick.clone();
            let running = self.running.clone();
            self.progress.signal().map(move |_p: f32| {
                let mut t = tick.lock().expect("tick lock poisoned");
                if running.read(|r| *r) {
                    t.step_to_now();
                }
                t.refresh_png_if_dirty();
                vec![CanvasItem::Image(
                    CanvasImage::new(
                        1u64,
                        Rect::new(0.0, 0.0, t.width as f32, t.height as f32),
                        MediaSource::bytes(t.png.clone()),
                    )
                    .fit(ContentFit::Contain),
                )]
            })
        };

        // HUD: same ticker drives re-resolution; reads live counters from the sim.
        let hud = {
            let tick = self.tick.clone();
            self.progress.signal().map(move |_p: f32| {
                let t = tick.lock().expect("tick lock poisoned");
                format!(
                    "frame {:>7}   brains {}   matter {}   seed {}",
                    t.frame_count,
                    t.sim.brain.alive_count(),
                    t.sim.matter_count(),
                    t.seed
                )
            })
        };

        let canvas = Canvas::new(items)
            .size(720.0, 720.0)
            .on_mount(Command::new(ViewerVm::start));

        let play_label = self
            .running
            .signal()
            .map(|r| if r { "Pause".to_string() } else { "Play".to_string() });

        Flex::new(Axis::Vertical)
            .gap(8.0)
            .padding(Insets::all(dp(12.0)))
            .child(canvas)
            .child(
                Flex::new(Axis::Horizontal)
                    .gap(8.0)
                    .child(Button::new(play_label).on_click(Command::new(ViewerVm::toggle)))
                    .child(Button::new("Step").on_click(Command::new(ViewerVm::step_one_cmd)))
                    .child(Button::new("Reset").on_click(Command::new(ViewerVm::reset_cmd))),
            )
            .child(Text::new(hud))
            .into()
    }
}

impl ViewModel for ViewerVm {
    fn new(ctx: &ViewModelContext) -> Self {
        ViewerVm::new(ctx)
    }

    fn view(&self) -> Element<Self> {
        ViewerVm::view(self)
    }
}

/// Launch the live viewer for `cfg`. Blocks until the window is closed.
pub fn run_viewer(cfg: Config) -> Result<(), TguiError> {
    CONFIG.set(cfg).expect("run_viewer called twice");
    Application::new()
        .title("particle-brain")
        .window_size(dp(760.0), dp(850.0))
        .with_view_model(ViewerVm::new)
        .root_view(ViewerVm::view)
        .run()
}
