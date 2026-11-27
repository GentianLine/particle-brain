//! Video capture: pipe raw RGBA frames to an `ffmpeg` subprocess (libx264 -> mp4).
//!
//! Live pipe keeps memory flat (one frame buffered at a time) rather than writing a PNG
//! sequence. Exact command line (spec section 10):
//!   ffmpeg -y -f rawvideo -pix_fmt rgba -s WxH -r FPS -i pipe:0 \
//!          -c:v libx264 -preset veryfast -pix_fmt yuv420p <out.mp4>

use crate::sim::Sim;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

pub struct VideoRecorder {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    w: u32,
    h: u32,
}

impl VideoRecorder {
    /// Spawn the ffmpeg encoder. `fps` is the output frame rate (e.g. 30 or 60).
    pub fn new(out_path: &Path, sim: &Sim, fps: u32) -> std::io::Result<Self> {
        let (_rgba, w, h) = sim.render_rgba();
        let size = format!("{}x{}", w, h);
        let mut cmd = Command::new("ffmpeg");
        cmd.args([
            "-y", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", &size, "-r", &fps.to_string(),
            "-i", "pipe:0", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        ])
        .arg(out_path)
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
        let mut child = cmd.spawn()?;
        let stdin = child.stdin.take().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::Other, "failed to pipe ffmpeg stdin")
        })?;
        Ok(VideoRecorder { child, stdin, w, h })
    }

    /// Push one rendered frame into the encoder.
    pub fn push_frame(&mut self, sim: &Sim) -> std::io::Result<()> {
        let (rgba, w, h) = sim.render_rgba();
        debug_assert_eq!((w, h), (self.w, self.h));
        self.stdin.write_all(&rgba)?;
        Ok(())
    }

    /// Flush and wait for ffmpeg to finalize the file.
    pub fn finish(mut self) -> std::io::Result<()> {
        let _ = self.stdin.flush();
        drop(self.stdin);
        let status = self.child.wait()?;
        if !status.success() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::Other,
                "ffmpeg exited non-zero (missing binary or bad args?)",
            ));
        }
        Ok(())
    }
}
