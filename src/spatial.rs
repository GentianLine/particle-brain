//! Spatial hash grid: bin particles with a counting sort so the force pass only checks
//! nearby cells. Ports the WGSL `binFillSize` -> `binPrefixSum` -> `particleSort` pipeline.

use crate::config::WallMode;
use crate::particle::Particle;

/// Grid geometry derived from the config + interaction radii.
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub cell_size: f32,
    pub grid_w: u32,
    pub grid_h: u32,
    /// Number of cells to pad on each side (only used for WallMode::None).
    pub pad_cells: u32,
    pub wrap: bool,
    pub sim_width: f32,
    pub sim_height: f32,
    /// Neighbor-scan half-extent in cells (= cell_subdivisions). A scan of +/-sub
    /// cells covers +/- maxRadius because cellSize = maxRadius / sub.
    pub sub: u32,
}

impl Grid {
    pub fn new(
        sim_width: f32,
        sim_height: f32,
        cell_size: f32,
        wall: WallMode,
        max_radius: f32,
    ) -> Self {
        let cell_size = cell_size.max(1.0);
        let grid_w = (sim_width / cell_size).ceil().max(1.0) as u32;
        let grid_h = (sim_height / cell_size).ceil().max(1.0) as u32;
        // For free-roam (None) we pad the grid so out-of-bounds particles still bin.
        let pad_cells = if wall == WallMode::None {
            (max_radius / cell_size).ceil().max(1.0) as u32
        } else {
            0
        };
        Grid {
            cell_size,
            grid_w,
            grid_h,
            pad_cells,
            wrap: wall == WallMode::Wrap,
            sim_width,
            sim_height,
            sub: 0, // filled in by `with_sub` (depends on effective max radius)
        }
    }

    /// Set the neighbor-scan half-extent. `sub` must equal `cell_subdivisions` so that
    /// a +/-sub cell scan covers +/-maxRadius (cellSize = maxRadius / sub).
    pub fn with_sub(mut self, sub: u32) -> Self {
        self.sub = sub.max(1);
        self
    }

    /// Full binning grid size (includes padding for None mode).
    #[inline]
    pub fn eff_w(&self) -> u32 {
        self.grid_w + 2 * self.pad_cells
    }
    #[inline]
    pub fn eff_h(&self) -> u32 {
        self.grid_h + 2 * self.pad_cells
    }
    #[inline]
    pub fn area(&self) -> usize {
        (self.eff_w() * self.eff_h()) as usize
    }

    /// Bin index for a world position — port of WGSL `getBinInfo`.
    #[inline]
    pub fn bin_index(&self, x: f32, y: f32) -> u32 {
        let (bx, by) = self.bin_id(x, y);
        by as u32 * self.eff_w() + bx as u32
    }

    /// Bin id (x,y) in effective-grid coordinates, clamped to the valid range.
    #[inline]
    pub fn bin_id(&self, x: f32, y: f32) -> (i32, i32) {
        let gw = self.eff_w() as i32;
        let gh = self.eff_h() as i32;
        let mut ax = x;
        let mut ay = y;
        if !self.wrap && self.pad_cells > 0 {
            // Free-roam: shift by the padding so negative positions land in valid bins.
            ax += (self.pad_cells as f32) * self.cell_size;
            ay += (self.pad_cells as f32) * self.cell_size;
        }
        let bx = ((ax / self.cell_size).floor() as i32).clamp(0, gw - 1);
        let by = ((ay / self.cell_size).floor() as i32).clamp(0, gh - 1);
        (bx, by)
    }
}

/// Result of binning: particles reordered into bins + prefix-sum offsets.
pub struct Binned {
    /// Particles sorted so that all members of bin b occupy indices [offsets[b], offsets[b+1]).
    pub sorted: Vec<Particle>,
    /// `order[k]` is the original index of `sorted[k]` (so forces can be written back
    /// to the canonical particle array by identity).
    pub order: Vec<u32>,
    /// Length area()+1; cumulative counts.
    pub offsets: Vec<u32>,
}

/// Build the spatial hash for the current particle set (counting sort).
pub fn build_grid(particles: &[Particle], grid: &Grid) -> Binned {
    let n = particles.len();
    let area = grid.area();

    // 1. bin per particle + counts
    let mut bins = vec![0u32; n];
    let mut counts = vec![0u32; area];
    for (i, p) in particles.iter().enumerate() {
        let b = grid.bin_index(p.x, p.y);
        bins[i] = b;
        counts[b as usize] += 1;
    }

    // 2. prefix sum -> offsets (length area+1)
    let mut offsets = vec![0u32; area + 1];
    for b in 0..area {
        offsets[b + 1] = offsets[b] + counts[b];
    }

    // 3. scatter (stable via per-bin cursor)
    let mut sorted = vec![Particle::default(); n];
    let mut order = vec![0u32; n];
    let mut cursor = offsets[..area].to_vec();
    for i in 0..n {
        let b = bins[i] as usize;
        let pos = cursor[b] as usize;
        sorted[pos] = particles[i];
        order[pos] = i as u32;
        cursor[b] += 1;
    }

    Binned { sorted, order, offsets }
}
