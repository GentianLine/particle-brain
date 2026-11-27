# particle-brain

Deterministic 2D **particle life** + **evolving neural brains**, as an experiment harness for AI
agents. A run is fully specified by a `Config` + a seed; the same pair always produces bit-identical
data files. Headless by default (no GPU/display needed); an optional TGUI viewer sits behind the
`viewer` feature.

Built in Rust. See the project spec for the full design rationale.

---

## Quick start

```bash
cargo build --release                                  # headless; no viewer deps pulled
./target/release/particle-brain run --seed 7 --frames 600 --out run_out
# partial JSON config is fine (missing fields use defaults):
./target/release/particle-brain run --config configs/example.json --seed 42 \
    --frames 1200 --mode morphology --screenshots --video 30
./target/release/particle-brain template > my_config.json   # print a full config template
cargo test --release                                   # unit (determinism, force model) + integration (known-config -> expected-after-N-steps)
```

> **Toolchain note:** if `rustc`/`cargo` report "missing manifest in toolchain", the rustup shim is
> pointing at an incomplete install. Point `RUSTUP_HOME` and `CARGO_HOME` (and `PATH`) at a complete
> one before building.

---

## CLI

```
particle-brain run [OPTIONS]
  --config <PATH>          JSON config (partial OK). Omit for built-in defaults.
  --seed <U64>             Random seed. Omit -> OS-random (non-reproducible).
  --frames <U32>           Frames to run (overrides config).
  --out <DIR>              Output dir [default: run_out].
  --mode <full|morphology> Data capture mode [default: full].
  --verbose-every <N>      Progress line every N frames to stderr (0 = off) [default: 100].
  --screenshots            Write a PNG per sampled frame to <out>/screenshots/.
  --video [FPS]            Record MP4 via ffmpeg at FPS (default 30). `--video` alone -> 30.
  --headless <true|false>  Headless data-only run [default: true]. Pass `--headless false`
                           to open a live window that renders the run in real time
                           (needs `--features viewer`).

particle-brain template    Print the full default config as JSON.
```

### Live view (watch a run in real time)

`run` is headless by default (data files only). Flip `--headless false` to open a window that
steps the sim at 60 fps and renders each frame live — no video/ffmpeg, no data capture in this
mode. Build once with the viewer feature:

```bash
cargo build --release --features viewer
./target/release/particle-brain run --config configs/example.json --headless false
```

The display is layered bottom-to-top so structure reads clearly:
- **sense shadow** (bottom): off-black/grey dots under everything; depth scales with perception,
  so the collective sense footprint reads as a dark shadow shaped by the senses.
- **matter**: colored by an HSL palette over type.
- **motor neurons** (above matter, below brains): clearly distinct from matter — a bright
  near-white core with a halo ring in the target hue; radius **pulses** with firing (modulation).
- **brains** (top): a gold hexagon for each alive brain.

The same renderer powers `--screenshots` and `--video`, so those outputs show the same layered view.

---

## Config reference

Every field has a default (see `src/config.rs`). Most useful knobs, grouped:

| Group | Fields | Notes |
|-------|--------|-------|
| World | sim_width, sim_height, num_particles, num_types, particle_size, wall_mode (Wrap/Repel/None), cell_subdivisions | matter count; brain/neuron/sense/pool added on top |
| Forces | force_factor, friction_factor, repel, magnetic_strength | magnetic_strength!=0 enables global + local Lorentz fields |
| Matrix | rules_option, position_option, min_radius_range, max_radius_range | rule presets 0..=31 (matrix::RULES); positions 0..=5 |
| Brain | electrical_enabled, num_brains, num_neurons (motor), urge_radius, neuron_radius (capture), urge_force, brain_gain, brain_learn_rate, capture_interval_frames, cohesion, max_neurons_per_brain | |
| Sense | num_sense_neurons, sense_radius, sense_cone_half_angle_deg, sense_mode (0 cycle / 1 sight / 2 smell / 3 sound) | each sense targets one color = local index % num_types |
| Experiments | drift_enabled, drift_strength, drift_interval, damage_enabled, neuron_damage_probability, neuron_damage_duration | drift perturbs the matter-by-matter matrix block; damage knocks out a random healthy motor |
| Lifecycle | cloning_enabled, clone_metric_threshold, birth_sustained_ticks, clone_impulse, num_clone_pool, death_*, merge_*, murder_* | runs every lifecycle_interval_frames; order death->murder->merge->clone |
| Run | seed, frames, dt, sampling_interval, lifecycle_interval_frames | fixed dt (default 1/60); speed = frames/sec, not a dt change |

---

## Data output (<out>/)

- **manifest.json** - full config + seed + git hash + timestamp + software version + data mode.
- **state_XXXXXX.pbz** - one gzipped binary per sampled frame (every sampling_interval frames).
- **telemetry.csv** - per sampled frame: frame, matter_count, alive_brains, mean_speed, entropy, total_drive, clone_pool_left.
- **screenshots/frame_XXXXXX.png** - only with --screenshots.
- **video.mp4** - only with --video.

### .pbz binary layout (little-endian)

```
u32  magic "PBZ1"
u32  frame
u32  num_particles            # = total slots (matter+brains+motor+sense+pool)
[mode body]
  full:        f32[11] * num_particles      # x,y,vx,vy,type,control,signal,goalB,driveTarget,driveScale,driveGain
  morphology:  u32 grid_n; u16[grid_n^2]*num_types (matter density); u32 n_specials; (u32 type,f32 x,f32 y)*n_specials
[shared brain block]
u32  num_brain_slots          # = num_brains + num_clone_pool
f32  genome[num_slots*1056]   # per slot: 32 need floats (8 needs x {target,setpoint,scale,gain}) + 1024 weight budget
u32  owners_len               # = num_sense + num_motor
u32  owners[owners_len]       # sense then motor; owning slot or 0xFFFFFFFF (FREE)
f32  brain_metrics[num_slots*8]
f32  neuron_mods[num_motor]
f32  health[num_motor]        # <0.5 => motor not actuating (damage)
```

**Morphology mode** preserves spatial structure (per-color density grid) + every special as an exact
point + the full brain config each frame; it drops exact per-matter-particle positions/velocities.
Use it when file size matters but you still want morphology + brains. Both modes are gzip-compressed
and produce identical simulation state for a given seed.

### Particle type bands

[0, num_types) matter . [num_types, +num_brains+pool) brain slots . then motor neurons . then sense
neurons . last value = dormant sentinel. Clones relabel dormant-pool particles into free brain slots
(the pool shrinks permanently as it is consumed).

---

## Analysis

```bash
python3 scripts/analyze.py <out>                                  # summary + telemetry table
python3 scripts/analyze.py <out> --plot matter entropy drive brains  # PNGs to <out>/plots/
python3 scripts/analyze.py <out> --frame 3 --map                   # per-type spatial map for a frame
```

`scripts/analyze.py` parses both full and morphology runs (validates the byte layout), loads
telemetry, and plots with matplotlib (numpy/matplotlib only needed for plotting).

---

## Determinism & reproducibility

- Single **ChaCha12** stream seeded from `config.seed` (OS-random if None). All randomness is drawn in a
  fixed order: init (rules, radii, positions, genomes) -> per-frame (drift/damage/lifecycle jitter).
  Mutation uses a hash-based Gaussian (`gauss3`), not the stream.
- Fixed `dt` regardless of wall-clock; "speed" is frames executed per second, never a dt change.
- **Contract:** same config + seed -> bit-identical data files. Verified by `cargo test`
  (`determinism_same_seed_same_hash`) and by the CLI printing a final FNV-1a `state_hash`.

```bash
$ particle-brain run --config c.json --seed 7 --frames 120 --out a | grep done
... final_hash=8f2ced85e53a4757
$ particle-brain run --config c.json --seed 7 --frames 120 --out b | grep done
... final_hash=8f2ced85e53a4757     # identical
```

---

## Architecture

Per-frame pipeline (fixed order, `src/sim.rs::step`):

```
drift? -> type_to_idx -> brain.step (forward+metrics+learn) -> mutate_needs
       -> damage? -> spatial build_grid -> physics.compute_forces (rayon, deterministic)
       -> copy scratch->particles -> physics.advance (friction, mag field, integrate, walls)
       -> capture? -> lifecycle.tick? (death->murder->merge->clone) -> sample hook
```

Modules: config . rng (ChaCha12 + hash/gauss3) . matrix (rules + piecewise-tent force) . particle
(11xf32 layout + type bands) . spatial (counting-sort grid) . positions . physics (force pass +
advance) . brain (net step, genome, capture, mutation) . lifecycle . experiments (drift/damage) . sim
(orchestrator + state hash) . writer (manifest/pbz/csv) . render (RGBA + PNG) . video (ffmpeg pipe) .
main (CLI).

---

## Milestones & acceptance (spec section 11)

| # | Scope | Status | How to verify |
|---|-------|--------|---------------|
| M0 | Repo scaffold (Cargo.toml, modules) | done | `cargo check` clean |
| M1 | Core sim headless: config, rng, particle, matrix, positions, spatial, physics, brain, lifecycle + run command + determinism test | done | `cargo test --release` (9 pass: 3 unit + 6 integration); `run --seed N --frames F` writes a data dir; same seed -> same `final_hash` |

### Integration tests (`tests/integration.rs`)

Each starts from a fully-specified config and asserts the state after N steps:
- `isolated_particle_decays_and_drifts` - lone particle matches closed-form friction-decay + `x += v*dt`.
- `two_body_attraction_single_step` / `two_body_repulsion_single_step` - hand-computed matrix force, sign, and `dt*60` normalization; symmetry about center.
- `inside_min_radius_is_repulsive` - the exclusion core repels even under an attractive rule.
- `four_corner_square_preserves_90deg_symmetry` - identical central-force square stays 90-degree rotationally symmetric over 20 steps (and actually shrinks).
- `full_pipeline_golden_hash_30_frames` - exact FNV-1a state hash after 30 frames of a brain-active config; a regression lock on the whole deterministic pipeline.
| M2 | Data output (full + morphology, gzip, manifest, telemetry CSV) + analysis helper | done | inspect `<out>/manifest.json`, `state_*.pbz`, `telemetry.csv`; `python3 scripts/analyze.py <out>` parses + plots |
| M3 | Video/screenshot (ffmpeg pipe; PNG) | done | `run --screenshots --video 30` -> `screenshots/*.png` + valid `video.mp4` (`ffprobe`) |
| M4 | TGUI viewer behind `viewer` feature | not started | `cargo run --features viewer`; live canvas + transport/controls; reuse `render::render_rgba` |
| M5 | Polish: CLI ergonomics, presets, README agent workflow | partial (README done) | add named presets in `configs/`; see agent loop below |

### Suggested agent experiment loop

```bash
# 1. baseline
particle-brain run --config configs/example.json --seed 1 --frames 1200 --mode morphology --out base
# 2. perturbation: copy the config and flip two switches (any JSON editor works)
jq '.drift_enabled=true | .damage_enabled=true' configs/example.json > c_drift.json
particle-brain run --config c_drift.json --seed 1 --frames 1200 --mode morphology --out drift
# 3. compare: plots + telemetry columns
python3 scripts/analyze.py base  --plot matter entropy brains
python3 scripts/analyze.py drift --plot matter entropy brains
cut -d, -f1-7 base/telemetry.csv  > /tmp/base.tsv
cut -d, -f1-7 drift/telemetry.csv > /tmp/drift.tsv
diff /tmp/base.tsv /tmp/drift.tsv | head
```

Same seed across configs isolates the effect of the config change (the RNG stream is identical up to
the first divergent draw).
