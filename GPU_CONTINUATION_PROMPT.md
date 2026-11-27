# particle-brain GPU Migration — Continuation Prompt

> Paste everything below into a fresh session to continue. You are resuming an in-flight task:
> porting the per-frame hot path of `particle-brain` (a Rust particle-life + neural-brains sim)
> from CPU (rayon) to GPU compute (wgpu 29 / WGSL), on an AMD Radeon RX 7900 XTX.

## 0. Mission & constraints
- **Goal:** offload the per-frame hot path — spatial hash, force pass, integration, and later the
  brain forward/metrics/learning/mutation — to the GPU. CPU keeps only low-frequency structural work
  (lifecycle, capture, experiments, data writing) and syncs with the GPU at those cadences.
- **Determinism bar (user-approved):** drop *pure* bit-determinism. Acceptable: old data replays,
  random data unbiased, sort/ordering/atomic jitter OK. So GPU atomics + parallel reductions are fine;
  within-bin neighbor order may differ from CPU (that's the allowed "ordering jitter").
- **Fidelity rule:** where the reference WGSL and the documented spec/CPU disagree, follow the
  **documented behaviour** (spec + corrected CPU). The CPU is now the single source of truth for
  physics; the GPU must match it modulo neighbor-summation order.
- Do NOT read the SandboxScience *application* JS/TS. You MAY copy its `.wgsl` shaders and correct
  them (they are known to contain errors).

## 1. Environment (ALWAYS use these)
```bash
export RUSTUP_HOME="/home/kaila/.rustup" CARGO_HOME="/home/kaila/.cargo" PATH="/home/kaila/.cargo/bin:$PATH"
cd ~/particle-brain
```
- Rust is preinstalled (stable 1.100). Never reinstall.
- **GPU:** AMD Radeon RX 7900 XTX, Vulkan 1.4.363 (`renderD128`). wgpu picks it automatically.
- **CRITICAL ulimit gotcha:** this machine has a hard 100 MB file-size limit that CANNOT be raised
  (`ulimit -f unlimited` -> Operation not permitted). A wgpu-linked debug binary with embedded DWARF
  exceeds it and the linker dies with `signal 25 [File size limit exceeded]`. **Already fixed** in
  `Cargo.toml`: both `[profile.release]` and `[profile.dev]` have `split-debuginfo = "unpacked"`.
  Do not remove these lines or builds will break again.
- Reference WGSL (copy source, correct to spec):
  `/home/kaila/Documents/Unsloth Studio/Projects/LIFE-45da96aa/sandbox/SandboxScience/assets/particle-brain-gpu/shaders/compute/*.wgsl`

## 2. What is DONE (do not redo; verify with tests)
1. **G0 — GPU device probe works.** `src/gpu/mod.rs::init()` creates a wgpu device and reports the
   adapter. Test `gpu_device_probe` passes (asserts it's not llvmpipe/swiftshader).
2. **CPU fidelity fixes** (so CPU == documented behaviour; these are locked by tests):
   - `src/physics.rs` force pass: matrix force restricted to matter-matter + special-feels-matter
     (brain row / neuron-sense row); cohesion close-range is **repel** (`-dir`, was inverted);
     local magnetic B gated+falloff by `neuronRadius` on post-force velocity; sight requires
     `vlen > 0.001`; `numMatterApprox` excludes special bands.
   - `src/brain.rs`: same `numMatterApprox` fix.
   - Removed a latent debug overflow (`my_type - motor_base`) by guarding on category.
3. **Golden hash regenerated** in `tests/integration.rs`:
   `GOLDEN_HASH_30F = 9_553_934_040_230_055_689`. Re-run `cargo run --example regen_golden`
   (`examples/regen_golden.rs`) after any *intentional* physics change, then update the constant.
4. **Cargo:** `wgpu = "=29.0.4"`, `pollster = "0.4"` behind feature `gpu`. (Pinned to the exact wgpu
   already in Cargo.lock via tgui so `--features "gpu viewer"` shares one build.)
5. **M-G1 complete** (`src/gpu/mod.rs` + WGSL in `assets/gpu/`): full matter-only hot path
   clearBinSize -> fillBinSize -> prefix-sum (ping-pong) -> copy offsets -> clear cursor ->
   particleSort(+order[]) -> forces -> scatter -> advance -> readback. Both acceptance tests pass:
   `mg1_two_body_gpu_matches_cpu` (bit-exact), `mg1_dense_gpu_tracks_cpu`.
6. **M-G2 complete** (`assets/gpu/forces.wgsl`, entry `computeForces`; `forcesMatter.wgsl` removed):
   full electrical force pass, a faithful port of `src/physics.rs::compute_forces`. Motor actuation
   on MATTER (in-loop, health-gated — the reference made it inert), cohesion, sense perception
   (sight/smell/sound), local magnetic B. Bound as plain f32 matrix arrays + `neuronMods`/
   `neuronHealth` storage (group 0) + an `ElectricalOptions` uniform (group 3). Acceptance:
   `mg2_matter_feels_motor_bitexact`, `mg2_matter_local_magnetic_bitexact`,
   `mg2_sense_perceives_bitexact` (all bit-exact) + `mg2_dense_electrical_tracks_cpu`. Also fixed a
   latent grid bug: `GpuSim::new` now derives cellSize from the effective radius (urge/sense included
   when electrical on), matching `Sim::new`; before, the GPU scan window could be smaller than the
   CPU's. `cpu_force_step` in the tests mirrors steps 6-9 of `Sim::step` (no brain forward pass).

## 3. Current test status (run to orient yourself)
```bash
cargo test --features gpu 2>&1 | grep -E "^test |test result"
```
Expected right now (all pass):
- PASS: all `sim::tests::*`, `gpu::tests::gpu_device_probe`,
  `gpu::tests::mg1_two_body_gpu_matches_cpu`, `gpu::tests::mg1_dense_gpu_tracks_cpu`,
  `gpu::tests::mg2_matter_feels_motor_bitexact`, `gpu::tests::mg2_matter_local_magnetic_bitexact`,
  `gpu::tests::mg2_sense_perceives_bitexact`, `gpu::tests::mg2_dense_electrical_tracks_cpu`
- Integration: all 6 tests in `tests/integration.rs` pass.

## 4. M-G1 BINNING BUG — RESOLVED (original diagnosis below)

**RESOLUTION:** the prefix-sum loop wrote one shared `u_step` uniform via `queue.write_buffer`
between dispatches inside a single encoder. wgpu orders all host-to-device writes *before* any
commands in an encoder submitted with them, so every prefix pass read the last value written.
Fixed by giving each prefix pass its own pre-filled step buffer (1, 2, 4, …, 2^(P-1)) bound through
a per-pass bind group — no per-frame writes. Both M-G1 tests now pass (bit-exact / to tolerance).

---

Original diagnosis (kept for the record):
**Symptom (from `mg1_two_body` debug print at frame 0):**
```
cpu p0: [100.083336, 199.95, 5.0, -3.0, ...]   <- correct
gpu p0: [0,0,0,0,...]                          <- LOST (all zero)
cpu p1: [299.96667, 400.11667, ...]            <- correct
gpu p1: [299.96667, 400.11667, ...]            <- PERFECT (matches CPU to the bit)
```
The two-body case has NO interaction (distance > maxR), so both particles should just drift
identically. One survives the whole GPU chain perfectly; the other ends up all-zero.

**Working hypothesis (verify before coding):** `binOffset` is effectively all-zero, so BOTH
particles compute `newParticleIndex = binOffset[bin] + atomicAdd(cursor) = 0 + 0 = 0` and collide at
sorted slot 0. Last writer wins for `sorted[0]`/`order[0]`; the other particle's canonical index is
never written, so `particles[0]` stays zero while `particles[1]` comes out correct.
This matches the observation exactly (p0 zero, p1 perfect).

**Already ruled OUT (do not re-derive):**
- The prefix-sum *math* is correct — verified numerically in Python for both n=5 and the real
  scan_len=1025 (counts shifted right by one makes window-sums == exclusive prefix sums; `binOffset`
  = copy of final scan buffer). `scan_passes` for scan_len=1025 is 11, and the ping-pong parity
  (`scan_passes % 2 == 1 -> result in scanA -> bg_copy_a`) is correct.
- The sort shader logic reads correctly (writes `sorted[newIdx]`, `order[newIdx]=id.x`).
- All bind groups read correctly by inspection.

**Next debugging steps (in order):**
1. Add a debug readback of `binOffset` and `order` after frame 0 (create small MAP_READ staging
   buffers + COPY_SRC usage, copy in `step()` or a debug fn, poll, print first ~8 entries).
   Confirm whether `binOffset` is all-zero (validates the hypothesis) or has real values.
2. If binOffset is zero: the prefix-sum result isn't reaching `bin_offset`. Suspects to check:
   - A **missing barrier** between passes in the same command encoder. wgpu auto-inserts barriers for
     storage-buffer usage changes, but double-check the atomic `binSize` read (by prefix pass 0) after
     `fillBinSize` wrote it, and the `binOffset` copy source buffer.
   - Whether `queue.write_buffer(&self.u_step, ...)` inside the encoder loop is legal/timed correctly
     (it's written between dispatches in the same frame — verify the uniform actually updates per pass;
     if not, the prefix passes all use step=1 and produce garbage). Consider writing u_step from a
     separate tiny buffer per pass or via `map`/dynamic offset, OR restructure so each prefix pass is
     its own submission.
   - Vulkan workgroup barrier / memory-visibility for the ping-pong (scanA<->scanB) — should be fine
     across passes but confirm.
3. If binOffset looks right, the collision must come from `atomicAdd` cursor reuse: ensure the
   "clear cursor" pass before sort actually zeroes `binSize` AFTER the prefix sum consumed it (it
   does dispatch clear again — verify ordering + barrier).
4. Fix, then both M-G1 tests should pass. Two-body should hit `< 1e-5` (bit-exact, single neighbor);
   dense allows `< 1.0` on |dx| (neighbor-order jitter) with no NaN.

## 5. wgpu 29 API reference (learned the hard way — USE THESE, don't re-discover)
All verified against `~/.cargo/registry/src/index.crates.io-*/wgpu-29.0.4`.
- `Instance::new(desc)` takes desc **by value** (not `&`). `InstanceDescriptor` needs fields
  `backends, flags, memory_budget_thresholds: Default::default(), backend_options: Default::default(),
  display: None`. No `dx12_shader_compiler` field.
- `request_adapter(&RequestAdapterOptions{ power_preference, compatible_surface: None,
  force_fallback_adapter: false })` returns `Result<Adapter, RequestAdapterError>` (use `.map_err`).
- `DeviceDescriptor` needs **extra** fields beyond label/required_features/required_limits:
  `experimental_features: Default::default(), memory_hints: Default::default(), trace: Default::default()`.
- `Limits`: field is `max_storage_buffer_binding_size` (NOT `storage_buffer_max_binding_size`);
  also `max_compute_workgroups_per_dimension`. There is no `max_storage_buffers_per_pipeline_layout`
  (it's `max_dynamic_...`).
- `create_shader_module(ShaderModuleDescriptor{ label, source: ShaderSource::Wgsl(Cow::Borrowed(src)) })`.
- `BufferUsages`: **`ATOMIC` no longer exists** — it is folded into `STORAGE`. You MUST add
  `COPY_DST` to any buffer you `queue.write_buffer` into (no longer implicit). Readback staging needs
  `MAP_READ | COPY_DST`.
- `BindGroupLayoutEntry` has field **`count: Option<NonZeroU32>`** — use `None` for non-array bindings.
- `BindingType::Buffer` is a **struct variant**: `{ ty: BufferBindingType, has_dynamic_offset: bool,
  min_binding_size: Option<u64> }`. `BufferBindingType::Uniform` or
  `BufferBindingType::Storage{ read_only: bool }`.
- **Storage access must EXACTLY match the shader:** WGSL `read` -> `Storage{ read_only: true }`,
  `read_write` -> `Storage{ read_only: false }`. Mismatch = pipeline validation error naming the group/binding.
- `BufferBinding{ buffer: &Buffer, offset: 0, size: None }` (size `None` = whole buffer; it's
  `Option<NonZero<u64>>`).
- `create_command_encoder(&CommandEncoderDescriptor{ label: None })`; encoder must be `mut` for
  `begin_compute_pass` and `copy_buffer_to_buffer`.
- `Buffer::slice(0..n)` takes a **range**, not `(offset, size)`.
- **Mapping is async:** `slice.map_async(MapMode::Read, cb)` then
  `device.poll(PollType::Wait{ submission_index: Some(idx), timeout: None })`. The map callback fires
  during poll. **Drop the mapped view before `unmap()`** (scope it in a `{}` block) or you get
  "cannot unmap a buffer that still has accessible mapped views".
- WGSL bind groups must match group indices exactly (e.g. clearFill uses group0=particles,
  group1=options, group2=binSize — three separate bind groups; forcesMatter uses group1=options,
  group2=deltaTime). One combined group does NOT work.

## 6. File map
- `Cargo.toml` — deps + `gpu` feature + split-debuginfo (do not remove).
- `src/gpu/mod.rs` — G0 init + `GpuContext` + full M-G1 `GpuSim` (buffers, pipelines, bind groups,
  `step()`, `readback_particles()`) + tests (`gpu_device_probe`, `mg1_two_body_gpu_matches_cpu`,
  `mg1_dense_gpu_tracks_cpu`). Helper fns: `bgle()` (bind-group-layout entry), `BgKind` enum
  (StorageRO/StorageRW/Uniform), `pipeline()`, `bind_group()`, `dispatch()`, `bytemuck_bytes()`.
- `assets/gpu/{clearFill,prefixSum,particleSort,forcesMatter,scatter,advance}.wgsl` — M-G1 shaders.
- `src/physics.rs`, `src/brain.rs` — corrected CPU reference (source of truth).
- `tests/integration.rs` — golden hash + physics invariants.
- `examples/regen_golden.rs` — regenerate `GOLDEN_HASH_30F`.

## 7. Roadmap (M-G2 done; remaining)
- **M-G3:** brainStep on GPU (forward + metrics via particle-parallel atomic counts + delta-rule
  learning) + genome mutation. Note: the reference `brainStep.wgsl` implements a DIFFERENT net
  (single/double layer by S+M, with biases) — rewrite to documented math: always depth-2, no biases,
  H = largest h<=32 with s*h+h^2+m*h <= 1024, W1/W2 col-major [h][s]/[h][h], Wout row-major [m][h].
  On the GPU side this also makes `neuronMods` dynamic: `GpuSim::step` must run brainStep each frame
  to update it (M-G2 keeps it static via `upload_neuron_state`; the force pass already reads it).
- **M-G4:** `GpuSim` orchestrator wired into `particle-brain run --gpu`; low-frequency CPU sync
  (drift/damage/capture/lifecycle) + readback for data/screenshot/telemetry. Keep the data-file
  layout identical so old runs replay.

## 8. Verify-loop habit
After each change: `cargo check --features gpu` then
`cargo test --features gpu mg1 -- --nocapture` (fast, only the two acceptance tests).
Keep the debug prints in the two-body test until it's green, then remove them and keep a clean
assertion.
