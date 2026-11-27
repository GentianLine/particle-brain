#!/usr/bin/env python3
"""Load + analyze particle-brain run output.

Reads a run directory (manifest.json, state_*.pbz, telemetry.csv) produced by
`particle-brain run`. Handles both `full` and `morphology` capture modes.

Usage:
    python scripts/analyze.py /path/to/run_dir                 # print summary + telemetry
    python scripts/analyze.py RUN --plot matter  [more...]     # write PNG plots to <run>/plots/
    python scripts/analyze.py RUN --frame 3 --map              # render a per-type spatial map

No hard dependency on numpy/matplotlib for loading; plotting needs matplotlib.
"""
import argparse
import gzip
import json
import os
import struct
import sys

MAGIC = b"PBZ1"


def load_manifest(run_dir):
    with open(os.path.join(run_dir, "manifest.json")) as f:
        return json.load(f)


class StateFrame:
    """One decoded sampled frame."""

    def __init__(self, frame, mode, cfg):
        self.frame = frame
        self.mode = mode
        self.cfg = cfg
        # full mode
        self.particles = None  # list of (x,y,vx,vy,type,control,signal,...) len 11 tuples
        # morphology mode
        self.grid_n = None
        self.density = None    # list of lists: [type][gy][gx] u16 counts
        self.specials = None   # list of (type, x, y)
        # brain block (both modes)
        self.num_slots = 0
        self.genome = []       # flat f32
        self.owners = []
        self.brain_metrics = []
        self.neuron_mods = []
        self.health = []


def _read_f32(buf, off):
    return struct.unpack_from("<f", buf, off)[0]


def parse_state(path, cfg):
    with gzip.open(path, "rb") as f:
        raw = f.read()
    assert raw[:4] == MAGIC, f"bad magic in {path}"
    mode = cfg.get("data_mode", "full")
    off = 4
    frame, npart = struct.unpack_from("<II", raw, off)
    off += 8
    st = StateFrame(frame, mode, cfg)

    nt = cfg["num_types"]
    if mode == "full":
        stride = 11 * 4
        st.particles = []
        for i in range(npart):
            vals = struct.unpack_from("<11f", raw, off + i * stride)
            st.particles.append(vals)
        off += npart * stride
    else:  # morphology
        grid_n = struct.unpack_from("<I", raw, off)[0]
        off += 4
        n = grid_n
        total_cells = nt * n * n
        counts = struct.unpack_from(f"<{total_cells}H", raw, off)
        off += total_cells * 2
        st.grid_n = n
        st.density = []
        for t in range(nt):
            block = counts[t * n * n:(t + 1) * n * n]
            rows = [list(block[gy * n:(gy + 1) * n]) for gy in range(n)]
            st.density.append(rows)
        nspecial = struct.unpack_from("<I", raw, off)[0]
        off += 4
        st.specials = []
        for _ in range(nspecial):
            t = struct.unpack_from("<I", raw, off)[0]
            x = _read_f32(raw, off + 4)
            y = _read_f32(raw, off + 8)
            off += 12
            st.specials.append((t, x, y))

    # shared brain block
    num_slots = struct.unpack_from("<I", raw, off)[0]
    off += 4
    st.num_slots = num_slots
    genome_n = num_slots * 1056
    st.genome = list(struct.unpack_from(f"<{genome_n}f", raw, off))
    off += genome_n * 4
    owners_len = struct.unpack_from("<I", raw, off)[0]
    off += 4
    st.owners = list(struct.unpack_from(f"<{owners_len}I", raw, off))
    off += owners_len * 4
    metrics_n = num_slots * 8
    st.brain_metrics = list(struct.unpack_from(f"<{metrics_n}f", raw, off))
    off += metrics_n * 4
    num_motor = cfg["num_neurons"]
    st.neuron_mods = list(struct.unpack_from(f"<{num_motor}f", raw, off))
    off += num_motor * 4
    st.health = list(struct.unpack_from(f"<{num_motor}f", raw, off))
    off += num_motor * 4
    assert off == len(raw), f"trailing bytes: parsed {off} of {len(raw)}"
    return st


def load_all_states(run_dir):
    manifest = load_manifest(run_dir)
    cfg = dict(manifest["config"])
    # data_mode is a top-level manifest field (not part of the sim config).
    cfg["data_mode"] = manifest.get("data_mode", "full")
    files = sorted(
        f for f in os.listdir(run_dir) if f.startswith("state_") and f.endswith(".pbz")
    )
    return [parse_state(os.path.join(run_dir, f), cfg) for f in files]


def load_telemetry(run_dir):
    path = os.path.join(run_dir, "telemetry.csv")
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        header = f.readline().strip().split(",")
        for line in f:
            line = line.strip()
            if not line:
                continue
            vals = line.split(",")
            rows.append(dict(zip(header, [float(v) for v in vals])))
    return rows


def render_map(st, cfg, out_png):
    """Render a per-type spatial map (full or morphology) to PNG via matplotlib."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    W = cfg["sim_width"]
    H = cfg["sim_height"]
    nt = cfg["num_types"]
    fig, ax = plt.subplots(figsize=(8, 8))
    if st.mode == "full":
        for t in range(nt):
            xs = [p[0] for p in st.particles if int(p[4]) == t]
            ys = [p[1] for p in st.particles if int(p[4]) == t]
            ax.scatter(xs, ys, s=2, label=f"type {t}")
    else:
        n = st.grid_n
        import numpy as np
        stack = np.zeros((nt, n, n))
        for t in range(nt):
            stack[t] = st.density[t]
        ax.imshow(stack.sum(axis=0), origin="lower", cmap="viridis")
    # specials: brains (white ring), motor (red), sense (cyan)
    if st.specials:
        bx = [s[1] for s in st.specials if s[0] >= nt and s[0] < nt + cfg["num_brains"]]
        by = [s[2] for s in st.specials if s[0] >= nt and s[0] < nt + cfg["num_brains"]]
        ax.scatter(bx, by, s=60, facecolors="none", edgecolors="white", label="brain")
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_title(f"frame {st.frame} ({st.mode})")
    ax.legend(loc="upper right", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_png, dpi=100)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--plot", nargs="*", default=[], help="matter|entropy|drive|brains")
    ap.add_argument("--frame", type=int, default=None, help="index (into state list) to map")
    ap.add_argument("--map", action="store_true", help="render a spatial map for --frame")
    args = ap.parse_args()

    manifest = load_manifest(args.run_dir)
    cfg = dict(manifest["config"])
    mode = manifest.get("data_mode", "full")
    states = load_all_states(args.run_dir)
    tele = load_telemetry(args.run_dir)

    print(f"run: {args.run_dir}")
    print(f"  seed={manifest['seed']} mode={mode} "
          f"particles={cfg['num_particles']} types={cfg['num_types']} brains={cfg['num_brains']}")
    print(f"  frames sampled: {len(states)} (frame {states[0].frame} .. {states[-1].frame})")

    if tele:
        print("\n  telemetry:")
        print("   " + " ".join(tele[0].keys()))
        for r in tele:
            print("   " + " ".join(f"{r[k]:.4f}" if isinstance(r[k], float) else str(int(r[k]))
                                  for k in r))

    plots_dir = os.path.join(args.run_dir, "plots")
    if args.plot or args.map:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(plots_dir, exist_ok=True)

        frames = [s.frame for s in states]
        if "matter" in args.plot:
            fig, ax = plt.subplots()
            for t in range(cfg["num_types"]):
                counts = []
                for s in states:
                    if s.mode == "full":
                        counts.append(sum(1 for p in s.particles if int(p[4]) == t))
                    else:
                        counts.append(sum(sum(row) for row in s.density[t]))
                ax.plot(frames, counts, marker="o", label=f"type {t}")
            ax.set_xlabel("frame"); ax.set_ylabel("count")
            ax.set_title("matter count per type"); ax.legend()
            fig.tight_layout(); fig.savefig(os.path.join(plots_dir, "matter.png"), dpi=100); plt.close(fig)

        if "entropy" in args.plot and tele:
            fig, ax = plt.subplots()
            ax.plot([r["frame"] for r in tele], [r["entropy"] for r in tele])
            ax.set_xlabel("frame"); ax.set_ylabel("type x cell entropy (bits)")
            ax.set_title("matter entropy"); fig.tight_layout()
            fig.savefig(os.path.join(plots_dir, "entropy.png"), dpi=100); plt.close(fig)

        if "drive" in args.plot and tele:
            fig, ax = plt.subplots()
            ax.plot([r["frame"] for r in tele], [r["total_drive"] for r in tele])
            ax.set_xlabel("frame"); ax.set_ylabel("total motor drive")
            ax.set_title("motor activity"); fig.tight_layout()
            fig.savefig(os.path.join(plots_dir, "drive.png"), dpi=100); plt.close(fig)

        if "brains" in args.plot:
            fig, axes = plt.subplots(1, 2, figsize=(12, 4))
            for s in states:
                pass
            # per-slot mean metric over time
            import numpy as np
            series = {b: [] for b in range(states[0].num_slots)}
            for s in states:
                for b in range(s.num_slots):
                    chunk = s.brain_metrics[b * 8:(b + 1) * 8]
                    series[b].append(sum(chunk) / len(chunk))
            for b, vals in series.items():
                axes[0].plot(frames, vals, marker="o", label=f"brain {b}")
            axes[0].set_title("mean metric per brain"); axes[0].legend(fontsize=7)
            # alive brains over time (from telemetry if present)
            if tele:
                axes[1].plot([r["frame"] for r in tele], [r["alive_brains"] for r in tele])
                axes[1].set_title("alive brains"); axes[1].set_xlabel("frame")
            fig.tight_layout(); fig.savefig(os.path.join(plots_dir, "brains.png"), dpi=100); plt.close(fig)

        if args.map:
            idx = 0 if args.frame is None else min(args.frame, len(states) - 1)
            out_png = os.path.join(plots_dir, f"map_frame{states[idx].frame:06d}.png")
            render_map(states[idx], cfg, out_png)
            print(f"\n  wrote map -> {out_png}")

        print(f"\n  plots written to {plots_dir}/")


if __name__ == "__main__":
    main()
