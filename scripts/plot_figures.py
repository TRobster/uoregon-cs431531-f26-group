"""Figures in the style of the reference paper (Figs. 2-11), from our own simulation output.

    python scripts/plot_figures.py [data folder] [output folder]

The data folder holds the files that ts_serial writes when run with no arguments (phase_A*_t*.csv and
field_A*_t10.csv). It writes them to output/viz-paper/ unless TS_VIZ_DIR names another folder, for example
    TS_VIZ_DIR=results/figures/data ./build/ts_serial
Defaults: results/figures/data in, results/figures out. The A = 0.5 snapshots in snap/ are plotted too when
they are there. Needs numpy and matplotlib.
"""
import os
import struct
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DATA = sys.argv[1] if len(sys.argv) > 1 else "results/figures/data"
OUT = sys.argv[2] if len(sys.argv) > 2 else "results/figures"

BEAM_RIGHT = "#257de0"   # particles started with +vb (even index)
BEAM_LEFT = "#f47230"    # particles started with -vb (odd index)
LINES = ["#257de0", "#f47230", "#00b894"]
INK = "#333333"
SCATTER_POINTS = 400_000  # more points than this only turns the scatter solid

plt.rcParams.update({
    "font.size": 10, "axes.titlesize": 11, "axes.labelcolor": INK, "axes.edgecolor": "#999999",
    "xtick.color": INK, "ytick.color": INK, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
})


def read_phase(A, t):
    data = np.loadtxt(os.path.join(DATA, f"phase_A{A:.1f}_t{t}.csv"), delimiter=",", skiprows=1)
    return data[:, 0], data[:, 1]


def read_snapshot(path):
    """Returns x, v (memory-mapped) and a dict of the header, see SnapHeader in snapshot.hpp."""
    with open(path, "rb") as f:
        head = f.read(120)
    total, L, dt, A, vb, vth = struct.unpack_from("<Q5d", head, 8)
    cells, perCell, mode, step = struct.unpack_from("<4i", head, 96)
    particles = np.memmap(path, dtype="<f8", mode="r", offset=120 + 3 * cells * 8, shape=(total, 2))
    info = dict(total=total, L=L, t=step * dt, A=A, cells=cells)
    return particles[:, 0], particles[:, 1], info


def phase_panel(ax, x, v, L, vlim):
    """(a) in the paper: every particle as a dot, coloured by the beam it started in."""
    n = len(x)
    stride = max(1, n // SCATTER_POINTS) | 1   # odd, so both beams stay in the sample
    index = np.arange(0, n, stride)
    order = np.random.default_rng(431).permutation(len(index))   # mixed drawing order, no beam always on top
    index = index[order]
    colours = np.where(index % 2 == 0, BEAM_RIGHT, BEAM_LEFT)
    ax.scatter(x[index], v[index], c=colours, s=0.4 if len(index) > 100_000 else 1.0,
               linewidths=0, rasterized=True)
    ax.set_xlim(0, L)
    ax.set_ylim(-vlim, vlim)
    ax.set_xlabel("position x")
    ax.set_ylabel("velocity v")


def distribution_panel(fig, ax, x, v, L, vlim, cells):
    """(b) in the paper: f(x, v), the share of particles in each position and velocity bin."""
    f, xe, ve = np.histogram2d(np.asarray(x), np.asarray(v), bins=(cells // 2, 200),
                               range=((0, L), (-vlim, vlim)), density=True)
    image = ax.pcolormesh(xe, ve, f.T, cmap="Blues", rasterized=True)
    bar = fig.colorbar(image, ax=ax, pad=0.02)
    bar.set_label("f(x, v)")
    bar.outline.set_visible(False)
    ax.set_xlabel("position x")
    ax.set_ylabel("velocity v")


def velocity_limit(vs):
    top = max(np.percentile(np.abs(v), 99.99) for v in vs)
    return np.ceil(top * 2) / 2


def legend(ax):
    for colour, label in ((BEAM_RIGHT, "beam started at +v_b"), (BEAM_LEFT, "beam started at -v_b")):
        ax.scatter([], [], c=colour, s=12, label=label)
    ax.legend(loc="upper right", frameon=False, fontsize=8, markerscale=1.5)


def phase_figure(A, times):
    data = {t: read_phase(A, t) for t in times}
    L = max(x.max() for x, _ in data.values())
    L = 32 * np.pi if L <= 32 * np.pi else L
    vlim = velocity_limit([v for _, v in data.values()])
    fig, axes = plt.subplots(len(times), 2, figsize=(11, 3.2 * len(times)), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1.12]})
    for row, t in enumerate(times):
        x, v = data[t]
        phase_panel(axes[row, 0], x, v, L, vlim)
        distribution_panel(fig, axes[row, 1], x, v, L, vlim, 512)
        axes[row, 0].set_title(f"(a) phase space, A = {A}, t = {t}")
        axes[row, 1].set_title(f"(b) distribution function, A = {A}, t = {t}")
    legend(axes[0, 0])
    fig.suptitle(f"A = {A}: {len(data[times[0]][0]):,} particles", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    name = os.path.join(OUT, f"phase_A{A:.1f}.png")
    fig.savefig(name, dpi=200)
    plt.close(fig)
    return name


def snapshot_figure(paths):
    snaps = [read_snapshot(p) for p in paths]
    vlim = velocity_limit([v[::101] for _, v, _ in snaps])
    fig, axes = plt.subplots(len(snaps), 2, figsize=(11, 3.2 * len(snaps)), squeeze=False,
                             gridspec_kw={"width_ratios": [1, 1.12]})
    for row, (x, v, info) in enumerate(snaps):
        phase_panel(axes[row, 0], x, v, info["L"], vlim)
        distribution_panel(fig, axes[row, 1], x, v, info["L"], vlim, info["cells"])
        label = f"A = {info['A']}, t = {info['t']:g}"
        axes[row, 0].set_title(f"(a) phase space, {label}")
        axes[row, 1].set_title(f"(b) distribution function, {label}")
    legend(axes[0, 0])
    total = snaps[0][2]["total"]
    fig.suptitle(f"Benchmark snapshots: {total:,} particles (phase space shows every "
                 f"{max(1, total // SCATTER_POINTS) | 1}th particle)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    name = os.path.join(OUT, f"snapshot_A{snaps[0][2]['A']:.1f}_{total // 1_000_000}M.png")
    fig.savefig(name, dpi=200)
    plt.close(fig)
    return name


def field_figure(amplitudes, t):
    """Fig. 11 in the paper: E(x) at one time for every amplitude."""
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for colour, A in zip(LINES, amplitudes):
        data = np.loadtxt(os.path.join(DATA, f"field_A{A:.1f}_t{t}.csv"), delimiter=",", skiprows=1)
        ax.plot(data[:, 0], data[:, 1], color=colour, linewidth=1.6, label=f"A = {A}")
    ax.axhline(0, color="#bbbbbb", linewidth=0.8, zorder=0)
    ax.set_xlim(0, 32 * np.pi)
    ax.set_xlabel("position x")
    ax.set_ylabel("electric field E")
    ax.set_title(f"Electric field for different amplitudes at t = {t}", loc="left")
    # above the plot, so it never covers the peaks
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 1), ncol=len(amplitudes))
    fig.tight_layout()
    name = os.path.join(OUT, f"field_t{t}.png")
    fig.savefig(name, dpi=200)
    plt.close(fig)
    return name


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    amplitudes = [0.0, 0.1, 0.5]
    for A in amplitudes:
        print(phase_figure(A, [0, 25, 50]))
    print(field_figure(amplitudes, 10))
    snaps = [f"snap/state_A0.5_pc51200_t{t}.bin" for t in (0, 25)]
    if all(os.path.exists(p) for p in snaps):
        print(snapshot_figure(snaps))
