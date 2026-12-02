"""Animation of the two beams in phase space, from the frames scripts/movie_frames.cpp records.

    python scripts/plot_movie.py <frames file> <output.mp4 or output.gif> [frames per second = 20]

MP4 needs ffmpeg on the PATH (module load ffmpeg/6.0.0 on Talapas), GIF only needs matplotlib.
"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation

BEAM_RIGHT = "#257de0"   # particles started with +vb (even index)
BEAM_LEFT = "#f47230"    # particles started with -vb (odd index)
INK = "#333333"
plt.rcParams.update({
    "font.size": 10, "axes.labelcolor": INK, "axes.edgecolor": "#999999", "xtick.color": INK,
    "ytick.color": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
})


def read_frames(path):
    head = np.fromfile(path, count=1, dtype=[("magic", "S8"), ("particles", "<i4"), ("cells", "<i4"),
                                             ("frames", "<i4"), ("every", "<i4"), ("L", "<f8"), ("dt", "<f8"),
                                             ("A", "<f8")])[0]
    if head["magic"] != b"TSMOVIE":
        sys.exit(f"{path} is not a file from movie_frames")
    n, cells = int(head["particles"]), int(head["cells"])
    frames = np.memmap(path, mode="r", offset=48, shape=(int(head["frames"]),),
                       dtype=[("t", "<f8"), ("kinetic", "<f8"), ("field", "<f8"), ("E", "<f4", (cells,)),
                              ("x", "<f4", (n,)), ("v", "<f4", (n,))])
    return head, frames


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    path, out = sys.argv[1], sys.argv[2]
    fps = int(sys.argv[3]) if len(sys.argv) > 3 else 20
    head, frames = read_frames(path)
    n, L, A = int(head["particles"]), float(head["L"]), float(head["A"])

    # every particle keeps its colour, and a fixed random drawing order means neither beam is always on top
    order = np.random.default_rng(431).permutation(n)
    colours = np.where(order % 2 == 0, BEAM_RIGHT, BEAM_LEFT)
    top = np.percentile(np.abs(frames["v"][::10, ::7]), 99.99)
    vlim = np.ceil(top * 2) / 2

    fig, (ax, energy) = plt.subplots(2, 1, figsize=(10, 6.4), gridspec_kw={"height_ratios": [3, 1]})
    dots = ax.scatter(frames["x"][0][order], frames["v"][0][order], c=colours, s=0.6, linewidths=0)
    ax.set_xlim(0, L)
    ax.set_ylim(-vlim, vlim)
    ax.set_xlabel("position x")
    ax.set_ylabel("velocity v")
    for colour, label in ((BEAM_RIGHT, "beam started at +v_b"), (BEAM_LEFT, "beam started at -v_b")):
        ax.scatter([], [], c=colour, s=12, label=label)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, frameon=False, fontsize=9)
    title = ax.set_title("", loc="left", fontsize=12)

    # field energy over the whole run, drawn up to the current time
    t, field = frames["t"], frames["field"]
    energy.set_yscale("log")
    energy.set_xlim(0, t[-1])
    # With A = 0 the particles start evenly spaced, so the first field energy is round-off (about 1e-25).
    # A floor a million times below the peak keeps the growth visible; that first point drops below the axis.
    energy.set_ylim(max(field.min(), field.max() * 1e-6) / 2, field.max() * 2)
    energy.set_xlabel("time t")
    energy.set_ylabel("field energy")
    trace, = energy.plot([], [], color=BEAM_RIGHT, linewidth=1.6)
    now, = energy.plot([], [], "o", color=BEAM_RIGHT, markersize=5)
    fig.text(0.01, 0.005, f"{n:,} particles, from the serial simulation, one frame every {int(head['every'])} steps",
             fontsize=8, color="#777777")
    fig.tight_layout(rect=(0, 0.02, 1, 1))

    def draw(k):
        dots.set_offsets(np.column_stack((frames["x"][k][order], frames["v"][k][order])))
        title.set_text(f"Two-stream instability, A = {A:g}, t = {t[k]:5.2f}")
        trace.set_data(t[:k + 1], field[:k + 1])
        now.set_data([t[k]], [field[k]])
        return dots, title, trace, now

    movie = animation.FuncAnimation(fig, draw, frames=len(frames), interval=1000 / fps)
    if out.endswith(".gif"):
        writer = animation.PillowWriter(fps=fps)
        dpi = 80
    else:
        writer = animation.FFMpegWriter(fps=fps, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
        dpi = 150
    movie.save(out, writer=writer, dpi=dpi)
    print(out)


if __name__ == "__main__":
    main()
