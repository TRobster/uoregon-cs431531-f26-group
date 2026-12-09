#!/usr/bin/env python3
import argparse
import csv
import re
import statistics
import sys
import textwrap
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

STYLE = {"serial": ("D", "none"), "omp": ("o", "-"), "hybrid": ("s", "--"), "gpu": ("^", "-.")}
NAME = {"serial": "serial", "omp": "OpenMP", "hybrid": "hybrid MPI + OpenMP", "gpu": "GPU (CUDA)"}
METHOD_COLOR = {"serial": "black", "omp": "tab:blue", "hybrid": "tab:orange", "gpu": "tab:green"}
PARTS = ("push_ms", "deposit_ms", "solve_ms", "measure_ms")
PART_NAME = {"push_ms": "push (move particles)", "deposit_ms": "deposit (charge onto grid)",
             "solve_ms": "solve (field)", "measure_ms": "measure (energy sums)"}
KERNEL_COLOR = {"push": "tab:blue", "deposit": "tab:orange", "measure": "tab:red"}
NCU_COLUMNS = ["gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum", "dram__throughput.avg.pct_of_peak_sustained_elapsed"]
NCU_UNITS = ["ns", "byte", "byte", "%"]
INT_COLUMNS = ("threads", "ranks", "perCell", "particles", "steps")
BLOCK_THREADS = 256
PAPER_CELLS = 512


def load(path):
    rows = []
    with open(path, newline="") as f:
        for raw in csv.DictReader(f):
            row = {k: v if k == "version" else float(v) for k, v in raw.items()}
            for k in INT_COLUMNS:
                row[k] = int(row[k])
            if row["version"] == "gpu":
                row["threads"] = min(row["threads"], -(-row["particles"] // BLOCK_THREADS))
            row["p"] = row["threads"] if row["version"] == "gpu" else row["threads"] * row["ranks"]
            rows.append(row)
    return rows


def load_ncu(path):
    table = list(csv.reader(line for line in open(path) if not line.startswith("==")))
    head, units, data = table[0], table[1], table[2:]
    idx = {name: i for i, name in enumerate(head)}
    found = [units[idx[name]] for name in NCU_COLUMNS]
    if found != NCU_UNITS:
        sys.exit(f"{path}: unexpected units {found}")
    size = int(re.search(r"pc(\d+)", path).group(1))
    rows = []
    for r in data:
        ns, read, write, pct = (float(r[idx[name]].replace(",", "")) for name in NCU_COLUMNS)
        kernel = r[idx["Kernel Name"]].split("(")[0].replace("Kernel", "")
        rows.append({"perCell": size, "kernel": kernel, "gbps": (read + write) / ns, "pct": pct})
    return rows


def check_energies(rows):
    first = {}
    for r in rows:
        ref = first.setdefault(r["perCell"], r)
        for name in ("ke", "fe", "momentum"):
            if abs(r[name] - ref[name]) > 1e-9 * max(1.0, abs(ref[name])):
                print(f"warning: {r['version']} p={r['p']} perCell={r['perCell']} {name} differs from {ref['version']}: "
                      f"{r[name]} against {ref[name]}", file=sys.stderr)


def spread(out, name, values, scale=1.0):
    out[name] = scale * statistics.median(values)
    out[name + "_min"] = scale * min(values)
    out[name + "_max"] = scale * max(values)


def group(rows):
    repeats = defaultdict(list)
    for r in rows:
        repeats[(r["version"], r["ranks"], r["threads"], r["perCell"])].append(r)
    cells = {}
    for key, rs in repeats.items():
        cell = {"version": key[0], "ranks": key[1], "threads": key[2], "p": rs[0]["p"], "perCell": key[3], "particles": rs[0]["particles"], "repeats": len(rs)}
        spread(cell, "loop", [r["loop_s"] for r in rs])
        spread(cell, "ms", [r["loop_s"] for r in rs], 1e3 / rs[0]["steps"])
        spread(cell, "mups", [r["mupdates_per_s"] for r in rs])
        for part in PARTS:
            cell[part] = statistics.median(r[part] for r in rs)
        cells[key] = cell
    return cells


def add_speedup(cells):
    base = {c["perCell"]: c["loop"] for c in cells.values() if c["version"] == "serial"}
    for c in cells.values():
        t = base.get(c["perCell"])
        if t is None:
            print(f"no serial row for perCell {c['perCell']}, speedup skipped", file=sys.stderr)
            continue
        c["speedup"], c["speedup_min"], c["speedup_max"] = t / c["loop"], t / c["loop_max"], t / c["loop_min"]
        c["efficiency"], c["efficiency_min"], c["efficiency_max"] = (c["speedup" + s] / c["p"] for s in ("", "_min", "_max"))


def select(cells, version, size=None, p=None, field=None, key="p"):
    chosen = [c for c in cells.values() if c["version"] == version and (size is None or c["perCell"] == size)
              and (p is None or c["p"] == p) and (field is None or field in c)]
    return sorted(chosen, key=lambda c: c[key])


def core_counts(cells, version):
    return sorted({c["p"] for c in cells.values() if c["version"] == version})


def cores(p):
    return f"{p} core" if p == 1 else f"{p} cores"


def layout(r, t):
    return f"{r} rank{'s' if r > 1 else ''} x {t} thread{'s' if t > 1 else ''}"


def run_label(cells, v, p):
    if v != "hybrid":
        return f"{NAME[v]}, {cores(p)}"
    splits = sorted({(c["ranks"], c["threads"]) for c in cells.values() if c["version"] == v and c["p"] == p})
    return f"{NAME[v]}, " + " / ".join(layout(r, t) for r, t in splits)


def human(n):
    return f"{n / 1e6:.1f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


def finish(fig, head, note, path, handles=None, ncols=4):
    width = int(fig.get_figwidth() * 14)
    text = "\n".join(textwrap.fill(line, width) for line in note.split("\n")) if note else ""
    fig.suptitle(head, fontsize=13, fontweight="bold")
    if handles:
        legend = fig.legend(handles=handles, loc="outside lower center", ncols=ncols, fontsize=9, frameon=False,
                            title=text or None, title_fontsize=8.5)
        legend.get_title().set_color("dimgray")
        legend.get_title().set_multialignment("center")
        legend.set_alignment("center")
    elif text:
        fig.supxlabel(text, fontsize=8.5, color="dimgray")
    fig.savefig(path, dpi=150)
    plt.close(fig)


def log_y(ax, base=10):
    ax.set_yscale("log", base=base)
    if base == 2:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))


def errorbars(ax, pts, field, color):
    if any(c["repeats"] > 1 for c in pts):
        y = [c[field] for c in pts]
        ax.errorbar([c["p"] for c in pts], y, yerr=[[v - c[field + "_min"] for v, c in zip(y, pts)],
                                                    [c[field + "_max"] - v for v, c in zip(y, pts)]],
                    fmt="none", ecolor=color, capsize=2, alpha=0.6)


def size_axis(ax, particles, sizes):
    ax.set_xscale("log")
    ax.set_xticks([particles[s] for s in sizes])
    ax.set_xticklabels([human(particles[s]) for s in sizes])
    ax.minorticks_off()
    ax.set_xlabel("particles (particles per cell x 512 cells)")
    ax.grid(True, alpha=0.3)


def facet_grid(rows, sizes, particles, xticks, xlabel, row_height, draw):
    """one column per problem size and one row per metric, rows are (field, ylabel, log base or 0 for linear)"""
    fig, axes = plt.subplots(len(rows), len(sizes), figsize=(max(3.6 * len(sizes) + 1, 10), row_height * len(rows) + 1),
                             constrained_layout=True, sharex=True, sharey="row", squeeze=False)
    for r, (field, ylabel, base) in enumerate(rows):
        for col, size in enumerate(sizes):
            ax = axes[r][col]
            draw(ax, field, size)
            if base:
                log_y(ax, base)
            else:
                ax.set_ylim(0, 1.1)
            ax.set_xscale("log", base=2)
            ax.set_xticks(xticks)
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
            ax.tick_params(axis="x", labelsize=7)
            ax.minorticks_off()
            ax.grid(True, alpha=0.3)
            if r == 0:
                ax.set_title(f"{human(particles[size])} particles")
            if col == 0:
                ax.set_ylabel(ylabel)
            if r == len(rows) - 1:
                ax.set_xlabel(xlabel)
    return fig


METRIC_ROWS = (("speedup", "speedup over serial", 2),
               ("efficiency", "efficiency (speedup / p)", 0),
               ("mups", "million particle updates / s", 10),
               ("ms", "ms per step", 10))


def metrics_figure(cells, sizes, particles, versions, note, path, rows=METRIC_ROWS, head="Strong scaling", row_height=3.1):
    ps = sorted({c["p"] for c in cells.values() if c["version"] != "gpu"})

    def draw(ax, field, size):
        for v in versions:
            pts = select(cells, v, size=size, field=field)
            if not pts:
                continue
            if v == "gpu":
                if field != "efficiency":
                    ax.axhline(pts[0][field], color=METHOD_COLOR[v], linestyle=STYLE[v][1], linewidth=1.8)
                continue
            marker, line = STYLE[v]
            ax.plot([c["p"] for c in pts], [c[field] for c in pts], marker=marker,
                    linestyle=line if len(pts) > 1 else "none", color=METHOD_COLOR[v], markersize=6)
            errorbars(ax, pts, field, METHOD_COLOR[v])
        serial = select(cells, "serial", size=size)
        if field == "speedup":
            ax.plot([ps[0], ps[-1]], [ps[0], ps[-1]], color="gray", linestyle=":")
        elif field == "efficiency":
            ax.axhline(1.0, color="gray", linestyle=":")
        elif field == "ms" and serial:
            ax.plot(ps, [serial[0]["ms"] / p for p in ps], color="gray", linestyle=":")

    fig = facet_grid(rows, sizes, particles, ps, "cores p (ranks x threads)", row_height, draw)
    handles = [Line2D([], [], color=METHOD_COLOR[v], marker="" if v == "gpu" else STYLE[v][0],
                      linestyle="none" if v == "serial" else STYLE[v][1], label=NAME[v]) for v in versions]
    if any(field != "mups" for field, _, _ in rows):
        handles.append(Line2D([], [], color="gray", linestyle=":", label="ideal"))
    finish(fig, head, note, path, handles, ncols=5)


def size_figure(cells, sizes, particles, versions, note, path):
    cpu = [v for v in ("omp", "hybrid") if v in versions]
    pfix = max(set.intersection(*(set(core_counts(cells, v)) for v in cpu))) if cpu else 1

    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(13, 9.5), constrained_layout=True)
    for v in versions:
        p = 1 if v == "serial" else pfix
        pts = select(cells, v, p=None if v == "gpu" else p, field="speedup", key="particles")
        if not pts:
            continue
        label = {"serial": "serial, 1 core", "gpu": NAME["gpu"]}.get(v, run_label(cells, v, p))
        for ax, field in ((a, "speedup"), (b, "mups")):
            ax.plot([pt["particles"] for pt in pts], [pt[field] for pt in pts], marker=STYLE[v][0],
                    linestyle="--" if v == "hybrid" else "-", markersize=7, color=METHOD_COLOR[v], label=label)
    log_y(a, 2)
    a.set_ylabel("speedup over serial")
    a.set_title(f"Speedup, CPU at {pfix} cores")
    log_y(b)
    b.set_ylabel("million particle updates / s")
    b.set_title("Throughput")
    for ax in (a, b):
        size_axis(ax, particles, sizes)
        ax.legend(fontsize=8)

    for ax, v in ((c, "omp"), (d, "hybrid")):
        ps = core_counts(cells, v)
        for i, p in enumerate(ps):
            pts = select(cells, v, p=p, field="speedup", key="particles")
            if pts:
                ax.plot([pt["particles"] for pt in pts], [pt["speedup"] for pt in pts], marker=STYLE[v][0],
                        color=plt.get_cmap("plasma")(i / max(1, len(ps) - 1) * 0.85), label=f"{p}")
        log_y(ax, 2)
        ax.set_ylabel("speedup over serial")
        ax.set_title(f"{NAME[v]} speedup")
        size_axis(ax, particles, sizes)
        ax.legend(fontsize=8, title="cores p")
    finish(fig, "Scaling with problem size", note, path)


def all_figure(cells, sizes, particles, versions, note, path):
    maps = {"omp": "Blues", "hybrid": "Oranges"}
    fig, axes = plt.subplots(1, 2, figsize=(17, 7), constrained_layout=True)
    for ax, field, ylabel in ((axes[0], "speedup", "speedup over serial"), (axes[1], "mups", "million particle updates / s")):
        for v in versions:
            ps = [None] if v == "gpu" else core_counts(cells, v)
            for i, p in enumerate(ps):
                pts = select(cells, v, p=p, field=field, key="particles")
                if not pts:
                    continue
                single = v in ("serial", "gpu")
                color = METHOD_COLOR[v] if single else plt.get_cmap(maps[v])(0.35 + 0.65 * i / max(1, len(ps) - 1))
                label = NAME[v] if single else run_label(cells, v, p)
                ax.plot([c["particles"] for c in pts], [c[field] for c in pts], marker=STYLE[v][0],
                        linestyle="--" if v == "hybrid" else "-", color=color, markersize=6, linewidth=1.8, label=label)
        log_y(ax, 2 if field == "speedup" else 10)
        ax.set_ylabel(ylabel)
        size_axis(ax, particles, sizes)
    axes[0].set_title("Speedup over serial")
    axes[1].set_title("Particle throughput")
    axes[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), title="version, cores", ncols=1)
    finish(fig, "All versions against problem size", note, path)


def split_figure(cells, split_rows, sizes, particles, note, path):
    """the 64 core hybrid layouts, with the 64 core OpenMP run as the reference"""
    split = group(split_rows)
    split.update({k: c for k, c in cells.items() if c["version"] == "serial"})
    add_speedup(split)
    layouts = sorted({(c["ranks"], c["threads"]) for c in split.values() if c["version"] == "hybrid"}, reverse=True)
    omp = select(cells, "omp", p=64, field="speedup", key="particles")
    # throughput is speedup times the serial throughput, so a second panel would repeat the same curves
    fig, ax = plt.subplots(figsize=(6, 4.6), constrained_layout=True)
    for i, (r, t) in enumerate(layouts):
        pts = sorted((c for c in split.values() if c["version"] == "hybrid" and c["ranks"] == r and c["threads"] == t
                      and "speedup" in c), key=lambda c: c["particles"])
        ax.plot([c["particles"] for c in pts], [c["speedup"] for c in pts], marker=STYLE["hybrid"][0], linestyle="--",
                color=plt.get_cmap("Oranges")(0.35 + 0.65 * i / max(1, len(layouts) - 1)), markersize=6,
                linewidth=1.8, label=f"{NAME['hybrid']}, {r} x {t}")
    if omp:
        ax.plot([c["particles"] for c in omp], [c["speedup"] for c in omp], marker=STYLE["omp"][0],
                color=METHOD_COLOR["omp"], markersize=6, linewidth=1.8, label=f"{NAME['omp']}, 64 cores")
    log_y(ax, 2)
    ax.set_ylabel("speedup over serial")
    size_axis(ax, particles, sizes)
    finish(fig, "Hybrid layouts at 64 cores (2 nodes x 32 cores)", note, path, ax.get_legend_handles_labels()[0], ncols=2)


def every_run_series(cells, gpu_cells, field):
    """one entry per run configuration (thread count, core count, block count) with its points against problem size"""
    runs = {v: core_counts(cells, v) for v in ("serial", "omp", "hybrid")}
    if field != "efficiency":
        # requested power of two block counts, a small size caps the large ones so their lines start later
        runs["gpu"] = sorted({c["p"] for c in gpu_cells.values() if c["p"] & (c["p"] - 1) == 0})
    series = []
    for v, ps in runs.items():
        source = gpu_cells if v == "gpu" else cells
        for i, p in enumerate(ps):
            pts = select(source, v, p=p, field=field, key="particles")
            if not pts:
                continue
            label = {"serial": "serial, 1 core", "gpu": f"GPU, {p} block" + ("s" if p > 1 else "")}.get(v, run_label(cells, v, p))
            series.append({"version": v, "p": p, "label": label, "pts": pts, "shade": i / max(1, len(ps) - 1)})
    return series, runs


def every_run_figure(cells, gpu_cells, sizes, particles, field, ylabel, base, head, note, path):
    maps = {"omp": "Blues", "hybrid": "Oranges", "gpu": "Greens"}
    fig, ax = plt.subplots(figsize=(13, 8), constrained_layout=True)
    series, runs = every_run_series(cells, gpu_cells, field)
    for s in series:
        v = s["version"]
        color = METHOD_COLOR[v] if v == "serial" else plt.get_cmap(maps[v])(0.3 + 0.7 * s["shade"])
        ax.plot([c["particles"] for c in s["pts"]], [c[field] for c in s["pts"]], marker=STYLE[v][0],
                linestyle="--" if v == "hybrid" else "-", color=color, markersize=6, linewidth=1.6, label=s["label"])
    if field == "efficiency":
        ax.axhline(1.0, color="gray", linestyle=":", label="ideal")
        ax.set_ylim(0, 1.1)
    else:
        log_y(ax, base)
    ax.set_ylabel(ylabel)
    size_axis(ax, particles, sizes)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), ncols=1)
    if runs.get("gpu"):
        note += f"\nGPU lines above {min(sizes) * PAPER_CELLS // BLOCK_THREADS} blocks start at the second size, the smallest size allows no more"
    finish(fig, head, note, path)


def every_run_table(cells, gpu_cells, sizes, particles, field, path):
    """compact label-only table image of the every-run figure, best run first, ranked by the largest problem size"""
    series, _ = every_run_series(cells, gpu_cells, field)
    cols = sorted(sizes, key=lambda s: particles[s])
    digits = 2 if field == "efficiency" else 1
    series.sort(key=lambda s: s["pts"][-1][field] if s["pts"][-1]["perCell"] == cols[-1] else -1, reverse=True)
    body = []
    for rank, s in enumerate(series, 1):
        by_size = {c["perCell"]: c[field] for c in s["pts"]}
        body.append([str(rank), s["label"]] + [f"{by_size[c]:,.{digits}f}" if c in by_size else "-" for c in cols])
    row_h = 0.2
    fig, ax = plt.subplots(figsize=(4.3, row_h * (len(body) + 1) + 0.04))
    ax.axis("off")
    table = ax.table(cellText=body, colLabels=["#", "run"] + [human(particles[c]) for c in cols], loc="upper center",
                     cellLoc="right", colWidths=[0.08, 0.5] + [0.105] * len(cols), bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    for (r, c), cell in table.get_celld().items():
        cell.set_linewidth(0.3)
        cell.set_edgecolor("lightgray")
        if c == 1:
            cell.set_text_props(ha="left")
            cell.PAD = 0.03
        if r == 0:
            cell.set_facecolor("#e8e8e8")
            cell.set_text_props(fontweight="bold")
        else:
            color = matplotlib.colors.to_rgba(METHOD_COLOR[series[r - 1]["version"]], 0.12)
            cell.set_facecolor(color)
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def surface_figure(cells, sizes, particles, versions, note, path):
    kinds = [v for v in ("omp", "hybrid") if v in versions]
    fig = plt.figure(figsize=(8.5 * len(kinds), 7.5))
    for i, v in enumerate(kinds):
        ax = fig.add_subplot(1, len(kinds), i + 1, projection="3d")
        ps = core_counts(cells, v)
        xs, ys = np.log2(ps), np.log2(sizes)
        X, Y = np.meshgrid(xs, ys)
        Z = np.full(X.shape, np.nan)
        E = np.full(X.shape, np.nan)
        for r, size in enumerate(sizes):
            for k, p in enumerate(ps):
                found = select(cells, v, size=size, p=p, field="speedup")
                if found:
                    Z[r, k] = np.log2(found[0]["speedup"])
                    E[r, k] = found[0]["efficiency"]
        ax.plot_surface(X, Y, X, color="gray", alpha=0.15, linewidth=0)
        ax.plot_wireframe(X, Y, Z, color="black", linewidth=0.8, alpha=0.7)
        sc = ax.scatter(X.ravel(), Y.ravel(), Z.ravel(), c=E.ravel(), cmap="RdYlGn", vmin=0, vmax=1, s=45, depthshade=False)
        bottom, top = int(np.floor(min(0, np.nanmin(Z)))), int(np.ceil(np.nanmax([np.nanmax(Z), xs[-1]])))
        ax.set_xticks(xs)
        ax.set_xticklabels([str(p) for p in ps])
        ax.set_yticks(ys)
        ax.set_yticklabels([human(particles[s]) for s in sizes])
        ax.set_zlim(min(0, np.nanmin(Z)), top)
        ax.set_zticks(range(bottom, top + 1))
        ax.set_zticklabels([f"{2.0 ** k:g}" for k in range(bottom, top + 1)])
        ax.set_xlabel("cores p (ranks x threads)")
        ax.set_ylabel("particles")
        ax.set_zlabel("speedup over serial")
        ax.set_title(f"{NAME[v]}")
        ax.view_init(elev=24, azim=-58)
        fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.08, label="efficiency (speedup / p)")
    finish(fig, "Speedup surface", note + "\ndots are measured, gray plane is ideal (speedup = p)", path)


def gpu_figure(gpu_cells, sizes, particles, note, path):
    # throughput only, since speedup and ms per step are the same curve rescaled and speedup needs a serial run
    blocks = sorted({c["p"] for c in gpu_cells.values() if c["p"] & (c["p"] - 1) == 0})
    cols = min(3, len(sizes))
    nrows = (len(sizes) + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(3.7 * cols, 2.9 * nrows + 0.8), constrained_layout=True,
                             sharex=True, sharey=True, squeeze=False)
    for i, (ax, size) in enumerate(zip(axes.flat, sizes)):
        pts = select(gpu_cells, "gpu", size=size, field="mups")
        ax.plot([c["p"] for c in pts], [c["mups"] for c in pts], marker="^", color=METHOD_COLOR["gpu"], linewidth=1.8)
        errorbars(ax, pts, "mups", METHOD_COLOR["gpu"])
        best = min(pts, key=lambda c: c["ms"])
        ax.plot([best["p"]], [best["mups"]], marker="*", color="black", markersize=13, linestyle="none")
        log_y(ax, 10)
        ax.set_xscale("log", base=2)
        ax.set_xticks(blocks)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v)}"))
        ax.tick_params(axis="x", labelsize=7)
        ax.minorticks_off()
        ax.grid(True, alpha=0.3)
        ax.set_title(f"{human(particles[size])} particles")
        if i % cols == 0:
            ax.set_ylabel("million particle updates / s")
        if i // cols == nrows - 1:
            ax.set_xlabel(f"thread blocks ({BLOCK_THREADS} threads each)")
    for ax in list(axes.flat)[len(sizes):]:
        ax.set_visible(False)
    handles = [Line2D([], [], color=METHOD_COLOR["gpu"], marker="^", label="GPU (CUDA)"),
               Line2D([], [], color="black", marker="*", linestyle="none", markersize=11,
                      label="fastest (used in other figures)")]
    finish(fig, "GPU thread block sweep", note + f"\nat most one block per {BLOCK_THREADS} particles", path, handles, ncols=2)


def pick(configs, n=4):
    configs = sorted(configs, key=lambda c: c["p"])
    if len(configs) <= n:
        return configs
    return [configs[i] for i in sorted({round(k * (len(configs) - 1) / (n - 1)) for k in range(n)})]


def breakdown_figure(cells, gpu_cells, sizes, particles, note, path):
    sizes = [sizes[0], sizes[-1]] if len(sizes) > 2 else sizes
    fig, axes = plt.subplots(1, len(sizes), figsize=(5.2 * len(sizes), 4.2), constrained_layout=True, squeeze=False)
    order = {"serial": 0, "omp": 1, "hybrid": 2, "gpu": 3}
    palette = dict(zip(PARTS, ["tab:blue", "tab:orange", "tab:green", "tab:red"]))
    for ax, size in zip(axes.flat, sizes):
        gpus = pick([c for c in gpu_cells.values() if c["perCell"] == size])
        cpus = [c for c in cells.values() if c["perCell"] == size and c["version"] != "gpu"]
        cs = sorted(cpus + gpus, key=lambda c: (order[c["version"]], c["p"]))
        xs, x = [], 0.0
        for i, c in enumerate(cs):
            if i and c["version"] != cs[i - 1]["version"]:
                x += 0.6
            xs.append(x)
            x += 1
        totals = [sum(c[part] for part in PARTS) for c in cs]
        bottom = [0.0] * len(cs)
        for part in PARTS:
            share = [100.0 * c[part] / t for c, t in zip(cs, totals)]
            ax.bar(xs, share, bottom=bottom, color=palette[part], label=PART_NAME[part])
            bottom = [b + v for b, v in zip(bottom, share)]
        ax.set_ylim(0, 100)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(c["p"]) for c in cs], fontsize=7)
        for v in dict.fromkeys(c["version"] for c in cs):
            group_x = [x for x, c in zip(xs, cs) if c["version"] == v]
            label = "GPU blocks" if v == "gpu" else NAME[v].replace(" MPI + OpenMP", "")
            ax.text(statistics.mean(group_x), -0.13, label, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=9)
        ax.set_ylabel("share of step (%)")
        ax.set_title(f"{human(particles[size])} particles")
        ax.grid(True, axis="y", alpha=0.3)
    for ax in list(axes.flat)[len(sizes):]:
        ax.set_visible(False)
    finish(fig, "Time per step by phase", note + "\nnumbers under bars are cores p, or thread blocks for the GPU", path,
           axes.flat[0].get_legend_handles_labels()[0])


def bandwidth_figure(ncu, note, path):
    sizes = sorted({r["perCell"] for r in ncu})
    kernels = [k for k in KERNEL_COLOR if any(r["kernel"] == k for r in ncu)]
    peak = statistics.median(r["gbps"] / (r["pct"] / 100.0) for r in ncu if r["pct"] > 5)
    # share of peak only, GB/s is the same bars scaled by the peak named in the label
    fig, ax = plt.subplots(figsize=(max(1.0 * len(sizes) + 1, 6.5), 4.2), constrained_layout=True)
    width = 0.8 / len(kernels)
    for k, kernel in enumerate(kernels):
        xs = [i + (k - (len(kernels) - 1) / 2) * width for i in range(len(sizes))]
        vals = [statistics.mean(r["pct"] for r in ncu if r["perCell"] == size and r["kernel"] == kernel) for size in sizes]
        ax.bar(xs, vals, width, color=KERNEL_COLOR[kernel], label=kernel)
    ax.axhline(100, color="black", linestyle=":")
    ax.set_ylim(0, 110)
    ax.set_ylabel(f"share of peak {peak:.0f} GB/s (%)")
    ax.set_xticks(range(len(sizes)))
    ax.set_xticklabels([human(size * PAPER_CELLS) for size in sizes])
    ax.set_xlabel("particles")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="upper left", ncols=3)
    finish(fig, "GPU memory bandwidth per kernel (Nsight Compute)", note, path)


def timing_figures(note, rows, out, split_rows=()):
    first = rows[0]
    setup = (f"amplitude A = {first['A']:g}, {first['steps']} steps from time t = {first['t_start']:g}, "
             "p = cores (ranks x threads), update = one particle through one step")
    note = setup + (f"\n{note}" if note else "")
    check_energies(rows)
    cells = group(rows)
    add_speedup(cells)
    gpu_cells = {k: c for k, c in cells.items() if c["version"] == "gpu"}
    fastest = {size: min((c for c in gpu_cells.values() if c["perCell"] == size), key=lambda c: c["ms"])
               for size in {c["perCell"] for c in gpu_cells.values()}}
    cells = {k: c for k, c in cells.items() if c["version"] != "gpu" or fastest[c["perCell"]] is c}

    particles = {c["perCell"]: c["particles"] for c in cells.values()}
    gpu_sizes = sorted({c["perCell"] for c in gpu_cells.values()})
    # the comparison figures keep only sizes the CPU ran, gpu-only sizes stay in the gpu figures
    cpu_sizes = {c["perCell"] for c in cells.values() if c["version"] != "gpu"}
    if cpu_sizes:
        cells = {k: c for k, c in cells.items() if c["perCell"] in cpu_sizes}
    shared_gpu = {k: c for k, c in gpu_cells.items() if not cpu_sizes or c["perCell"] in cpu_sizes}
    sizes = sorted({c["perCell"] for c in cells.values()})
    versions = [v for v in STYLE if any(c["version"] == v for c in cells.values())]
    metrics_figure(cells, sizes, particles, versions, note, out / "metrics.png")
    for (field, label, base), name, head in zip(METRIC_ROWS, ("speedup", "parallel_efficiency", "particle_throughput"),
                                               ("Speedup over serial", "Parallel efficiency", "Particle throughput")):
        shown = [v for v in versions if not (field == "efficiency" and v == "gpu")]
        metrics_figure(cells, sizes, particles, shown, note, out / f"{name}.png", ((field, label, base),), head, 4.2)
    for (field, label, base), name, head in zip(METRIC_ROWS, ("Speedup", "Parallel_efficiency", "Particle_throughput"),
                                               ("Speedup over serial, every run", "Parallel efficiency, every run",
                                                "Particle throughput, every run")):
        every_run_figure(cells, shared_gpu, sizes, particles, field, label, base, head, note, out / f"{name}_all_runs.png")
        every_run_table(cells, shared_gpu, sizes, particles, field, out / f"{name}_all_runs_table.png")
    all_figure(cells, sizes, particles, versions, note, out / "size_all.png")
    size_figure(cells, sizes, particles, versions, note, out / "size_scaling.png")
    surface_figure(cells, sizes, particles, versions, note, out / "surface.png")
    breakdown_figure(cells, shared_gpu, sizes, particles, note, out / "breakdown.png")
    # only data from a block-count sweep has more than one GPU configuration per size to compare
    if split_rows:
        split_figure(cells, split_rows, sizes, particles, note, out / "hybrid_split.png")
    if len({c["p"] for c in gpu_cells.values()}) > 1:
        gpu_figure(gpu_cells, gpu_sizes, particles, note, out / "gpu_blocks.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="*", help="one or more timing.csv files, for example the cpu sweep and the gpu sweep")
    ap.add_argument("--split", nargs="+", default=[], help="timing.csv files from the sweep-split job")
    ap.add_argument("--ncu", nargs="+", default=[], help="ncu_pc<size>.csv files from the profile-gpu job")
    ap.add_argument("--dataset", help="folder made by pixi run data, or 'latest' for the newest one (the default when no csv or --ncu is given)")
    ap.add_argument("--out", help="output folder, default: plots/ next to the first input")
    ap.add_argument("--note", default="", help="text under the title, for example what limits the data")
    args = ap.parse_args()

    if not (args.csv or args.ncu or args.dataset):
        args.dataset = "latest"
    if args.dataset:
        if args.csv or args.ncu or args.split:
            sys.exit("--dataset replaces the csv, --split and --ncu arguments")
        if args.dataset == "latest":
            found = sorted((Path(__file__).resolve().parent.parent / "results").glob("dataset-*"))
            if not found:
                sys.exit("no results/dataset-* folder, make one with: pixi run data")
            folder = found[-1]
        else:
            folder = Path(args.dataset)
        args.csv = [str(f) for f in sorted(folder.glob("timing_*.csv"))]
        args.ncu = [str(f) for f in sorted(folder.glob("ncu_pc*.csv"))]
        args.split = [str(f) for f in sorted(folder.glob("split_*.csv"))]
        args.out = args.out or str(folder / "plots")

    inputs = args.csv + args.ncu
    if not inputs:
        sys.exit("give at least one timing.csv or --ncu file")
    out = Path(args.out) if args.out else Path(inputs[0]).resolve().parent / "plots"
    out.mkdir(parents=True, exist_ok=True)

    rows = [row for path in args.csv for row in load(path)]
    if args.csv and not rows:
        sys.exit("timing.csv has no rows")
    if rows:
        timing_figures(args.note, rows, out, [row for path in args.split for row in load(path)])
    if args.ncu:
        ncu = [row for path in args.ncu for row in load_ncu(path)]
        clocks = "GPU clocks locked to base while ncu measures"
        bandwidth_figure(ncu, clocks + (f"\n{args.note}" if args.note else ""), out / "gpu_bandwidth.png")
    print(f"wrote figures to {out}")


if __name__ == "__main__":
    main()
