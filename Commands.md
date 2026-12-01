# Commands

Run everything from the project root as `pixi run <task>`.

## Local (serial and OpenMP)

| Command | What it does |
| --- | --- |
| `pixi run build` | configure and build `ts_serial`, `ts_omp` and `ts_verify` into `build/` |
| `pixi run serial [flags]` | build if needed, run the serial version |
| `pixi run omp [flags]` | build if needed, run OpenMP with 4 threads |
| `pixi run verify` | build if needed, check the physics (Poisson solver, plasma frequency, conservation, growth rates). Ends with `all passed 0` |
| `pixi run hybrid` | refuses, tells you to use `remote hybrid` |
| `pixi run gpu` | refuses, tells you to use `remote gpu` |

## Program options

With no flags each program runs the paper's three cases (A = 0.0, 0.1, 0.5) at 100 particles per cell, writes CSV files into the current folder, and prints the energy table and the loop time. The grid is always 512 cells, so the problem size is set by particles per cell.

| Flag | What it does |
| --- | --- |
| `--per-cell N` | particles per cell, 1 to 51200 (default 100). 100 is 51k particles, 6400 is 3.3M, 51200 is 26M |
| `--amplitude A` | run only this amplitude, 0.0, 0.1 or 0.5 (default: all three) |
| `--no-csv` | write no files. Use it for any timing run, since the loop time includes file writing and each phase CSV is about 440 MB at 26M particles |

```
pixi run serial --amplitude 0.5
pixi run omp --per-cell 6400 --no-csv
./build/ts_omp --per-cell 51200 --amplitude 0.5 --no-csv
```

The end of each case prints `loop time ... s, ... million particle updates/s`. It covers the 2000 steps only, not the setup. With MPI it is rank 0's time.

Checkpoint timing is separate and starts with a word instead of a flag. `save` writes the t = 0 and t = 25 states into `snap/`, and `time` loads one and times only the steps, split into push, deposit, solve and measure:

```
./build/ts_serial save 0.5 6400          # serial or omp only
./build/ts_omp time 0.5 6400 25 100      # A, per cell, start time (0 or 25), steps
```

## Talapas

Connect to the UO VPN. Setup is once per developer.

| Command | What it does |
| --- | --- |
| `pixi run remote-setup` | create the SSH key, add the `~/.ssh/config` entry, install the key (needs password and DUO). Does nothing if already set up. |
| `pixi run remote <serial\|omp\|hybrid\|gpu> [-- program flags]` | fast run, about 3 seconds at the default size. Reserves a node on first use, then reuses it. Output streams to your terminal and nothing is saved. |
| `pixi run batch <serial\|omp\|hybrid\|gpu> [slurm flags] [-- program flags]` | normal Slurm job. Waits, prints the output, and saves it in `results/<timestamp>/` with a `VERSION` file (the git commit) and an `ARGS` file (the program flags). |
| `pixi run results` | state of the last batch job, and its output once finished |
| `pixi run session` | state of your reserved node |
| `pixi run session end` | release the reserved node |

## Large runs

Use `batch`. Flags before `--` go to Slurm (`sbatch`), overriding the defaults in `slurm/<target>.sbatch`. Flags after `--` go to the program, the same ones listed under [Program options](#program-options). Add `--detach` to submit and return immediately, then check with `pixi run results`.

```
pixi run batch hybrid --nodes 4 --ntasks-per-node 8 --cpus-per-task 4 --time 02:00:00
pixi run batch hybrid --nodes 8 --ntasks-per-node 16 --partition computelong --time 3-00:00:00 --detach
pixi run batch omp --cpus-per-task 32 --exclusive
pixi run batch omp --cpus-per-task 16 --exclusive -- --per-cell 6400 --amplitude 0.5 --no-csv
pixi run remote hybrid -- --per-cell 1600 --no-csv
```

- Program flags may only contain letters, digits and `. _ = + -`, anything else is refused before connecting.
- `remote` takes program flags too, but not Slurm flags. Its node is fixed at 8 CPUs, and big runs there are slow and get no saved output, so use `batch` for anything above a few hundred particles per cell.

- `--nodes`, `--ntasks-per-node` (MPI ranks per node), `--cpus-per-task` (OpenMP threads per rank), `--time` (`D-HH:MM:SS`), `--partition` (`compute` is 1 day, `computelong` is 14 days), `--exclusive` (whole nodes, no neighbors, use it for timing).
- OpenMP thread count is set from `--cpus-per-task` automatically.
- `ts_gpu` currently uses a single GPU. More GPUs need MPI + CUDA code first.
- The hybrid defaults are 1 node, 2 ranks, 4 threads, 10 minutes. Raise `--time` for anything real, jobs are killed at the limit.

## Notes

- Lines starting with `[remote]` come from the tooling. Everything else is the program's own output.
- `remote gpu` reserves a GPU node. If your node has no GPU it is replaced with one.
- The reserved node is on the preempt partition, lasts 4 hours, and can be taken away. `remote` then reserves a new one. Do not take timing numbers from it, use `batch`.
- `TALAPAS_HOST` overrides the login host.
