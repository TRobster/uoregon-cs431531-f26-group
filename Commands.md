# Commands

Run everything from the project root as `pixi run <task>`.

## Everyday

Talapas commands need the UO VPN.

| Command | What it does |
| --- | --- |
| `pixi run serial [flags]` | build if needed, run the serial version locally. Flags are under Program options |
| `pixi run omp [flags]` | build if needed, run OpenMP with 4 threads locally |
| `pixi run remote <serial\|omp\|hybrid\|gpu> [-- program flags]` | fast run on Talapas, about 3 seconds at the default size. Reserves a node on first use, then reuses it. Output streams to your terminal and nothing is saved. |
| `pixi run batch <serial\|omp\|hybrid\|gpu> [slurm flags] [-- program flags]` | normal Slurm job. Waits, prints the output, and saves it in `results/<timestamp>/` with a `VERSION` file (the git commit) and an `ARGS` file (the program flags). |
| `pixi run data` | the whole data workflow in one command. Submits `serial` (paper run for the viz data), `sweep`, `sweep-hybrid`, `sweep-split`, `sweep-gpu` and `profile-gpu` one after another, waits, collects the files into `results/dataset-<timestamp>/` with a `MANIFEST.txt` (commit and job ids), then plots into its `plots/` folder. See Collecting all data. |
| `pixi run plot` | redraw the plots of the newest `results/dataset-*` folder. Runs locally, needs no VPN. |

## Others

| Command | What it does |
| --- | --- |
| `pixi run remote-setup` | once per developer. Create the SSH key, add the `~/.ssh/config` entry, install the key (needs password and DUO). Does nothing if already set up. |
| `pixi run results` | state of the last batch job, and its output once finished |
| `pixi run session` | state of your reserved node |
| `pixi run session end` | release the reserved node |
| `pixi run plot <timing.csv ...> [--ncu <ncu csv ...>] [--note TEXT]` | plot given files instead of the newest dataset. Figures go to a `plots/` folder next to the first input. Pass the cpu and gpu csv files together. |
| `pixi run batch sweep [flags]` | strong scaling sweep for serial and OpenMP on one 64 core node. Writes `output/timing.csv`, which comes back in `results/<timestamp>/output/`. See Timing sweep. |
| `pixi run batch sweep-hybrid [flags]` | strong scaling sweep for the OpenMPI (hybrid) version on 2 nodes x 32 cores, at the same sizes as `sweep`. Writes `output/timing.csv`. See Timing sweep. |
| `pixi run batch sweep-split [flags]` | the hybrid version at 64 cores (2 nodes x 32) split five ways between ranks and threads, at the same sizes as `sweep`. Writes `output/timing.csv`. See Timing sweep. |
| `pixi run batch sweep-gpu [flags]` | the CUDA version at every size, on one A100 80GB PCIe, with each kernel limited to 1, 2, 4, ... 1024 thread blocks of 256 threads (`GPU_BLOCK_LIST`). The plots use the fastest block count of each size. Writes `output/timing.csv`, with the block limit in the `threads` column. |
| `pixi run batch profile-gpu` | Nsight Compute (`ncu`) memory bandwidth of the three CUDA kernels at every size, at the default limit of 1024 blocks. Writes `output/ncu_pc<size>.csv`. |
| `pixi run collect [--yes] [--allow-dirty]` | `data` without the plots |
| `pixi run build` | configure and build `ts_serial`, `ts_omp` and `ts_verify` into `build/` |
| `pixi run verify` | build if needed, check the physics (Poisson solver, plasma frequency, conservation, growth rates). Ends with `all passed 0` |
| `pixi run hybrid`, `pixi run gpu` | refuse, tell you to use `remote hybrid` or `remote gpu` |

## Program options

With no flags `ts_serial`, `ts_omp` and `ts_hybrid` run the paper's three cases (A = 0.0, 0.1, 0.5) at 100 particles per cell, writes the phase space and field CSV files into `output/viz-paper/` (see Visualization data), and prints the energy table and the loop time. The grid is always 512 cells, so the problem size is set by particles per cell.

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

Checkpoint timing is separate and starts with a word instead of a flag. `save` writes the t = 0 and t = 25 states into `snap/`, and `time` loads one and times only the steps, split into push, deposit, solve and measure, and appends a row to `output/timing.csv` (`TS_TIMING_FILE` overrides the path):

```
./build/ts_serial save 0.5 6400          # serial or omp only
./build/ts_omp time 0.5 6400 25 100      # A, per cell, start time (0 or 25), steps
```

## Large runs

Use `batch`. Flags before `--` go to Slurm (`sbatch`), overriding the defaults in `slurm/<target>.sbatch`. Flags after `--` go to the program, the same ones listed under [Program options](#program-options). Add `--detach` to submit and return immediately, then check with `pixi run results`.

```
pixi run batch hybrid --nodes 4 --ntasks-per-node 8 --cpus-per-task 4 --time 02:00:00
pixi run batch hybrid --nodes 8 --ntasks-per-node 16 --partition computelong --time 3-00:00:00 --detach
pixi run batch omp --cpus-per-task 32 --mem=0
pixi run batch omp --cpus-per-task 16 --mem=0 -- --per-cell 6400 --amplitude 0.5 --no-csv
pixi run remote hybrid -- --per-cell 1600 --no-csv
```

- Program flags may only contain letters, digits and `. _ = + -`, anything else is refused before connecting.
- `remote` takes program flags too, but not Slurm flags. Its node is fixed at 8 CPUs, and big runs there are slow and get no saved output, so use `batch` for anything above a few hundred particles per cell.

- `--nodes`, `--ntasks-per-node` (MPI ranks per node), `--cpus-per-task` (OpenMP threads per rank), `--time` (`D-HH:MM:SS`), `--partition` (`compute` is 1 day, `computelong` is 14 days), `--mem=0` (takes all memory of each node, so no other job can share it, use it for timing). Do not use `--exclusive`: it holds all 128 cores and Talapas rejects it (`Requested node configuration is not available`).
- OpenMP thread count is set from `--cpus-per-task` automatically.
- `ts_gpu` currently uses a single GPU. More GPUs need MPI + CUDA code first.
- `ts_gpu` only times checkpoints: `ts_gpu time <A> <perCell> <t> [steps]`. The particles stay on the GPU, so it has no paper run and takes none of the flags above. `remote gpu` and `batch gpu` read the checkpoints in `~/twostream-snap` (`sweep` makes them). With no program flags, `remote gpu` times the perCell 100 checkpoint, making it first if needed, and `batch gpu` only prints the usage:

```
pixi run remote gpu -- time 0.5 400 25 100
pixi run batch gpu -- time 0.5 51200 25 100
```
- `ts_gpu` runs every kernel with one thread block of 256 threads per 256 particles, but at most 1024 blocks. Each thread then loops over every (blocks x 256)-th particle. The environment variable `GPU_BLOCKS` (1 to 65535) changes the limit, and the `threads` column of `output/timing.csv` records it:

```
pixi run batch gpu --export=ALL,GPU_BLOCKS=64 -- time 0.5 51200 25 100
```
- The hybrid defaults are 1 node, 2 ranks, 4 threads, 10 minutes. Raise `--time` for anything real, jobs are killed at the limit.

## Timing sweep

`slurm/sweep.sbatch` runs `scripts/sweep.sh` for serial and OpenMP on one node with all 64 cores and all memory. `slurm/sweep-hybrid.sbatch` runs the OpenMPI (hybrid) version on 2 nodes with 32 cores each, so every version tops out at 64 cores. A hybrid run always spreads its ranks evenly over both nodes. Each configuration runs 5 times at every size, with A = 0.5, 100 steps from the t = 25 checkpoint, and `OMP_PROC_BIND=close`.

| Setting | Default |
| --- | --- |
| sizes (perCell) | 100, 1600, 6400, 51200 (51k, 819k, 3.3M and 26M particles), the same for `sweep`, `sweep-hybrid` and `sweep-split`. `sweep-gpu` and `profile-gpu` use 100, 400, 1600, 6400, 25600, 51200 |
| serial | 1 thread, one node |
| omp threads | 1, 2, 4, 8, 16, 32, 64, one node |
| hybrid | 2 nodes x 32 cores, 4 threads per rank, 2, 4, 8, 16 ranks (8 to 64 cores, half the ranks on each node). Set with `HYBRID_RANKS`, `HYBRID_THREADS`, `HYBRID_NODES`, `HYBRID_NODE_CORES` |
| gpu blocks | 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024 thread blocks per kernel, for `sweep-gpu`. Set with `GPU_BLOCK_LIST` |

The script reads these variables, pass them with `--export=ALL,...` (separate sizes with colons):

```
pixi run batch sweep --detach
pixi run batch sweep --export=ALL,SIZES=100:6400,REPS=1 --time 00:20:00
pixi run batch sweep-hybrid --detach
pixi run batch sweep-split --detach
```

`sweep-split` (`slurm/sweep-split.sbatch`, which sets `PLAN=split`) compares ranks x threads at 64 cores on the same 2 nodes x 32 cores (64x1, 16x4, 8x8, 4x16, 2x32) at the same sizes, repeats and steps as `sweep`. Checkpoints are made once with all the job's cores and kept in `~/twostream-snap` on Talapas (about 1.4 GB once the GPU sizes are there too). A GPU job makes any it is missing itself. At the end the script checks that every row has the same energies as the first row of its size.

## Visualization data

Every paper run (`serial`, `omp`, `hybrid`) writes the phase space and field snapshots (`phase_A<amp>_t<time>.csv`, `field_A<amp>_t10.csv`) into `output/viz-paper/`, not the project root. `batch` saves them in `results/<timestamp>/output/viz-paper/`. Set `TS_VIZ_DIR` to use another folder.

## Collecting all data

`pixi run data` is the one command for the final numbers. It needs the VPN and a clean git tree (commit first, or `pixi run collect --allow-dirty` for a trial). It asks before it submits.

1. Submits `serial`, `sweep`, `sweep-hybrid`, `sweep-split`, `sweep-gpu`, `profile-gpu` as a Slurm chain (`--dependency=afterok`). They share the checkpoints in `~/twostream-snap`, so they never run together. A failed job cancels the rest.
2. Waits and downloads each job into `results/<timestamp>/`.
3. Copies the files into `results/dataset-<timestamp>/`: `timing_cpu.csv` (serial and OpenMP), `timing_hybrid.csv`, `timing_gpu.csv`, `split_cpu.csv` (the ranks x threads rows, kept out of the plots so they do not mix into the scaling figures), `ncu_pc<size>.csv`, `MANIFEST.txt`, and the folder `viz-paper/` (phase and field CSVs for the visualization).
4. Plots them into `results/dataset-<timestamp>/plots/`.

Ctrl-C is safe. Run `pixi run data` again to resume (state is in `.talapas-collect`). `pixi run plot` redraws the plots of the newest dataset without the cluster, for example after you change the plot code. Total time is up to about 4.5 hours (the sum of the job time limits), usually much less. `results/` is not in git, so keep the dataset folder or rerun the command at the commit in `MANIFEST.txt`.

## Notes

- Lines starting with `[remote]` come from the tooling. Everything else is the program's own output.
- `remote gpu` reserves a GPU node. If your node has no GPU it is replaced with one.
- The reserved node is on the preempt partition, lasts 4 hours, and can be taken away. `remote` then reserves a new one. Do not take timing numbers from it, use `batch`.
- `TALAPAS_HOST` overrides the login host.
