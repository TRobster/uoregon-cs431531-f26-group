# Commands

Run everything from the project root as `pixi run <task>`.

## Everyday

Talapas commands need the UO VPN.

| Command | What it does |
| --- | --- |
| `pixi run serial` | build if needed, run the serial version locally |
| `pixi run omp` | build if needed, run OpenMP with 4 threads locally |
| `pixi run remote <serial\|omp\|hybrid\|gpu>` | fast run on Talapas, about 3 seconds. Reserves a node on first use, then reuses it. Output streams to your terminal and nothing is saved. |
| `pixi run batch <serial\|omp\|hybrid\|gpu> [flags]` | normal Slurm job. Waits, prints the output, and saves it in `results/<timestamp>/` with a `VERSION` file. |
| `pixi run data` | the whole data workflow in one command. Submits `serial` (paper run for the viz data), `sweep`, `sweep-gpu` and `profile-gpu` one after another, waits, collects the files into `results/dataset-<timestamp>/` with a `MANIFEST.txt` (commit and job ids), then plots into its `plots/` folder. See Collecting all data. |
| `pixi run plot` | redraw the plots of the newest `results/dataset-*` folder. Runs locally, needs no VPN. |

## Others

| Command | What it does |
| --- | --- |
| `pixi run remote-setup` | once per developer. Create the SSH key, add the `~/.ssh/config` entry, install the key (needs password and DUO). Does nothing if already set up. |
| `pixi run results` | state of the last batch job, and its output once finished |
| `pixi run session` | state of your reserved node |
| `pixi run session end` | release the reserved node |
| `pixi run plot <timing.csv ...> [--ncu <ncu csv ...>] [--note TEXT]` | plot given files instead of the newest dataset. Figures go to a `plots/` folder next to the first input. Pass the cpu and gpu csv files together. |
| `pixi run batch sweep [flags]` | strong scaling sweep for the CPU versions on two nodes, 64 cores each. Writes `output/timing.csv`, which comes back in `results/<timestamp>/output/`. See Timing sweep. |
| `pixi run batch sweep-gpu [flags]` | the CUDA version at every size, on one A100 80GB PCIe. `gpu.cu` picks each kernel's block count, so there is one configuration per size. Writes `output/timing.csv`. |
| `pixi run batch profile-gpu` | Nsight Compute (`ncu`) memory bandwidth of the three CUDA kernels at every size. Writes `output/ncu_pc<size>.csv`. |
| `pixi run collect [--yes] [--allow-dirty]` | `data` without the plots |
| `pixi run build` | configure and build `ts_serial` and `ts_omp` into `build/` |
| `pixi run hybrid`, `pixi run gpu` | refuse, tell you to use `remote hybrid` or `remote gpu` |

## Large runs

Use `batch`. Any flag you add is passed straight to Slurm (`sbatch`), overriding the defaults in `slurm/<target>.sbatch`. Add `--detach` to submit and return immediately, then check with `pixi run results`.

```
pixi run batch hybrid --nodes 4 --ntasks-per-node 8 --cpus-per-task 4 --time 02:00:00
pixi run batch hybrid --nodes 8 --ntasks-per-node 16 --partition computelong --time 3-00:00:00 --detach
pixi run batch omp --cpus-per-task 32 --exclusive
```

- `--nodes`, `--ntasks-per-node` (MPI ranks per node), `--cpus-per-task` (OpenMP threads per rank), `--time` (`D-HH:MM:SS`), `--partition` (`compute` is 1 day, `computelong` is 14 days), `--exclusive` (whole nodes, no neighbors, use it for timing).
- OpenMP thread count is set from `--cpus-per-task` automatically.
- `ts_gpu` currently uses a single GPU. More GPUs need MPI + CUDA code first.
- `ts_gpu` only times checkpoints: `ts_gpu time <A> <perCell> <t> [steps]`. The particles stay on the GPU, so it does no paper run. `remote gpu` times the perCell 100 checkpoint from `~/twostream-snap` (making it first if needed). `batch gpu` runs `ts_gpu` with no arguments, which only prints this usage.
- The hybrid defaults are 1 node, 2 ranks, 4 threads, 10 minutes. Raise `--time` for anything real, jobs are killed at the limit.

## Timing sweep

`slurm/sweep.sbatch` runs `scripts/sweep.sh` on two nodes with 64 cores and all memory each. Serial and OpenMP run on one node. A hybrid run uses the second node only when it needs more than 64 cores. Each configuration runs 5 times at every size, with A = 0.5, 100 steps from the t = 25 checkpoint, and `OMP_PROC_BIND=close`.

| Setting | Default |
| --- | --- |
| sizes (perCell) | 100, 400, 1600, 6400, 25600, 51200 |
| serial | 1 thread |
| omp threads | 1, 2, 4, 8, 16, 32, 64 |
| hybrid | 8 threads per rank, 1, 2, 4, 8, 16 ranks (8 to 128 cores, 16 ranks span 2 nodes) |

The script reads these variables, pass them with `--export=ALL,...` (separate sizes with colons):

```
pixi run batch sweep --detach
pixi run batch sweep --export=ALL,SIZES=100:6400,REPS=1 --time 00:20:00
pixi run batch sweep --export=ALL,PLAN=split --detach
```

`PLAN=split` compares ranks x threads at 64 cores on one node (64x1, 16x4, 8x8, 2x32, 1x64) at sizes 6400 and 51200. Checkpoints are made once with all threads and kept in `~/twostream-snap` on Talapas (about 1.4 GB for the default sizes). At the end the script checks that every row has the same energies as the first row of its size.

## Visualization data

Every paper run (`serial`, `omp`, `hybrid`) writes the phase space and field snapshots (`phase_A<amp>_t<time>.csv`, `field_A<amp>_t10.csv`) into `output/viz-paper/`, not the project root. `batch` saves them in `results/<timestamp>/output/viz-paper/`. Set `TS_VIZ_DIR` to use another folder.

## Collecting all data

`pixi run data` is the one command for the final numbers. It needs the VPN and a clean git tree (commit first, or `pixi run collect --allow-dirty` for a trial). It asks before it submits.

1. Submits `serial`, `sweep`, `sweep-gpu`, `profile-gpu` as a Slurm chain (`--dependency=afterok`). They share the checkpoints in `~/twostream-snap`, so they never run together. A failed job cancels the rest.
2. Waits and downloads each job into `results/<timestamp>/`.
3. Copies the files into `results/dataset-<timestamp>/`: `timing_cpu.csv`, `timing_gpu.csv`, `ncu_pc<size>.csv`, `MANIFEST.txt`, and the folder `viz-paper/` (phase and field CSVs for the visualization).
4. Plots them into `results/dataset-<timestamp>/plots/`.

Ctrl-C is safe. Run `pixi run data` again to resume (state is in `.talapas-collect`). `pixi run plot` redraws the plots of the newest dataset without the cluster, for example after you change the plot code. Total time is up to about 3 hours. `results/` is not in git, so keep the dataset folder or rerun the command at the commit in `MANIFEST.txt`.

## Notes

- Lines starting with `[remote]` come from the tooling. Everything else is the program's own output.
- `remote gpu` reserves a GPU node. If your node has no GPU it is replaced with one.
- The reserved node is on the preempt partition, lasts 4 hours, and can be taken away. `remote` then reserves a new one. Do not take timing numbers from it, use `batch`.
- `TALAPAS_HOST` overrides the login host.
