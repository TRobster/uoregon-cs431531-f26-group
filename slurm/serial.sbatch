#!/bin/bash
#SBATCH --account=cis431_531
#SBATCH --partition=compute
#SBATCH --job-name=ts_serial
#SBATCH --output=slurm-%j.out
#SBATCH --time=0-00:10:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1

module load gcc/13.1.0

# program flags come from: pixi run batch serial [slurm flags] -- [program flags]
srun ./build/ts_serial ${TS_ARGS:-}
