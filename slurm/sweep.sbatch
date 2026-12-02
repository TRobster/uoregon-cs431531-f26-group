#!/bin/bash
#SBATCH --account=cis431_531
#SBATCH --partition=compute
#SBATCH --job-name=ts_sweep
#SBATCH --output=slurm-%j.out
#SBATCH --time=0-02:00:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=64
#SBATCH --cpus-per-task=1
#SBATCH --mem=0

module load gcc/13.1.0 openmpi/4.1.5

bash scripts/sweep.sh
