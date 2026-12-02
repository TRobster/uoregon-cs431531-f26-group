#!/bin/bash
#SBATCH --account=cis431_531
#SBATCH --partition=compute
#SBATCH --job-name=ts_sweep_hybrid
#SBATCH --output=slurm-%j.out
#SBATCH --time=0-00:30:00
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=32
#SBATCH --exclusive
#SBATCH --cpus-per-task=1

module load gcc/13.1.0 openmpi/4.1.5

# the OpenMPI version on 2 nodes x 32 cores, see HYBRID_* in scripts/sweep.sh
PLAN=hybrid bash scripts/sweep.sh
