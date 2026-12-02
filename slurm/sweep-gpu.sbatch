#!/bin/bash
#SBATCH --account=cis431_531
#SBATCH --partition=gpu
#SBATCH --job-name=ts_sweep_gpu
#SBATCH --output=slurm-%j.out
#SBATCH --time=0-00:40:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:nvidia_a100_80gb_pcie:1

module load gcc/13.1.0 cuda/12.4.1

PLAN=gpu bash scripts/sweep.sh
