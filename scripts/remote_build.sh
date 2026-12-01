#!/usr/bin/env bash
set -euo pipefail
stamp=$1; target=$2; version=$3; args=$4; shift 4
cd "$HOME/twostream-runs/$stamp"
echo "$version" > VERSION
echo "${args:-(none, default run)}" > ARGS
module load gcc/13.1.0
module load openmpi/4.1.5
module load cuda/12.4.1
if ! { cmake -B build -DTS_ENABLE_MPI=ON -DTS_ENABLE_GPU=ON && cmake --build build -j4; } > build.log 2>&1; then
  tail -n 40 build.log >&2
  exit 1
fi
# the job inherits this environment, and the sbatch scripts pass TS_ARGS on to the program
export TS_ARGS="$args"
sbatch --parsable "$@" "slurm/$target.sbatch"
