#!/usr/bin/env bash
set -euo pipefail
job=$1; target=$2; gpu=$3; args=${4:-}
cd "$HOME/twostream-session/$job/src"
flags=(-DTS_ENABLE_MPI=ON)
[ "$gpu" = 1 ] && flags+=(-DTS_ENABLE_GPU=ON)

# loading modules is slow, so the environment is saved once per session
env_cache="$HOME/twostream-session/$job/env.sh"
if [ -f "$env_cache" ]; then
  . "$env_cache"
else
  set +eu
  . /etc/profile
  module load gcc/13.1.0 openmpi/4.1.5
  [ "$gpu" = 1 ] && module load cuda/12.4.1
  set -eu
  export -p | grep -v -E '^declare -x (SSH_[A-Z_]*|LC_[A-Z_]*|LANG|LANGUAGE|PWD|OLDPWD|SHLVL|_)=' > "$env_cache"
fi
step() { srun --jobid="$job" --overlap --input=none "$@"; }

if ! step -n1 -c8 bash -c 'cmake -B build "$@" && cmake --build build -j8' _ "${flags[@]}" > build.log 2>&1; then
  echo "[remote] build failed:" >&2
  tail -n 40 build.log >&2
  exit 1
fi

# $args is unquoted on purpose, so each flag becomes its own argument
case $target in
  serial) step -n1 -c1 ./build/ts_serial $args ;;
  omp)    export OMP_NUM_THREADS=8; step -n1 -c8 ./build/ts_omp $args ;;
  hybrid) export OMP_NUM_THREADS=4; step -n2 -c4 ./build/ts_hybrid $args ;;
  gpu)
    # ts_gpu only times checkpoints, so read them from the shared store. With no program flags, time the
    # smallest one, made first if the store does not have it.
    [ -e snap ] || ln -s "$HOME/twostream-snap" snap
    if [ -z "$args" ]; then
      args="time 0.5 100 25 100"
      if [ ! -f snap/state_A0.5_pc100_t25.bin ]; then
        mkdir -p "$HOME/twostream-snap"
        rm -f snap/state_A0.5_pc100_t0.bin
        OMP_NUM_THREADS=8 step -n1 -c8 ./build/ts_omp save 0.5 100
      fi
    fi
    step -n1 -c1 --gpus=1 ./build/ts_gpu $args ;;
esac
